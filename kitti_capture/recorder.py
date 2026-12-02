"""Collect matching simulation frames and write KITTI samples off the tick thread."""

from datetime import datetime
from queue import Empty, Full, Queue
from threading import Lock, Thread
from uuid import uuid4

import numpy as np

from .geometry import actor_boxes, calibration, camera_matrix, intrinsics, labels


class KittiRecorder:
    def __init__(self, config, camera_fov, logger):
        self.config = config
        self.camera_fov = camera_fov
        self.logger = logger
        self._lock = Lock()
        self._queue = Queue(maxsize=8)
        self._frames = {}
        self._newest = -1
        self._last = -1
        self._last_timestamp = None
        self._saved = 0
        self._pending = 0
        self._state = "idle"
        self._output = None
        self._error = None
        self._closed = False
        self._thread = Thread(target=self._write_loop, name="kitti-capture-writer", daemon=True)
        self._thread.start()

    def _status(self):
        return dict(state=self._state, saved=self._saved,
                    output=str(self._output) if self._output is not None else None, error=self._error)

    def status(self):
        with self._lock:
            return self._status()

    def start(self):
        with self._lock:
            if self._closed or self._state in ("recording", "stopping"):
                raise ValueError("capture is busy or closed")
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            output = self.config.output_dir / f"capture_{stamp}_{uuid4().hex[:8]}"
            for dirname in ("training/image_2", "training/velodyne", "training/calib", "training/label_2", "ImageSets"):
                (output / dirname).mkdir(parents=True, exist_ok=True)
            (output / "ImageSets/train.txt").touch()
            self._output, self._state, self._error = output, "recording", None
            self._frames.clear()
            self._newest = self._last = -1
            self._last_timestamp = None
            self._saved = 0
            return self._status()

    def stop(self):
        with self._lock:
            if self._state == "recording":
                self._state = "stopping" if self._pending else "stopped"
                self._frames.clear()
            return self._status()

    def _add(self, frame_id, kind, value, *, output=None):
        if frame_id is None:
            return
        with self._lock:
            if (self._state != "recording" or frame_id <= self._last
                    or (output is not None and output != self._output)):
                return
            self._newest = max(self._newest, frame_id)
            oldest = self._newest - 31
            if frame_id < oldest:
                return
            self._frames.setdefault(frame_id, {})[kind] = value
            for past in tuple(self._frames):
                if past < oldest:
                    del self._frames[past]
            frame = self._frames[frame_id]
            if len(frame) < 3 or self._saved + self._pending >= self.config.max_frames:
                return
            timestamp = frame["camera"].timestamp
            if self._last_timestamp is not None:
                stride = self.config.frame_stride
                if stride is not None:
                    too_soon = frame_id - self._last < stride
                else:
                    # Allow floating-point roundoff at exact sensor intervals.
                    too_soon = timestamp - self._last_timestamp + 1e-7 < self.config.sample_interval_seconds
                if too_soon:
                    return
            try:
                self._queue.put_nowait((self._output, frame))
            except Full:
                return  # Never stall the simulation if disk is slow.
            self._pending += 1
            self._last = frame_id
            self._last_timestamp = timestamp
            for past in tuple(self._frames):
                if past <= frame_id:
                    del self._frames[past]

    def add_lidar(self, scan):
        points, _, pose, frame_id = scan
        self._add(frame_id, "lidar", (points, pose))

    def add_camera(self, frame):
        if frame.pose is not None:
            self._add(frame.frame_id, "camera", frame)

    def add_world(self, world, ego_id, frame_id):
        with self._lock:
            if self._state != "recording":
                return
            output = self._output
        snapshot = world.get_snapshot()
        if snapshot.frame == frame_id:
            boxes = actor_boxes(world, snapshot, ego_id, self.config)
            self._add(frame_id, "boxes", boxes, output=output)

    def _write_sample(self, output, index, frame):
        from PIL import Image

        camera = frame["camera"]
        points, pose = frame["lidar"]
        k = intrinsics(camera.width, camera.height, self.camera_fov)
        view = camera_matrix(camera.pose)
        rows = labels(frame["boxes"], k, view, camera.width, camera.height,
                      self.config.max_distance, self.config.occlusion)
        if not rows and not self.config.include_empty:
            return False

        stem = f"{index:06d}"
        training = output / "training"
        files = [training / name for name in (
            f"image_2/{stem}.png", f"velodyne/{stem}.bin", f"calib/{stem}.txt", f"label_2/{stem}.txt",
        )]
        temporary = [path.with_suffix(path.suffix + ".tmp") for path in files]
        try:
            Image.frombytes("RGB", (camera.width, camera.height), camera.bgra, "raw", "BGRX").save(
                temporary[0], format="PNG",
            )
            np.asarray(points, dtype="<f4").tofile(str(temporary[1]))
            temporary[2].write_text(calibration(k, view, pose), encoding="ascii")
            temporary[3].write_text("".join(rows), encoding="ascii")
            for src, dst in zip(temporary, files):
                src.replace(dst)
            with (output / "ImageSets/train.txt").open("a", encoding="ascii") as stream:
                stream.write(stem + "\n")
        except Exception:
            for path in temporary + files:
                try:
                    path.unlink()
                except OSError:
                    pass
            raise
        return True

    def _write_loop(self):
        while True:
            try:
                output, frame = self._queue.get(timeout=0.1)
            except Empty:
                with self._lock:
                    if self._closed:
                        return
                continue
            with self._lock:
                index, failed = self._saved, self._error is not None
            saved, error = False, None
            if not failed:
                try:
                    saved = self._write_sample(output, index, frame)
                except Exception as exc:
                    self.logger.exception("KITTI capture failed")
                    error = str(exc)
            with self._lock:
                self._pending -= 1
                self._saved += int(saved)
                if error is not None:
                    self._error = error
                    self._state = "stopping" if self._pending else "error"
                    self._frames.clear()
                if not self._pending and self._state == "stopping":
                    self._state = "error" if self._error else "stopped"
                if self._saved >= self.config.max_frames:
                    self._state = "completed"
                    self._frames.clear()

    def close(self):
        with self._lock:
            self._closed = True
            if self._state == "recording":
                self._state = "stopping" if self._pending else "stopped"
            self._frames.clear()
        self._thread.join()
