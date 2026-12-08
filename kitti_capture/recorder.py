"""Collect matching simulation frames and write KITTI samples off the tick thread."""

from contextlib import ExitStack
from queue import Empty, Full, Queue
from threading import Lock, Thread

import numpy as np

from .geometry import calibration, camera_matrix, intrinsics, labels
from .occlusion import decode_depth
from .road_plane import fit_road_plane, format_road_plane


_SAMPLE_FILES = {"image_2": ".png", "velodyne": ".bin", "calib": ".txt", "label_2": ".txt"}
_TRAIN_INDEX = "ImageSets/train.txt"


def _next_sample_index(output):
    """Reserve IDs from existing files (including incomplete samples) and the split index."""
    highest = -1
    for folder, suffix in (_SAMPLE_FILES | {"planes": ".txt"}).items():
        for path in (output / "training" / folder).glob(f"*{suffix}"):
            if path.stem.isascii() and path.stem.isdecimal():
                highest = max(highest, int(path.stem))
    with (output / _TRAIN_INDEX).open("rb") as stream:
        for line in stream:
            stem = line.strip()
            if stem.isdigit():
                highest = max(highest, int(stem))
    return highest + 1


class KittiRecorder:
    def __init__(self, config, camera_fov, logger):
        self.config = config
        self.camera_fov = camera_fov
        self.logger = logger
        self._files = _SAMPLE_FILES | ({"planes": ".txt"} if config.road_plane else {})
        self._required = {"camera", "lidar", "boxes"} | ({"depth"} if config.occlusion_from_depth else set())
        self._skipped_no_plane = 0
        self._lock = Lock()
        self._queue = Queue(maxsize=8)
        self._frames = {}
        self._newest = -1
        self._last = -1
        self._last_timestamp = None
        self._saved = 0
        self._next_index = 0
        self._pending = 0
        self._state = "idle"
        self._output = None
        self._error = None
        self._closed = False
        self._thread = Thread(target=self._write_loop, name="kitti-capture-writer", daemon=True)
        self._thread.start()

    def _status(self):
        return dict(state=self._state, saved=self._saved, skipped_no_plane=self._skipped_no_plane,
                    output=str(self._output) if self._output is not None else None, error=self._error)

    def status(self):
        with self._lock:
            return self._status()

    def start(self):
        with self._lock:
            if self._closed or self._state in ("recording", "stopping"):
                raise ValueError("capture is busy or closed")
            output = self.config.output_dir
            for folder in self._files:
                (output / "training" / folder).mkdir(parents=True, exist_ok=True)
            (output / "ImageSets").mkdir(parents=True, exist_ok=True)
            with (output / _TRAIN_INDEX).open("ab"):
                pass
            self._next_index = _next_sample_index(output)
            self._output, self._state, self._error = output, "recording", None
            self._frames.clear()
            self._newest = self._last = -1
            self._last_timestamp = None
            self._saved = self._skipped_no_plane = 0
            return self._status()

    def stop(self):
        with self._lock:
            if self._state == "recording":
                self._state = "stopping" if self._pending else "stopped"
                self._frames.clear()
            return self._status()

    def _too_soon(self, frame_id, timestamp):
        if self._last_timestamp is None:
            return False
        stride = self.config.frame_stride
        if stride is not None:
            return frame_id - self._last < stride
        # Allow floating-point roundoff at exact sensor intervals.
        return timestamp - self._last_timestamp + 1e-7 < self.config.sample_interval_seconds

    def wants_road_points(self, frame_id, timestamp):
        with self._lock:
            return (self.config.road_plane and self._state == "recording" and frame_id > self._last
                    and self._saved + self._pending < self.config.max_frames
                    and not self._queue.full() and not self._too_soon(frame_id, timestamp))

    def _add(self, frame_id, **parts):
        if frame_id is None:
            return
        with self._lock:
            if self._state != "recording" or frame_id <= self._last:
                return
            self._newest = max(self._newest, frame_id)
            oldest = self._newest - 31
            if frame_id < oldest:
                return
            self._frames.setdefault(frame_id, {}).update(parts)
            for past in tuple(self._frames):
                if past < oldest:
                    del self._frames[past]
            frame = self._frames[frame_id]
            if not self._required <= frame.keys() or self._saved + self._pending >= self.config.max_frames:
                return
            timestamp = frame["camera"].timestamp
            if self._too_soon(frame_id, timestamp):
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
        self._add(frame_id, lidar=(points, pose))

    def add_camera(self, frame):
        if frame.pose is not None:
            self._add(frame.frame_id, camera=frame)

    def add_depth(self, frame):
        if self.config.occlusion_from_depth and frame.pose is not None:
            self._add(frame.frame_id, depth=frame)

    def add_ground_truth(self, frame_id, boxes, road_points=()):
        """Accept world-space boxes and road hits queried before the next tick."""
        self._add(frame_id, boxes=boxes, road_points=road_points)

    def _write_sample(self, output, index, frame):
        from PIL import Image

        camera = frame["camera"]
        points, pose = frame["lidar"]
        k = intrinsics(camera.width, camera.height, self.camera_fov)
        view = camera_matrix(camera.pose)
        depth = None
        if self.config.occlusion_from_depth:
            depth_frame = frame["depth"]
            if ((depth_frame.width, depth_frame.height) != (camera.width, camera.height)
                    or not np.allclose(depth_frame.pose, camera.pose, rtol=0, atol=1e-4)):
                raise ValueError("KITTI RGB and depth camera geometry do not match")
            depth = decode_depth(depth_frame)
        rows = labels(frame["boxes"], k, view, camera.width, camera.height, self.config.occlusion,
                      depth=depth, config=self.config)
        if not rows and not self.config.include_empty:
            return False
        if self.config.road_plane:
            plane = fit_road_plane(frame["road_points"], view, self.config.road_plane_fit_tolerance_m)
            if plane is None:
                with self._lock:
                    self._skipped_no_plane += 1
                return False

        stem = f"{index:06d}"
        created = []
        try:
            with ExitStack() as stack:
                streams = {}
                for folder, suffix in self._files.items():
                    path = output / "training" / folder / (stem + suffix)
                    streams[folder] = stack.enter_context(path.open("xb"))
                    created.append(path)
                Image.frombytes("RGB", (camera.width, camera.height), camera.bgra, "raw", "BGRX").save(
                    streams["image_2"], format="PNG",
                )
                np.asarray(points, dtype="<f4").tofile(streams["velodyne"])
                streams["calib"].write(calibration(k, view, pose).encode("ascii"))
                streams["label_2"].write("".join(rows).encode("ascii"))
                if self.config.road_plane:
                    streams["planes"].write(format_road_plane(plane).encode("ascii"))
            with (output / _TRAIN_INDEX).open("ab+") as stream:
                # Preserve an existing final ID even if the file has no trailing newline.
                stream.seek(0, 2)
                separator = b""
                if stream.tell():
                    stream.seek(-1, 2)
                    if stream.read(1) != b"\n":
                        separator = b"\n"
                stream.write(separator + stem.encode("ascii") + b"\n")
        except Exception:
            for path in created:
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
                index, failed = self._next_index, self._error is not None
            saved, error = False, None
            if not failed:
                try:
                    saved = self._write_sample(output, index, frame)
                except Exception as exc:
                    self.logger.exception("KITTI capture failed")
                    error = str(exc)
            with self._lock:
                self._pending -= 1
                if saved:
                    self._saved += 1
                    self._next_index += 1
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
