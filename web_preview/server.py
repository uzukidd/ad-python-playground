"""Loopback HTTP preview for CPU point clouds and boxes, independent of CARLA."""

import errno
import json
import logging
from functools import partial
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from math import isfinite
from pathlib import Path
from threading import Lock, Thread
from time import monotonic, monotonic_ns, perf_counter
from typing import NamedTuple
from urllib.parse import parse_qs, urlsplit

import numpy as np


_DEFAULT_PORT = 8765
_ASSETS = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/viewer.js": ("viewer.js", "text/javascript; charset=utf-8"),
    "/camera.js": ("camera.js", "text/javascript; charset=utf-8"),
    "/recording.js": ("recording.js", "text/javascript; charset=utf-8"),
    "/speed.js": ("speed.js", "text/javascript; charset=utf-8"),
}


class _Frame(NamedTuple):
    body: bytes
    frame_id: int
    source_points: int
    point_count: int
    gt_count: int
    pred_count: int
    published_at: int
    reconstructed: bool = False
    mesh_count: int = 0
    mesh_vertices: int = 0
    compute_seconds: float = 0.0
    reconstruction_seconds: float = 0.0
    confidence_revision: int = 0
    map_payload: dict | None = None

    @property
    def etag(self):
        suffix = "-recon" if self.reconstructed else ""
        revision = f"-c{self.confidence_revision}" if self.confidence_revision else ""
        return f'"{self.published_at}{revision}{suffix}"'


def _encode_boxes(boxes, labels=None, scores=None):
    if boxes is None:
        return b"", []
    boxes = np.asarray(boxes)
    if not boxes.size:
        return b"", []
    if boxes.ndim != 2 or boxes.shape[1] < 7:
        raise ValueError("boxes must have shape (N, >=7)")
    if any(values is not None and len(values) != len(boxes) for values in (labels, scores)):
        raise ValueError("box labels and scores must match the number of boxes")
    boxes = np.asarray(boxes[:, :7], dtype="<f4")
    valid = np.isfinite(boxes).all(axis=1) & (boxes[:, 3:6] > 0).all(axis=1)
    annotations = []
    for i in np.flatnonzero(valid):
        label = str(labels[i]) if labels is not None else "Unknown"
        score = float(scores[i]) if scores is not None else None
        annotations.append((label, score if score is not None and np.isfinite(score) else None))
    return boxes[valid].tobytes(), annotations


class _Handler(BaseHTTPRequestHandler):
    timeout = 3

    def __init__(self, *args, preview):
        self.preview = preview
        super().__init__(*args)

    def log_message(self, *_args):
        pass  # Polling is intentionally quiet.

    def _reply(self, status, body=b"", **headers):
        try:
            self.send_response(status)
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            if status not in (204, 304):
                self.send_header("Content-Length", str(len(body)))
            for name, value in headers.items():
                self.send_header(name.replace("_", "-"), str(value))
            self.end_headers()
            if body:
                self.wfile.write(body)
        except (BrokenPipeError, ConnectionError, TimeoutError):
            pass  # Closing a tab or switching channels must not affect the producer.

    def _local_host(self):
        port = self.server.server_port
        return self.headers.get("Host") in (f"127.0.0.1:{port}", f"localhost:{port}")

    def do_POST(self):
        if not self._local_host() or self.headers.get("Origin") not in (
            None, f'http://{self.headers.get("Host")}',
        ):
            self._reply(403)
            return
        if self.path in ("/api/recording/start", "/api/recording/stop"):
            self._recording_action(self.path.rsplit("/", 1)[-1])
            return
        if self.path != "/api/confidence" or self.preview.confidence_settings()[0] is None:
            self._reply(404)
            return
        if self.headers.get_content_type() != "application/json":
            self._reply(415)
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= 128:
                raise ValueError
            body = json.loads(self.rfile.read(length))
            value = body["threshold"]
            self.preview.set_confidence(value)
        except (ValueError, TypeError, KeyError, OverflowError, TimeoutError):
            self._reply(400)
            return
        self._reply(204)

    def _json(self, status, payload):
        self._reply(status, json.dumps(payload).encode("utf-8"),
                    Content_Type="application/json; charset=utf-8")

    def _recording_action(self, action):
        recorder = self.preview._recorder
        if recorder is None:
            self._reply(404)
            return
        if self.headers.get_content_type() != "application/json":
            self._reply(415)
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= 128 or json.loads(self.rfile.read(length)) != {}:
                raise ValueError
        except (ValueError, TimeoutError):
            self._json(400, {"error": "Expected an empty JSON object"})
            return
        try:
            result = recorder.start() if action == "start" else recorder.stop()
        except ValueError as exc:
            self._json(409, {"error": str(exc)})
        except OSError as exc:
            self._json(500, {"error": str(exc)})
        else:
            self._json(200, result)

    @staticmethod
    def _confidence_headers(value):
        return {} if value is None else {"X_Min_Confidence": value}

    def do_GET(self):
        if not self._local_host():
            self._reply(403)
            return
        target = urlsplit(self.path)
        if target.path in _ASSETS:
            name, content_type = _ASSETS[target.path]
            self._reply(200, Path(__file__).with_name(name).read_bytes(), Content_Type=content_type)
        elif target.path == "/api/speed":
            with self.preview._lock:
                speed_kmh = self.preview._speed_kmh
            if speed_kmh is None:
                self._reply(204)
            else:
                self._json(200, {"speed_kmh": speed_kmh})
        elif target.path == "/api/recording":
            if self.preview._recorder is None:
                self._reply(404)
            else:
                self._json(200, self.preview._recorder.status())
        elif target.path in ("/api/camera", "/api/cameras"):
            names = tuple(self.preview._cameras)
            payload = names if target.path == "/api/cameras" else next(iter(names), None)
            road_camera = next((i for i, camera in enumerate(self.preview._cameras.values())
                                if camera.road_plane_enabled), -1)
            self._reply(200, json.dumps(payload).encode("utf-8"), X_Road_Plane_Camera=road_camera,
                        Content_Type="application/json; charset=utf-8")
        elif target.path == "/api/camera/frame":
            query = parse_qs(target.query, keep_blank_values=True)
            names = query.get("name")
            camera = (next(iter(self.preview._cameras.values()), None) if names is None
                      else self.preview._cameras.get(names[0]))
            if camera is None:
                self._reply(404)
                return
            try:
                frame = camera.latest(self.headers.get("If-None-Match"), road_plane=query.get("road_plane") == ["1"])
            except (ImportError, OSError, ValueError):
                self._reply(503)
                return
            if frame is None:
                self._reply(204)
            else:
                frame_id, etag, jpeg, road_drawn = frame
                if jpeg is None:
                    self._reply(304, ETag=etag)
                else:
                    self._reply(200, jpeg, Content_Type="image/jpeg", ETag=etag, X_Frame_Id=frame_id,
                                X_Road_Plane=int(road_drawn))
        elif target.path == "/api/channels":
            body = json.dumps(self.preview.channels).encode("utf-8")
            self._reply(
                200, body, Content_Type="application/json; charset=utf-8",
                X_Recon_Enabled=int(self.preview._reconstruct is not None),
                X_Tracking_Enabled=int(self.preview._tracking),
                X_Lane_GT_Enabled=int(self.preview._lane_gt),
                **self._confidence_headers(self.preview.confidence_settings()[0]),
            )
        elif target.path == "/api/map":
            query = parse_qs(target.query)
            channel = query.get("channel", [""])[0]
            if channel not in self.preview._maps:
                self._reply(404)
                return
            try:
                requested = query.get("frame_id", [None])[0]
                frame_id = None if requested is None else int(requested)
            except ValueError:
                self._reply(400)
                return
            with self.preview._lock:
                maps = self.preview._maps[channel]
                payload = maps.get(frame_id if frame_id is not None else next(reversed(maps), None))
                recon = self.preview._recon_frames.get(channel)
                if payload is None and recon is not None and recon.frame_id == frame_id:
                    payload = recon.map_payload
            if payload is None:
                self._reply(204)
            else:
                self._json(200, payload)
        elif target.path in ("/api/frame", "/api/points"):
            query = parse_qs(target.query)
            channel = query.get("channel", [""])[0]
            request_reconstruction = (
                target.path == "/api/frame" and query.get("reconstruction") == ["1"]
                and self.preview._reconstruct is not None
            )
            with self.preview._lock:
                known_channel = channel in self.preview._frames
                frame = self.preview._frames.get(channel)
                confidence_headers = self._confidence_headers(self.preview._confidence)
                if request_reconstruction and known_channel:
                    self.preview._recon_requested[channel] = monotonic()
                    frame = self.preview._recon_frames.get(channel, frame)
                if (target.path == "/api/frame" and frame is not None
                        and frame.confidence_revision != self.preview._confidence_revision):
                    frame = None
            if not known_channel:
                self._reply(404)
            elif frame is None:
                self._reply(204, **confidence_headers)
            elif self.headers.get("If-None-Match") == frame.etag:
                self._reply(304, ETag=frame.etag, **confidence_headers)
            else:
                body, frame_counts = frame.body, {}
                if target.path == "/api/points":
                    body = memoryview(body)[:frame.point_count * 12]
                else:
                    frame_counts = {
                        "X_GT_Count": frame.gt_count, "X_Pred_Count": frame.pred_count,
                        "X_Recon_Count": frame.mesh_count, "X_Recon_Vertices": frame.mesh_vertices,
                        "X_Recon_Snapshot": int(frame.reconstructed),
                    }
                self._reply(
                    200, body, Content_Type="application/octet-stream",
                    ETag=frame.etag, X_Frame_Id=frame.frame_id,
                    X_Source_Points=frame.source_points, X_Point_Count=frame.point_count,
                    **frame_counts, **confidence_headers,
                )
        else:
            self._reply(404)


class WebPointCloudPreview:
    """Keep one point cloud and box snapshot per channel on a background server."""

    def __init__(self, channels, port=None, *, max_points=60_000, max_fps=10,
                 reconstruct=None, ego_mesh=None, logger=None, confidence=None, tracking=False,
                 camera=None, cameras=(), recorder=None, lane_gt=False, reconstruction_config=None):
        if max_points < 1 or max_fps <= 0:
            raise ValueError("max_points and max_fps must be positive")
        self.channels = tuple(dict.fromkeys(channels))
        self._frames = dict.fromkeys(self.channels)
        self._lane_gt = lane_gt
        self._maps = {channel: {} for channel in self.channels} if lane_gt else {}
        self._lock = Lock()
        self._speed_kmh = None
        self._confidence = None if confidence is None else self._validate_confidence(confidence)
        self._confidence_revision = 0
        self._port = port
        self._max_points = max_points
        self._interval_ns = max(1, int(1e9 / max_fps))
        self._server = self._thread = None
        self._reconstruct = reconstruct
        self._reconstruction_config = reconstruction_config
        self._tracking = tracking
        self._recorder = recorder
        camera_previews = ((camera,) if camera is not None else ()) + tuple(cameras)
        self._cameras = {preview.name: preview for preview in camera_previews}
        if len(self._cameras) != len(camera_previews):
            raise ValueError("camera names must be unique")
        self.camera_name = next(iter(self._cameras), None)
        self._ego_mesh_bytes = (
            b"" if ego_mesh is None else np.asarray(ego_mesh, dtype="<f4").tobytes()
        )
        self._logger = logger or logging.getLogger(__name__)
        self._recon_frames = {}
        self._recon_requested = {}
        self._recon_worker = None

    @staticmethod
    def _validate_confidence(value):
        if type(value) not in (int, float) or not 0 <= value <= 1:
            raise ValueError("confidence must be a number from 0 to 1")
        return float(value)

    def publish_speed(self, speed_kmh):
        """Publish the latest ego speed independently of sensor frames."""
        with self._lock:
            self._speed_kmh = speed_kmh if speed_kmh is not None and isfinite(speed_kmh) else None

    def confidence_settings(self):
        with self._lock:
            return self._confidence, self._confidence_revision

    def set_confidence(self, value):
        value = self._validate_confidence(value)
        with self._lock:
            if self._confidence is None:
                raise ValueError("confidence control is disabled")
            if value != self._confidence:
                self._confidence = value
                self._confidence_revision += 1
                self._recon_frames.clear()

    def start(self):
        """Start on the requested port, or try the default and then a free port."""
        if self._server is None:
            handler = partial(_Handler, preview=self)
            port = _DEFAULT_PORT if self._port is None else self._port
            try:
                server = ThreadingHTTPServer(("127.0.0.1", port), handler)
            except OSError as e:
                if self._port is not None or not (
                    e.errno in (errno.EADDRINUSE, errno.EACCES)
                    or getattr(e, "winerror", None) in (10013, 10048)
                ):
                    raise
                server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
            thread = Thread(
                target=server.serve_forever, kwargs={"poll_interval": 0.1},
                name="web-point-cloud-preview", daemon=True,
            )
            try:
                if self._reconstruct is not None:
                    from .reconstruction import ReconstructionWorker

                    self._recon_worker = ReconstructionWorker(
                        self._reconstruct, self._complete_reconstruction, self._logger, self._reconstruction_config,
                    )
                thread.start()
            except BaseException:
                if self._recon_worker is not None:
                    self._recon_worker.close()
                    self._recon_worker = None
                server.server_close()
                raise
            self._server, self._thread = server, thread
        return f"http://127.0.0.1:{self._server.server_port}/"

    def publish(
        self, channel, frame_id, points, *, gt_boxes=None, pred_boxes=None,
        gt_labels=None, pred_labels=None, pred_scores=None, compute_seconds=0.0,
        confidence_revision=None, tracks=None, reconstruction_tracking=None, lane_map=None,
    ):
        """Publish points (N, >=3) and optional boxes (M, >=7) from CPU arrays.

        A frame contains XYZ points, then GT and predicted box geometry as
        little-endian float32, then UTF-8 JSON annotations (one [label, score]
        pair per box). Geometry is [x, y, z, dx, dy, dz, yaw] with center
        coordinates and yaw around +Z in radians. Labels and scores are
        aligned with the corresponding input box rows; GT has no score.
        ``reconstruction_tracking`` carries the CARLA scan frame, detection-to-track
        assignments and active track IDs for tracked mesh fitting.
        ``compute_seconds`` is the producer-side time before publishing, for
        same-frame timing logs only. Publication never waits on browser I/O.
        """
        if channel not in self._frames:
            return
        started = perf_counter()
        now = monotonic_ns()
        with self._lock:
            if confidence_revision is None:
                confidence_revision = self._confidence_revision
            if confidence_revision != self._confidence_revision:
                return
            previous = self._frames[channel]
        if (previous is not None and previous.confidence_revision == confidence_revision
                and now - previous.published_at < self._interval_ns):
            return
        if points.ndim != 2 or points.shape[1] < 3:
            raise ValueError("points must have shape (N, >=3)")

        source_points = len(points)
        xyz = points[:, :3]
        if source_points > self._max_points:
            indices = np.linspace(0, source_points - 1, self._max_points, dtype=np.intp)
            xyz = xyz[indices]
        point_bytes = np.asarray(xyz, dtype="<f4").tobytes()
        gt_bytes, gt_annotations = _encode_boxes(gt_boxes, gt_labels)
        pred_bytes, pred_annotations = _encode_boxes(pred_boxes, pred_labels, pred_scores)
        annotations = {"gt": gt_annotations, "pred": pred_annotations}
        if self._tracking:
            annotations["tracks"] = [
                [int(track_id), trail_points.ravel().tolist()]
                for track_id, trail in (() if tracks is None else tracks)
                if (trail_points := np.asarray(trail)).ndim == 2
                and trail_points.shape[1] == 3 and len(trail_points) >= 2
                and np.isfinite(trail_points).all()
            ]
        annotation_bytes = json.dumps(
            annotations,
            ensure_ascii=False, allow_nan=False, separators=(",", ":"),
        ).encode("utf-8")
        frame = _Frame(
            b"".join((point_bytes, gt_bytes, pred_bytes, annotation_bytes)), int(frame_id),
            source_points, len(xyz), len(gt_annotations), len(pred_annotations), now,
            compute_seconds=compute_seconds + (perf_counter() - started),
            confidence_revision=confidence_revision,
            map_payload={**lane_map, "frame_id": int(frame_id)} if self._lane_gt and lane_map is not None else None,
        )
        with self._lock:
            if confidence_revision != self._confidence_revision:
                return
            self._frames[channel] = frame
            if frame.map_payload is not None:
                maps = self._maps[channel]
                maps[frame.frame_id] = frame.map_payload
                if len(maps) > 16:
                    del maps[next(iter(maps))]
            last_request = self._recon_requested.get(channel)
        worker = self._recon_worker
        if worker is not None and last_request is not None and monotonic() - last_request < 2:
            worker.submit(channel, frame, points, pred_boxes, pred_labels, pred_scores,
                          tracking=reconstruction_tracking)

    def latest_reconstruction_timing(self, channel):
        """Return (frame ID, pipeline seconds, reconstruction seconds), if available."""
        with self._lock:
            frame = self._recon_frames.get(channel)
        if frame is None:
            return None
        return frame.frame_id, frame.compute_seconds, frame.reconstruction_seconds

    def _complete_reconstruction(self, channel, frame, meshes, reconstruction_seconds):
        mesh_bytes = [np.asarray(vertices, dtype="<f4").tobytes() for vertices in meshes]
        if self._ego_mesh_bytes:
            mesh_bytes.insert(0, self._ego_mesh_bytes)
        geometry_end = (frame.point_count * 3 + (frame.gt_count + frame.pred_count) * 7) * 4
        body = b"".join((frame.body[:geometry_end], *mesh_bytes, frame.body[geometry_end:]))
        snapshot = frame._replace(
            body=body, reconstructed=True, mesh_count=len(mesh_bytes),
            mesh_vertices=sum(map(len, mesh_bytes)) // 12,
            reconstruction_seconds=reconstruction_seconds,
        )
        with self._lock:
            if self._recon_worker is not None and frame.confidence_revision == self._confidence_revision:
                self._recon_frames[channel] = snapshot

    def close(self):
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
            self._thread.join()
            self._server = self._thread = None
        if self._recon_worker is not None:
            self._recon_worker.close()
            self._recon_worker = None
        with self._lock:
            self._recon_frames.clear()
            self._recon_requested.clear()
