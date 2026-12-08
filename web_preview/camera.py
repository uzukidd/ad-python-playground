"""Encode the newest camera image on demand, once per captured frame."""

from io import BytesIO
from threading import Lock
from time import monotonic
from uuid import uuid4


class CameraPreview:
    def __init__(self, sensor, *, road_plane_tolerance=None):
        from PIL import Image

        self._image = Image
        self.name = sensor.config.name
        self._sensor = sensor
        self._lock = Lock()
        self._cached = {}
        self._stream_id = uuid4().hex
        self._sequence = 0
        self._road_plane_tolerance = road_plane_tolerance
        self._road_lock = Lock()
        self._road_requested_at = float("-inf")
        self._road_frames = {}

    @property
    def road_plane_enabled(self):
        return self._road_plane_tolerance is not None

    def wants_road_points(self):
        with self._road_lock:
            return monotonic() - self._road_requested_at < 1.0

    def add_road_points(self, frame_id, points):
        with self._road_lock:
            self._road_frames[frame_id] = tuple(points)
            for old in tuple(self._road_frames):
                if old < frame_id - 31:
                    del self._road_frames[old]

    def latest(self, if_none_match, *, road_plane=False):
        road_plane = road_plane and self.road_plane_enabled
        with self._lock:
            frame = self._sensor.get_single_frame()
            points = None
            if road_plane:
                with self._road_lock:
                    self._road_requested_at = monotonic()
                    if frame is not None:
                        points = self._road_frames.get(frame.frame_id)
            if frame is None:
                return None
            cached = self._cached.get(road_plane)
            if cached is None or frame is not cached[0] or points is not cached[1]:
                image = self._image.frombytes("RGB", (frame.width, frame.height), frame.bgra, "raw", "BGRX")
                drawn = False
                if points:
                    from .road_plane import draw_road_plane

                    drawn = draw_road_plane(image, frame, self._sensor.config.fov, points, self._road_plane_tolerance)
                buffer = BytesIO()
                image.save(buffer, format="JPEG", quality=80)
                self._sequence += 1
                etag = f'"camera-{self._stream_id}-{self._sequence}"'
                cached = self._cached[road_plane] = (frame, points, etag, buffer.getvalue(), drawn)
            _, _, etag, jpeg, drawn = cached
            return frame.frame_id, etag, None if if_none_match == etag else jpeg, drawn
