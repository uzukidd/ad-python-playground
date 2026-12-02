"""Encode the newest camera image on demand, once per captured frame."""

from io import BytesIO
from threading import Lock
from uuid import uuid4


class CameraPreview:
    def __init__(self, sensor):
        from PIL import Image

        self._image = Image
        self.name = sensor.config.name
        self._sensor = sensor
        self._lock = Lock()
        self._cached_frame = None
        self._jpeg = None
        self._etag = None
        self._stream_id = uuid4().hex
        self._sequence = 0

    def latest(self, if_none_match):
        with self._lock:
            frame = self._sensor.get_single_frame()
            if frame is None:
                return None
            if frame is not self._cached_frame:
                image = self._image.frombytes("RGB", (frame.width, frame.height), frame.bgra, "raw", "BGRX")
                buffer = BytesIO()
                image.save(buffer, format="JPEG", quality=80)
                self._jpeg = buffer.getvalue()
                self._sequence += 1
                self._etag = f'"camera-{self._stream_id}-{self._sequence}"'
                self._cached_frame = frame
            return frame.frame_id, self._etag, None if if_none_match == self._etag else self._jpeg
