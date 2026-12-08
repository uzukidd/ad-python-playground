"""Latest-frame CARLA camera sensor for raw BGRA images."""

from dataclasses import dataclass, field
from math import isfinite
from pathlib import Path
from typing import NamedTuple


@dataclass(frozen=True)
class CameraConfig:
    name: str = "Front RGB"
    width: int = 960
    height: int = 540
    fov: float = 90.0
    sensor_tick: float = 0.1
    location: dict = field(default_factory=lambda: {"x": 2.0, "y": 0.0, "z": 1.45})
    rotation: dict = field(default_factory=dict)

    def __post_init__(self):
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("camera name must be non-empty text")
        if any(type(value) is not int or value <= 0 for value in (self.width, self.height)):
            raise ValueError("camera width and height must be positive integers")
        if not _finite_number(self.fov) or not 0 < self.fov < 180:
            raise ValueError("camera fov must be in (0, 180) degrees")
        if not _finite_number(self.sensor_tick) or self.sensor_tick < 0:
            raise ValueError("camera sensor_tick must be nonnegative")
        for name, allowed in (("location", {"x", "y", "z"}), ("rotation", {"pitch", "yaw", "roll"})):
            values = getattr(self, name)
            if not isinstance(values, dict) or not values.keys() <= allowed:
                raise ValueError(f"camera {name} must use {', '.join(sorted(allowed))} fields")
            if not all(_finite_number(value) for value in values.values()):
                raise ValueError(f"camera {name} values must be finite numbers")

    @classmethod
    def load(cls, path):
        configs = load_camera_configs(path)
        if len(configs) != 1:
            raise ValueError(f"{path}: expected a single camera")
        return configs[0]


def load_camera_configs(path):
    """Load either a legacy single camera or an ordered rig with shared defaults."""
    import yaml

    try:
        with Path(path).open(encoding="utf-8") as stream:
            values = yaml.safe_load(stream)
        if not isinstance(values, dict):
            raise ValueError("expected a YAML mapping")
        if "cameras" not in values:
            return (CameraConfig(**values),)
        if values.keys() - {"cameras", "defaults"}:
            raise ValueError("rig must contain only cameras and optional defaults")
        defaults, entries = values.get("defaults", {}), values["cameras"]
        if not isinstance(defaults, dict) or "name" in defaults:
            raise ValueError("camera defaults must be a mapping without a name")
        if not isinstance(entries, list) or not entries:
            raise ValueError("cameras must be a nonempty list")
        configs = []
        names = set()
        for entry in entries:
            if not isinstance(entry, dict) or "name" not in entry:
                raise ValueError("each rig camera must be a mapping with a name")
            config = CameraConfig(**{**defaults, **entry})
            if config.name in names:
                raise ValueError(f"duplicate camera name: {config.name}")
            names.add(config.name)
            configs.append(config)
        return tuple(configs)
    except (yaml.YAMLError, TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{path}: {exc}") from exc


def _finite_number(value):
    return type(value) in (int, float) and isfinite(value)


class CameraFrame(NamedTuple):
    frame_id: int
    timestamp: float
    width: int
    height: int
    bgra: bytes
    pose: object = None


class camera_carla:
    """Attach a rigid camera to a vehicle and keep only its latest raw BGRA frame."""

    def __init__(self, carla_world, vehicle, config, *, on_frame=None, blueprint_id="sensor.camera.rgb"):
        self._on_frame = on_frame
        self.blueprint_id = blueprint_id
        self.carla_world = carla_world
        self.vehicle = vehicle
        self.config = config
        self.camera = None
        self._latest_frame = None

    def init_camera(self):
        import carla

        if self.camera is not None:
            return
        config = self.config
        blueprint = self.carla_world.get_blueprint_library().find(self.blueprint_id)
        for attribute, value in (("image_size_x", config.width), ("image_size_y", config.height),
                                 ("fov", config.fov), ("sensor_tick", config.sensor_tick)):
            blueprint.set_attribute(attribute, str(value))
        transform = carla.Transform(carla.Location(**config.location), carla.Rotation(**config.rotation))
        actor = self.carla_world.spawn_actor(
            blueprint, transform, attach_to=self.vehicle, attachment_type=carla.AttachmentType.Rigid,
        )
        try:
            actor.listen(self._camera_callback)
        except BaseException:
            actor.destroy()
            raise
        self.camera = actor

    def _camera_callback(self, image):
        self._latest_frame = CameraFrame(
            image.frame, image.timestamp, image.width, image.height, image.raw_data,
            image.transform.get_matrix() if self._on_frame is not None else None,
        )
        if self._on_frame is not None:
            self._on_frame(self._latest_frame)

    def get_single_frame(self):
        return self._latest_frame

    def close(self):
        actor, self.camera = self.camera, None
        if actor is not None:
            try:
                if actor.is_alive:
                    try:
                        actor.stop()
                    finally:
                        actor.destroy()
            finally:
                self._latest_frame = None
