"""Configuration for a rigidly mounted CARLA ray-cast XYZ/intensity LiDAR."""

from dataclasses import dataclass, field
from math import isfinite
from pathlib import Path


def _number(value):
    return type(value) in (int, float) and isfinite(value)


@dataclass(frozen=True)
class LidarConfig:
    channels: int = 64
    range: float = 120.0
    points_per_second: int = 3300000
    upper_fov: float = 2.0
    lower_fov: float = -24.8
    horizontal_fov: float = 360.0
    rotation_frequency: float | None = None
    sensor_tick: float = 0.0
    noise_stddev: float = 0.02
    atmosphere_attenuation_rate: float | None = None
    dropoff_general_rate: float | None = None
    dropoff_intensity_limit: float | None = None
    dropoff_zero_intensity: float | None = None
    location: dict = field(default_factory=lambda: {"x": -0.5, "y": 0.0, "z": 1.8})
    rotation: dict = field(default_factory=dict)

    def __post_init__(self):
        for key in ("channels", "points_per_second"):
            value = getattr(self, key)
            if type(value) is not int or value <= 0:
                raise ValueError(f"{key} must be a positive integer")
        for key in ("range", "horizontal_fov", "rotation_frequency"):
            value = getattr(self, key)
            if key == "rotation_frequency" and value is None:
                continue
            if not _number(value) or value <= 0:
                raise ValueError(f"{key} must be a finite positive number")
        if self.horizontal_fov > 360:
            raise ValueError("horizontal_fov must not exceed 360 degrees")
        if not (all(map(_number, (self.lower_fov, self.upper_fov)))
                and -90 <= self.lower_fov <= self.upper_fov <= 90):
            raise ValueError("vertical FOV must satisfy -90 <= lower_fov <= upper_fov <= 90")
        for key in ("sensor_tick", "noise_stddev", "atmosphere_attenuation_rate"):
            value = getattr(self, key)
            if key == "atmosphere_attenuation_rate" and value is None:
                continue
            if not _number(value) or value < 0:
                raise ValueError(f"{key} must be a finite nonnegative number")
        for key in ("dropoff_general_rate", "dropoff_intensity_limit", "dropoff_zero_intensity"):
            value = getattr(self, key)
            if value is not None and (not _number(value) or not 0 <= value <= 1):
                raise ValueError(f"{key} must be between 0 and 1, or null")
        for key, allowed in (("location", {"x", "y", "z"}), ("rotation", {"pitch", "yaw", "roll"})):
            values = getattr(self, key)
            if not isinstance(values, dict) or not values.keys() <= allowed:
                raise ValueError(f"{key} must be a mapping with {', '.join(sorted(allowed))} fields")
            if not all(map(_number, values.values())):
                raise ValueError(f"{key} values must be finite numbers")

    @classmethod
    def load(cls, path):
        import yaml

        try:
            with Path(path).open(encoding="utf-8") as stream:
                values = yaml.safe_load(stream)
            if not isinstance(values, dict):
                raise ValueError("expected a YAML mapping")
            return cls(**values)
        except (yaml.YAMLError, TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f"{path}: {exc}") from exc

    def attributes(self, fixed_delta):
        keys = ("channels", "range", "points_per_second", "upper_fov", "lower_fov", "horizontal_fov",
                "sensor_tick", "noise_stddev", "atmosphere_attenuation_rate", "dropoff_general_rate",
                "dropoff_intensity_limit", "dropoff_zero_intensity")
        values = {key: str(getattr(self, key)) for key in keys if getattr(self, key) is not None}
        frequency = self.rotation_frequency
        if frequency is None:
            if not _number(fixed_delta) or fixed_delta <= 0:
                raise ValueError("automatic LiDAR rotation_frequency requires a positive world tick interval")
            # CARLA ray casting covers a full sweep per emitted tick with this setting.
            frequency = 1.0 / fixed_delta
        values["rotation_frequency"] = str(frequency)
        return values
