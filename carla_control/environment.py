"""Optional CARLA environment configuration applied before spawning sensors."""

from dataclasses import dataclass, field
from math import isfinite, pi, sin
from pathlib import Path
import re

import carla

_WEATHER_FIELDS = (
    "cloudiness", "precipitation", "precipitation_deposits", "wind_intensity", "wetness",
    "fog_density", "fog_distance", "fog_falloff", "sun_azimuth_angle", "sun_altitude_angle",
    "scattering_intensity", "mie_scattering_scale", "rayleigh_scattering_scale", "dust_storm",
)
_LIGHT_GROUPS = {"street": "Street", "building": "Building", "other": "Other"}


@dataclass(frozen=True)
class EnvironmentConfig:
    map: str | None = None
    weather_preset: str | None = None
    weather: dict = field(default_factory=dict)
    time_of_day: str | None = None
    day_night_cycle: bool | None = None
    lights: dict = field(default_factory=dict)

    def __post_init__(self):
        if self.map is not None and (not isinstance(self.map, str) or not self.map.strip()):
            raise ValueError("map must be a nonempty map name or null")
        if self.weather_preset is not None and not (
            isinstance(self.weather_preset, str)
            and isinstance(getattr(carla.WeatherParameters, self.weather_preset, None), carla.WeatherParameters)
        ):
            raise ValueError(f"unknown CARLA weather preset: {self.weather_preset!r}")
        if self.time_of_day is not None and not (
            isinstance(self.time_of_day, str) and re.fullmatch(r"(?:[01][0-9]|2[0-3]):[0-5][0-9]", self.time_of_day)
        ):
            raise ValueError('time_of_day must use quoted "HH:MM" (24-hour time) or null')
        if not isinstance(self.weather, dict) or any(
            key not in _WEATHER_FIELDS or not hasattr(carla.WeatherParameters, key)
            or type(value) not in (int, float) or not isfinite(value)
            for key, value in self.weather.items()
        ):
            raise ValueError("weather must map supported CARLA weather fields to finite numbers")
        if self.day_night_cycle is not None and type(self.day_night_cycle) is not bool:
            raise ValueError("day_night_cycle must be true, false or null")
        if not isinstance(self.lights, dict) or any(
            key not in _LIGHT_GROUPS or type(value) is not bool for key, value in self.lights.items()
        ):
            raise ValueError("lights must map street, building or other to booleans")
        if self.lights and self.day_night_cycle is True:
            raise ValueError("manual light overrides require day_night_cycle: false (or null)")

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

    def apply(self, world):
        if self.weather_preset is not None or self.time_of_day is not None or self.weather:
            if self.weather_preset is None:
                weather = world.get_weather()
            else:
                preset = getattr(carla.WeatherParameters, self.weather_preset)
                weather = carla.WeatherParameters()
                for key in _WEATHER_FIELDS:
                    if hasattr(preset, key):
                        setattr(weather, key, getattr(preset, key))
            if self.time_of_day is not None:
                hours, minutes = map(int, self.time_of_day.split(":"))
                phase = (hours + minutes / 60 - 6) * pi / 12
                weather.sun_altitude_angle = 60 * sin(phase)
                weather.sun_azimuth_angle = (90 + (hours + minutes / 60 - 6) * 15) % 360
            for key, value in self.weather.items():
                setattr(weather, key, value)
            world.set_weather(weather)
        if self.day_night_cycle is not None or self.lights:
            manager = world.get_lightmanager()
            manager.set_day_night_cycle(self.day_night_cycle is True)
            for group, enabled in self.lights.items():
                lights = manager.get_all_lights(getattr(carla.LightGroup, _LIGHT_GROUPS[group]))
                (manager.turn_on if enabled else manager.turn_off)(lights)
