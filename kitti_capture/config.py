"""Ordered CARLA actor-to-KITTI category rules and recording settings."""

from dataclasses import dataclass
from fnmatch import fnmatchcase
from math import isfinite
from pathlib import Path
import re


@dataclass(frozen=True)
class CaptureConfig:
    output_dir: Path
    classes: tuple
    camera: str = "CAM_FRONT"
    frame_stride: int | None = None  # Legacy tick-based sampling.
    max_frames: int = 200
    max_distance: float = 70.0
    include_empty: bool = True
    occlusion: int = 3  # Unknown unless explicitly overridden for a curated scene.
    sample_interval_seconds: float = 0.10

    def label_for(self, type_id):
        return next((label for label, patterns in self.classes
                     if any(fnmatchcase(type_id, pattern) for pattern in patterns)), None)

    @classmethod
    def load(cls, filename):
        import yaml

        try:
            with Path(filename).open(encoding="utf-8") as stream:
                values = yaml.safe_load(stream)
            if not isinstance(values, dict):
                raise ValueError("expected a YAML mapping")
            rules = values.pop("classes", None)
            if not isinstance(rules, dict) or not rules:
                raise ValueError("classes must map each label to a list of actor globs")
            for label, patterns in rules.items():
                if (not isinstance(label, str) or re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", label) is None
                        or not isinstance(patterns, list) or not patterns
                        or not all(isinstance(p, str) and p.strip() for p in patterns)):
                    raise ValueError(f"invalid category rule: {label!r}")
            output = values.get("output_dir")
            if not isinstance(output, str) or not output.strip():
                raise ValueError("output_dir must be a nonempty path")
            values["output_dir"] = Path(output).expanduser().resolve()
            config = cls(classes=tuple((label, tuple(p)) for label, p in rules.items()), **values)
            if not isinstance(config.camera, str) or not config.camera.strip():
                raise ValueError("camera must be a nonempty name")
            if type(config.max_frames) is not int or config.max_frames < 1:
                raise ValueError("max_frames must be a positive integer")
            if config.frame_stride is not None:
                if type(config.frame_stride) is not int or config.frame_stride < 1:
                    raise ValueError("frame_stride must be a positive integer")
                if "sample_interval_seconds" in values:
                    raise ValueError("choose sample_interval_seconds or legacy frame_stride, not both")
            interval = config.sample_interval_seconds
            if type(interval) not in (int, float) or not isfinite(interval) or interval <= 0:
                raise ValueError("sample_interval_seconds must be a finite positive number")
            if (type(config.max_distance) not in (int, float) or not isfinite(config.max_distance)
                    or config.max_distance <= 0 or type(config.include_empty) is not bool):
                raise ValueError("max_distance must be positive and include_empty must be boolean")
            if type(config.occlusion) is not int or config.occlusion not in range(4):
                raise ValueError("occlusion must be an integer from 0 to 3")
            return config
        except (yaml.YAMLError, TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f"{filename}: {exc}") from exc
