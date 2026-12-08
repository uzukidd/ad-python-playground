"""KITTI recording and export settings (ground truth is configured separately)."""

from dataclasses import dataclass
from math import isfinite
from pathlib import Path


@dataclass(frozen=True)
class CaptureConfig:
    output_dir: Path
    camera: str = "CAM_FRONT"
    frame_stride: int | None = None  # Legacy tick-based sampling.
    max_frames: int = 200
    include_empty: bool = True
    occlusion: int = 3  # Fixed label when depth-based estimation is disabled.
    sample_interval_seconds: float = 0.10
    occlusion_from_depth: bool = False
    occlusion_depth_tolerance_m: float = 0.15
    occlusion_max_depth_m: float = 50.0
    occlusion_filter: bool = False
    occlusion_min_visible_vertices: int = 3
    occlusion_max_outside_vertices: int = 4
    road_plane: bool = False
    road_plane_fit_tolerance_m: float = 0.12

    @classmethod
    def load(cls, filename):
        import yaml

        try:
            with Path(filename).open(encoding="utf-8") as stream:
                values = yaml.safe_load(stream)
            if not isinstance(values, dict):
                raise ValueError("expected a YAML mapping")
            if values.keys() & {"classes", "environment_classes", "max_distance"}:
                raise ValueError("move classes, environment_classes and max_distance to --gt-config")
            output = values.get("output_dir")
            if not isinstance(output, str) or not output.strip():
                raise ValueError("output_dir must be a nonempty path")
            values["output_dir"] = Path(output).expanduser().resolve()
            config = cls(**values)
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
            if type(config.include_empty) is not bool:
                raise ValueError("include_empty must be boolean")
            if type(config.occlusion) is not int or config.occlusion not in range(4):
                raise ValueError("occlusion must be an integer from 0 to 3")
            for key in ("occlusion_from_depth", "occlusion_filter", "road_plane"):
                if type(getattr(config, key)) is not bool:
                    raise ValueError(f"{key} must be boolean")
            if config.occlusion_filter and not config.occlusion_from_depth:
                raise ValueError("occlusion_filter requires occlusion_from_depth")
            depth = config.occlusion_max_depth_m
            if type(depth) not in (int, float) or not isfinite(depth) or not 0.1 < depth <= 1000:
                raise ValueError("occlusion_max_depth_m must be in (0.1, 1000]")
            tolerance = config.occlusion_depth_tolerance_m
            if (type(tolerance) not in (int, float) or not isfinite(tolerance)
                    or not 0 <= tolerance < depth):
                raise ValueError("occlusion_depth_tolerance_m must be nonnegative and less than occlusion_max_depth_m")
            for key in ("occlusion_min_visible_vertices", "occlusion_max_outside_vertices"):
                value = getattr(config, key)
                if type(value) is not int or value not in range(9):
                    raise ValueError(f"{key} must be an integer from 0 to 8")
            plane_tolerance = config.road_plane_fit_tolerance_m
            if type(plane_tolerance) not in (int, float) or not isfinite(plane_tolerance) or plane_tolerance <= 0:
                raise ValueError("road_plane_fit_tolerance_m must be a finite positive number")
            return config
        except (yaml.YAMLError, TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f"{filename}: {exc}") from exc
