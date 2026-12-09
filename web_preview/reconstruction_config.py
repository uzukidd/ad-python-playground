"""Settings for GCPR16 vehicle reconstruction in the Web preview."""

from dataclasses import dataclass
from math import isfinite
from pathlib import Path


@dataclass(frozen=True)
class ReconstructionConfig:
    matrices_dir: Path | None = None
    refit_interval_frames: int = 10
    min_consecutive_hits: int = 3
    max_candidate_boxes: int = 8
    max_fitted_vehicles: int = 5
    max_distance_m: float = 45.0
    min_points: int = 20
    fit_iterations: int = 3
    max_solver_iterations: int = 16
    cost_tolerance: float = 0.1
    untracked_fit_interval_seconds: float = 0.5

    def __post_init__(self):
        for key in ("refit_interval_frames", "min_consecutive_hits", "max_candidate_boxes",
                    "max_fitted_vehicles", "min_points", "fit_iterations", "max_solver_iterations"):
            value = getattr(self, key)
            if type(value) is not int or value <= 0:
                raise ValueError(f"{key} must be a positive integer")
        for key in ("max_distance_m", "cost_tolerance", "untracked_fit_interval_seconds"):
            value = getattr(self, key)
            if type(value) not in (int, float) or not isfinite(value) or value <= 0:
                raise ValueError(f"{key} must be a finite positive number")
        if self.max_fitted_vehicles > self.max_candidate_boxes:
            raise ValueError("max_fitted_vehicles must not exceed max_candidate_boxes")

    @classmethod
    def load(cls, filename):
        import yaml

        path = Path(filename).expanduser().resolve()
        try:
            with path.open(encoding="utf-8") as stream:
                values = yaml.safe_load(stream)
            if not isinstance(values, dict):
                raise ValueError("expected a YAML mapping")
            matrices = values.get("matrices_dir")
            if matrices is not None:
                if not isinstance(matrices, str) or not matrices.strip():
                    raise ValueError("matrices_dir must be a nonempty path or null")
                values["matrices_dir"] = (path.parent / Path(matrices).expanduser()).resolve()
            return cls(**values)
        except (yaml.YAMLError, TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f"{path}: {exc}") from exc
