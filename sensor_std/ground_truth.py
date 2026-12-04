"""One CARLA ground-truth source for live views and dataset export."""

from dataclasses import dataclass
from fnmatch import fnmatchcase
from math import isfinite
from pathlib import Path
import re
from typing import NamedTuple

import numpy as np

_LIDAR_AXES = np.diag([1, -1, 1, 1])
_SIGNS = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)])
_MESH_COMPONENT = re.compile(r"(.+)_SM_[0-9]+")


@dataclass(frozen=True)
class GroundTruthConfig:
    classes: tuple = ()
    environment_classes: tuple = ()
    max_distance: float = 70.0

    def label_for(self, type_id):
        return next((label for label, patterns in self.classes
                     if any(fnmatchcase(type_id, pattern) for pattern in patterns)), None)

    @classmethod
    def load(cls, filename):
        import yaml

        def read_rules(values, key):
            rules = values.pop(key, {})
            if not isinstance(rules, dict):
                raise ValueError(f"{key} must be a mapping")
            for label, patterns in rules.items():
                if (not isinstance(label, str) or re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", label) is None
                        or not isinstance(patterns, list) or not patterns
                        or not all(isinstance(p, str) and p.strip() for p in patterns)):
                    raise ValueError(f"invalid {key} rule: {label!r}")
            return tuple((label, tuple(p)) for label, p in rules.items())

        try:
            with Path(filename).open(encoding="utf-8") as stream:
                values = yaml.safe_load(stream)
            if not isinstance(values, dict):
                raise ValueError("expected a YAML mapping")
            config = cls(classes=read_rules(values, "classes"),
                         environment_classes=read_rules(values, "environment_classes"), **values)
            dist = config.max_distance
            if type(dist) not in (int, float) or not isfinite(dist) or dist <= 0:
                raise ValueError("max_distance must be a finite positive number")
            return config
        except (yaml.YAMLError, TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f"{filename}: {exc}") from exc


class GroundTruthBox(NamedTuple):
    label: str
    pose: np.ndarray  # Box-center transform in CARLA world coordinates.
    half: np.ndarray  # Half length, width and height.


def _box(label, box, parent_pose=None):
    from carla import Transform

    half = np.array([box.extent.x, box.extent.y, box.extent.z])
    pose = np.asarray(Transform(box.location, box.rotation).get_matrix())
    if parent_pose is not None:
        pose = parent_pose @ pose
    if not np.isfinite(pose).all() or not np.isfinite(half).all() or np.any(half <= 0):
        return None
    return GroundTruthBox(label, pose, half)


def actor_boxes(world, snapshot, ego_id, config):
    for actor in world.get_actors():
        if actor.id == ego_id:
            continue
        label = config.label_for(actor.type_id)
        if label is None:
            continue
        state = snapshot.find(actor.id)
        box = getattr(actor, "bounding_box", None)
        if state is not None and box is not None:
            item = _box(label, box, np.asarray(state.get_transform().get_matrix()))
            if item is not None:
                yield item


def _merge_components(boxes):
    if len(boxes) == 1:
        return boxes[0]
    main = max(boxes, key=lambda box: np.prod(box.half))
    origin, axes = main.pose[:3, 3], main.pose[:3, :3]
    vertices = np.concatenate([(_SIGNS * box.half) @ box.pose[:3, :3].T + box.pose[:3, 3]
                               for box in boxes])
    vertices = (vertices - origin) @ axes
    low, high = vertices.min(axis=0), vertices.max(axis=0)
    pose = main.pose.copy()
    pose[:3, 3] = origin + axes @ ((low + high) / 2)
    return GroundTruthBox(main.label, pose, (high - low) / 2)


def environment_boxes(world, config):
    from carla import CityObjectLabel

    get_objects = getattr(world, "get_environment_objects", None)
    if get_objects is None:
        return ()
    groups = {}
    seen = set()
    for label, tags in config.environment_classes:
        for name in tags:
            tag = getattr(CityObjectLabel, name, None)
            if tag is None:  # Allows shared configs across CARLA versions with different tags.
                continue
            for obj in get_objects(tag):
                if obj.id in seen:
                    continue
                seen.add(obj.id)
                box = _box(label, obj.bounding_box)
                if box is None:
                    continue
                component = _MESH_COMPONENT.fullmatch(obj.name)
                key = (label, component[1]) if component else obj.id
                groups.setdefault(key, []).append(box)
    return tuple(_merge_components(boxes) for boxes in groups.values())


class GroundTruthSource:
    def __init__(self, world, ego_id, config):
        self.world = world
        self.ego_id = ego_id
        self.config = config
        self._environment = None

    def collect(self, frame_id):
        snapshot = self.world.get_snapshot()
        ego = snapshot.find(self.ego_id) if snapshot.frame == frame_id else None
        if ego is None:
            return None
        center = ego.get_transform().location
        origin = np.array([center.x, center.y, center.z])
        if self._environment is None:
            self._environment = environment_boxes(self.world, self.config)
        boxes = tuple(actor_boxes(self.world, snapshot, self.ego_id, self.config)) + self._environment
        return tuple(box for box in boxes
                     if np.linalg.norm(box.pose[:3, 3] - origin) <= self.config.max_distance)


def boxes_in_lidar(boxes, lidar_pose):
    """Convert one shared frame to upright [x, y, z, l, w, h, yaw] boxes."""
    if not boxes:
        return None, None
    world_to_lidar = _LIDAR_AXES @ np.linalg.inv(lidar_pose)
    rows, names = [], []
    for label, pose, half in boxes:
        transform = world_to_lidar @ pose
        heading = transform[:3, 0]
        yaw = np.arctan2(heading[1], heading[0])
        rows.append((*transform[:3, 3], *(2 * half), yaw))
        names.append(label)
    return np.asarray(rows), names
