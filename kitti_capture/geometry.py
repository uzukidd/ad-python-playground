"""Projection from CARLA world boxes to KITTI object-detection labels."""

from typing import NamedTuple

import numpy as np


_CAM_AXES = np.array([[0, 1, 0, 0], [0, 0, -1, 0], [1, 0, 0, 0], [0, 0, 0, 1]])
_LIDAR_AXES = np.diag([1, -1, 1, 1])
_SIGNS = np.array([[-1, -1, -1], [-1, -1, 1], [-1, 1, -1], [-1, 1, 1],
                   [1, -1, -1], [1, -1, 1], [1, 1, -1], [1, 1, 1]])
_EDGES = [(i, i ^ bit) for i in range(8) for bit in (1, 2, 4) if i < i ^ bit]
_NEAR = 0.1


class ActorBox(NamedTuple):
    label: str
    pose: np.ndarray       # World transform of the CARLA box center and axes.
    half: np.ndarray      # Half length, width and height along the local axes.


def actor_boxes(world, snapshot, ego_id, config):
    """Read box extents from live actors and poses from the exact world snapshot."""
    boxes = []
    for actor in world.get_actors():
        if actor.id == ego_id:
            continue
        label = config.label_for(actor.type_id)
        if label is None:
            continue
        pose = snapshot.find(actor.id)
        box = getattr(actor, "bounding_box", None)
        if pose is None or box is None:
            continue
        half = np.array([box.extent.x, box.extent.y, box.extent.z])
        if not np.isfinite(half).all() or np.any(half <= 0):
            continue
        import carla

        box_local = carla.Transform(box.location, box.rotation).get_matrix()
        box_world = np.asarray(pose.get_transform().get_matrix()) @ box_local
        boxes.append(ActorBox(label, box_world, half))
    return boxes


def intrinsics(width, height, fov):
    f = width / (2 * np.tan(np.deg2rad(fov) / 2))
    return np.array([[f, 0, width / 2], [0, f, height / 2], [0, 0, 1]])


def camera_matrix(camera_pose):
    return _CAM_AXES @ np.linalg.inv(camera_pose)


def calibration(k, world_to_camera, lidar_pose):
    p = np.column_stack((k, np.zeros(3)))
    velo_to_cam = (world_to_camera @ lidar_pose @ _LIDAR_AXES)[:3]
    # A single unrectified camera is exposed as P2 (and duplicated for readers expecting the other slots).
    matrices = [(f"P{i}", p) for i in range(4)] + [("R0_rect", np.eye(3)), ("Tr_velo_to_cam", velo_to_cam)]
    return "".join(f"{key}: " + " ".join(f"{v:.12g}" for v in matrix.ravel()) + "\n"
                   for key, matrix in matrices)


def _wrap(angle):
    return (angle + np.pi) % (2 * np.pi) - np.pi


def labels(boxes, k, world_to_camera, width, height, max_distance, occlusion):
    result = []
    for label, box_pose, half in boxes:
        transform = world_to_camera @ box_pose
        axes, center = transform[:3, :3], transform[:3, 3]
        if not np.isfinite(transform).all() or center[2] <= _NEAR or np.linalg.norm(center) > max_distance:
            continue
        corners = (_SIGNS * half) @ axes.T + center
        front = corners[:, 2] >= _NEAR
        visible = list(corners[front])
        for i, j in _EDGES:
            if front[i] != front[j]:
                t = (_NEAR - corners[i, 2]) / (corners[j, 2] - corners[i, 2])
                visible.append(corners[i] + t * (corners[j] - corners[i]))
        if not visible:
            continue
        pixels = np.asarray(visible) @ k.T
        pixels = pixels[:, :2] / pixels[:, 2, None]
        lo, hi = pixels.min(axis=0), pixels.max(axis=0)
        clipped_lo, clipped_hi = np.maximum(lo, 0), np.minimum(hi, [width - 1, height - 1])
        if np.any(clipped_hi <= clipped_lo):
            continue
        truncation = np.clip(1 - np.prod(clipped_hi - clipped_lo) / np.prod(hi - lo), 0, 1)
        bottom = center - axes[:, 2] * half[2]
        forward = axes[:, 0]
        ry = _wrap(np.arctan2(-forward[2], forward[0]))
        alpha = _wrap(ry - np.arctan2(bottom[0], bottom[2]))
        l, w, h = 2 * half
        coords = [alpha, *clipped_lo, *clipped_hi, h, w, l, *bottom, ry]
        result.append(f"{label} {truncation:.6f} {occlusion} " + " ".join(f"{v:.6f}" for v in coords) + "\n")
    return result
