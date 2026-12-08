"""Sample CARLA road geometry and fit a local KITTI road plane."""

from itertools import combinations
from math import cos, radians, sin

import numpy as np


class RoadPlaneSource:
    def __init__(self, world, ego_id):
        import carla

        if not callable(getattr(world, "cast_ray", None)) or not hasattr(carla.CityObjectLabel, "Roads"):
            raise ValueError("road_plane requires CARLA's world.cast_ray() and Roads tag")
        self.world = world
        self.map = world.get_map()
        self.ego_id = ego_id
        self.road_tag = carla.CityObjectLabel.Roads

    def collect(self, snapshot):
        """Query while this synchronous simulator frame is still current."""
        import carla

        ego = snapshot.find(self.ego_id)
        if ego is None:
            return ()
        transform = ego.get_transform()
        origin = transform.location
        lane = self.map.get_waypoint(origin)
        if lane is None:
            return ()
        yaw = radians(transform.rotation.yaw)
        fwd_x, fwd_y = cos(yaw), sin(yaw)
        anchor = lane.transform.location
        up = lane.transform.get_up_vector()
        points = []
        for forward in (2, 5, 8, 11, 14):
            for side in (-2, 0, 2):
                x = origin.x + forward * fwd_x - side * fwd_y
                y = origin.y + forward * fwd_y + side * fwd_x
                z = anchor.z
                if up.z > 0.5:
                    z -= (up.x * (x - anchor.x) + up.y * (y - anchor.y)) / up.z
                local_lane = self.map.get_waypoint(carla.Location(x=x, y=y, z=z))
                if local_lane is None or abs(local_lane.transform.location.z - z) > 2.0:
                    continue
                z = local_lane.transform.location.z
                hits = self.world.cast_ray(carla.Location(x=x, y=y, z=z + 1.0),
                                           carla.Location(x=x, y=y, z=z - 1.0))
                road = [hit.location for hit in hits if hit.label == self.road_tag]
                if road:
                    point = min(road, key=lambda hit: abs(hit.z - z))
                    points.append((point.x, point.y, point.z))
        return points


def fit_road_plane(points, world_to_camera, tolerance=0.12):
    """Robustly fit the dominant near-horizontal world surface, then transform it."""
    points = np.asarray(points, dtype=float).reshape(-1, 3)
    points = points[np.isfinite(points).all(axis=1)]
    minimum = max(6, int(np.ceil(len(points) * 0.65)))
    if len(points) < minimum:
        return None
    origin = points.mean(axis=0)
    centered = points - origin
    best, best_score = None, (0, 0.0)
    # The ray grid contains at most 15 points, so testing every triplet is inexpensive.
    for i, j, k in combinations(range(len(points)), 3):
        normal = np.cross(centered[j] - centered[i], centered[k] - centered[i])
        norm = np.linalg.norm(normal)
        if norm < 1e-6 or abs(normal[2]) < 0.7 * norm:
            continue
        distances = np.abs((centered - centered[i]) @ (normal / norm))
        mask = distances <= tolerance
        count = int(mask.sum())
        if count >= minimum:
            score = (count, -float(distances[mask].sum()))
            if score > best_score:
                best, best_score = mask, score
    if best is None:
        return None
    inliers = centered[best]
    center = inliers.mean(axis=0)
    _, spread, axes = np.linalg.svd(inliers - center, full_matrices=False)
    normal = axes[-1]
    if spread[1] < 0.5 or abs(normal[2]) < 0.7:
        return None
    residuals = np.abs((centered - center) @ normal)
    if np.count_nonzero(residuals <= tolerance) < minimum:
        return None
    world_plane = np.r_[normal, -normal @ (origin + center)]
    camera_plane = np.linalg.solve(np.asarray(world_to_camera).T, world_plane)
    if not np.isfinite(camera_plane).all() or abs(camera_plane[1]) < 0.1:
        return None
    if camera_plane[1] > 0:
        camera_plane = -camera_plane
    return camera_plane / np.linalg.norm(camera_plane[:3])


def format_road_plane(plane):
    return "# Plane\nWidth 4\nHeight 1\n" + " ".join(f"{v:.12g}" for v in plane) + "\n"
