"""Local CARLA driving-lane ground truth for the 3D preview."""

from functools import lru_cache

import numpy as np

from .ground_truth import _LIDAR_AXES


def _xyz(vector):
    return np.array((vector.x, vector.y, vector.z), dtype=float)


def _lane_key(waypoint):
    return int(waypoint.road_id), int(waypoint.section_id), int(waypoint.lane_id)


def _edges(waypoint):
    transform = waypoint.transform
    center = _xyz(transform.location)
    center[2] += 0.04
    half_width = _xyz(transform.get_right_vector()) * (waypoint.lane_width / 2)
    return center - half_width, center + half_width


class LaneGroundTruthSource:
    """Sample map geometry once and match the ego against each LiDAR scan's snapshot."""

    def __init__(self, world, ego_id):
        from carla import LaneType

        self.map = world.get_map()
        self.ego_id = ego_id
        self.driving = LaneType.Driving
        self.step = 2.0
        self.radius = 50.0
        self.waypoints = tuple(wp for wp in self.map.generate_waypoints(self.step) if wp.lane_type == self.driving)
        self.centers = np.array([_xyz(wp.transform.location) for wp in self.waypoints]).reshape(-1, 3)
        self._segments = lru_cache(maxsize=4096)(self._build_segments)

    def _build_segments(self, index):
        waypoint = self.waypoints[index]
        left, right = _edges(waypoint)
        triangles = []
        # Follow every mapped driving connection, including branches at junctions.
        for successor in waypoint.next(self.step):
            if successor.lane_type == self.driving:
                end_left, end_right = _edges(successor)
                triangles.extend((left, right, end_right, left, end_right, end_left))
        return _lane_key(waypoint), triangles

    def collect(self, snapshot, lidar_pose):
        ego = snapshot.find(self.ego_id) if snapshot is not None else None
        if ego is None or lidar_pose is None:
            return {"ego_lane": None, "lanes": []}
        location = ego.get_transform().location
        origin = _xyz(location)
        current = self.map.get_waypoint(location, project_to_road=False, lane_type=self.driving)
        if current is not None:
            delta = origin - _xyz(current.transform.location)
            if abs(delta[2]) > 2.5 or abs(delta @ _xyz(current.transform.get_right_vector())) > current.lane_width / 2:
                current = None
        key = _lane_key(current) if current is not None else None
        offset = self.centers - origin
        nearby = (np.einsum("ij,ij->i", offset[:, :2], offset[:, :2]) <= self.radius**2) & (abs(offset[:, 2]) <= 4)
        by_lane = {}
        for index in np.flatnonzero(nearby):
            lane, vertices = self._segments(int(index))
            if vertices:
                by_lane.setdefault(lane, []).extend(vertices)

        view = _LIDAR_AXES @ np.linalg.inv(lidar_pose)
        lanes = []
        for lane, vertices in by_lane.items():
            xyz = np.asarray(vertices) @ view[:3, :3].T + view[:3, 3]
            if np.isfinite(xyz).all():
                lanes.append({"key": list(lane), "vertices": np.round(xyz, 3).ravel().tolist()})
        return {"ego_lane": list(key) if key is not None else None, "lanes": lanes}
