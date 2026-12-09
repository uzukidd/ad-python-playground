import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np

from sensor_std.lane_ground_truth import LaneGroundTruthSource


class LaneGroundTruthTests(unittest.TestCase):
    def test_nearby_lanes_use_map_connections_and_the_scan_pose(self):
        import carla

        def waypoint(x, y, road, lane=-1, z=0):
            return SimpleNamespace(
                road_id=road, section_id=0, lane_id=lane, lane_width=4,
                lane_type=carla.LaneType.Driving,
                transform=carla.Transform(carla.Location(x=x, y=y, z=z)), next=Mock(return_value=[]),
            )

        current = waypoint(10, 2, 1)
        adjacent = waypoint(10, 6, 1, -2)
        nearby = waypoint(20, 12, 2)
        overhead = waypoint(11, 2, 3, z=8)
        distant = waypoint(80, 2, 4)
        current.next.return_value = [waypoint(12, 2, 1), waypoint(12, 3, 5)]
        adjacent.next.return_value = [waypoint(12, 6, 1, -2)]
        nearby.next.return_value = [waypoint(22, 12, 2)]
        road_map = SimpleNamespace(generate_waypoints=lambda _: [current, adjacent, nearby, overhead, distant],
                                   get_waypoint=Mock(return_value=current))
        source = LaneGroundTruthSource(SimpleNamespace(get_map=lambda: road_map), 42)
        snapshot = SimpleNamespace(find=Mock(return_value=SimpleNamespace(get_transform=lambda: current.transform)))
        scan_pose = carla.Transform(carla.Location(x=10, y=2, z=2)).get_matrix()

        result = source.collect(snapshot, scan_pose)
        self.assertEqual(result["ego_lane"], [1, 0, -1])
        self.assertEqual([lane["key"] for lane in result["lanes"]], [[1, 0, -1], [1, 0, -2], [2, 0, -1]])
        vertices = np.array(result["lanes"][0]["vertices"]).reshape(-1, 3)
        self.assertEqual(len(vertices), 12)
        np.testing.assert_allclose(vertices[:3], [[0, 2, -1.96], [0, -2, -1.96], [2, -2, -1.96]])
        snapshot.find.assert_called_once_with(42)
        overhead.next.assert_not_called()
        distant.next.assert_not_called()

        road_map.get_waypoint.return_value = None
        off_road = source.collect(snapshot, scan_pose)
        self.assertIsNone(off_road["ego_lane"])
        self.assertEqual(off_road["lanes"], result["lanes"])
        current.next.assert_called_once_with(2.0)
        self.assertEqual(source.collect(None, scan_pose), {"ego_lane": None, "lanes": []})
