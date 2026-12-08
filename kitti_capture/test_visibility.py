import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np

from kitti_capture import CaptureConfig
from kitti_capture.geometry import camera_matrix, intrinsics, labels
from kitti_capture.occlusion import corner_visibility, decode_depth
from kitti_capture.road_plane import RoadPlaneSource, fit_road_plane, format_road_plane
from sensor_std.camera_std import CameraFrame


def depth_frame(frame_id, meters, pose=None, timestamp=1.0):
    packed = int(round(meters * 16777215 / 1000))
    bgra = bytes((packed >> 16, (packed >> 8) & 255, packed & 255, 255))
    return CameraFrame(frame_id, timestamp, 100, 60, bgra * 6000, np.eye(4) if pose is None else pose)


def road_grid():
    return [(x, y, 0) for x in (2, 5, 8) for y in (-2, 0, 2)]


class VisibilityTests(unittest.TestCase):
    def test_depth_bgra_encoding(self):
        for meters in (0, 1, 50, 1000):
            np.testing.assert_allclose(decode_depth(depth_frame(1, meters)), meters, atol=5e-5)

    def test_neighbours_tolerance_and_outside(self):
        depth = np.full((60, 100), 9.0)
        k = intrinsics(100, 60, 90)
        corners = [(0, 0, 10), (0, 0, 50), (0, 0, -1), (11, 0, 10), (0, 0, 9.1)]
        self.assertEqual(corner_visibility(corners, k, depth, 50, .15, .1), (1, 3, 2))
        depth[30, 50] = 100
        self.assertEqual(corner_visibility(corners, k, depth, 50, .15, .1), (1, 3, 2))
        depth[31, 51] = 10
        self.assertEqual(corner_visibility(corners, k, depth, 50, .15, .1), (2, 3, 2))

    def test_label_grades_and_optional_filter_do_not_change_truncation(self):
        k, view = intrinsics(100, 60, 90), camera_matrix(np.eye(4))
        pose = np.eye(4)
        pose[:3, 3] = (10, 0, 0)
        box = [("Car", pose, np.ones(3))]
        for meters, expected in ((30, 0), (9, 1), (3, 2), (0, 3)):
            cfg = CaptureConfig(Path('.'), occlusion_from_depth=True)
            rows = labels(box, k, view, 100, 60, 3, depth=decode_depth(depth_frame(3, meters)), config=cfg)
            self.assertEqual(rows[0].split()[1:3], ["0.000000", str(expected)])
        cfg = CaptureConfig(Path('.'), occlusion_from_depth=True, occlusion_filter=True)
        self.assertEqual(labels(box, k, view, 100, 60, 3, depth=np.full((60, 100), 3), config=cfg), [])
        cfg = CaptureConfig(Path('.'), occlusion_from_depth=True, occlusion_filter=True,
                            occlusion_max_outside_vertices=1)
        pose[1, 3] = 9
        self.assertEqual(labels(box, k, view, 100, 60, 3, depth=np.full((60, 100), 30), config=cfg), [])

    def test_config_validates_feature_switches_and_thresholds(self):
        cases = (("occlusion_filter: true", "requires occlusion_from_depth"),
                 ("occlusion_from_depth: 1", "must be boolean"),
                 ("road_plane: 'false'", "must be boolean"),
                 ("occlusion_max_depth_m: 0.01", "occlusion_max_depth_m"),
                 ("occlusion_depth_tolerance_m: -1", "occlusion_depth_tolerance_m"),
                 ("occlusion_max_outside_vertices: 9", "occlusion_max_outside_vertices"),
                 ("road_plane_fit_tolerance_m: .inf", "road_plane_fit_tolerance_m"))
        with TemporaryDirectory() as temp:
            path = Path(temp) / "capture.yaml"
            for setting, message in cases:
                with self.subTest(setting=setting):
                    path.write_text(f"output_dir: out\n{setting}\n")
                    with self.assertRaisesRegex(ValueError, message):
                        CaptureConfig.load(path)


class RoadPlaneTests(unittest.TestCase):
    def test_flat_road_and_camera_height_use_correct_sign(self):
        pose = np.eye(4)
        pose[2, 3] = 1.5
        plane = fit_road_plane(road_grid(), camera_matrix(pose))
        np.testing.assert_allclose(plane, [0, -1, 0, 1.5], atol=1e-8)
        lines = format_road_plane(plane).splitlines()
        self.assertEqual(lines[:3], ["# Plane", "Width 4", "Height 1"])
        np.testing.assert_allclose(np.fromstring(lines[3], sep=' '), plane)

    def test_slope_and_outlier_in_camera_frame(self):
        points = [(x, y, .12*x + .04*y) for x, y, _ in road_grid()]
        pose = np.eye(4)
        pose[:3, 3] = (2, 1, 2)
        pitch = .2
        pose[:3, :3] = ((np.cos(pitch), 0, -np.sin(pitch)), (0, 1, 0),
                        (np.sin(pitch), 0, np.cos(pitch)))
        view = camera_matrix(pose)
        plane = fit_road_plane([*points, (2, 2, 3), (5, 2, 3)], view, .05)
        camera_points = np.column_stack((points, np.ones(len(points)))) @ view.T
        np.testing.assert_allclose(camera_points @ plane, 0, atol=1e-8)
        self.assertLess(plane[1], 0)

    def test_reject_sparse_or_collinear_points(self):
        self.assertIsNone(fit_road_plane(road_grid()[:5], np.eye(4)))
        self.assertIsNone(fit_road_plane([(x, 0, 0) for x in range(15)], np.eye(4)))

    def test_ray_grid_uses_current_lane_and_filters_non_road_hits(self):
        import carla

        ego_pose = carla.Transform(carla.Location(z=.5), carla.Rotation(yaw=90))
        lane = SimpleNamespace(transform=carla.Transform())
        calls = []

        def cast_ray(start, end):
            calls.append((start, end))
            road_location = carla.Location(x=start.x, y=start.y, z=0)
            return [SimpleNamespace(label=object(), location=start),
                    SimpleNamespace(label=carla.CityObjectLabel.Roads, location=road_location)]

        world = SimpleNamespace(get_map=lambda: SimpleNamespace(get_waypoint=lambda _: lane), cast_ray=cast_ray)
        snapshot = SimpleNamespace(find=lambda _: SimpleNamespace(get_transform=lambda: ego_pose))
        points = RoadPlaneSource(world, 1).collect(snapshot)
        self.assertEqual(len(calls), 15)
        np.testing.assert_allclose(points[0], (2, 2, 0), atol=1e-6)
        self.assertTrue(all(start.z == 1 and end.z == -1 for start, end in calls))
