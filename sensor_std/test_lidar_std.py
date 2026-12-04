import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from sensor_std import LidarConfig, lidar_std


class CarlaLidarConfigTests(unittest.TestCase):
    def test_default_yaml_preserves_lidar_settings(self):
        config = LidarConfig.load(Path(__file__).resolve().parents[1] / "configs" / "lidar_default.yaml")
        self.assertEqual(config, LidarConfig(rotation={"pitch": 0.0, "yaw": 0.0, "roll": 0.0}))
        self.assertEqual(config.attributes(0.05)["rotation_frequency"], "20.0")
        self.assertEqual(config.attributes(0.10)["rotation_frequency"], "10.0")
        self.assertNotIn("dropoff_general_rate", config.attributes(0.05))

    def test_invalid_yaml_settings(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "lidar.yaml"
            for text, field in (("channels: 1.5", "channels"), ("upper_fov: -30", "FOV"),
                                ("rotation_frequency: 0", "rotation_frequency"),
                                ("location: {pitch: 2}", "location"), ("unknown: 1", "unknown")):
                with self.subTest(text=text):
                    path.write_text(text, encoding="utf-8")
                    with self.assertRaisesRegex(ValueError, field):
                        LidarConfig.load(path)

    @unittest.skipUnless(hasattr(lidar_std, "carla"), "CARLA Python package is required")
    def test_lidar_uses_yaml_mount_and_blueprint_attributes(self):
        carla = lidar_std.carla
        world, vehicle = Mock(), Mock()
        world.get_settings.return_value.fixed_delta_seconds = 0.05
        with TemporaryDirectory() as directory:
            path = Path(directory) / "lidar.yaml"
            path.write_text(
                "channels: 32\nrotation_frequency: 12.5\nsensor_tick: 0.1\n"
                "location: {x: 1.0, z: 2.1}\nrotation: {yaw: 90.0}\n"
                "noise_stddev: 0.0\ndropoff_general_rate: 0.0\natmosphere_attenuation_rate: 0.005\n",
                encoding="utf-8",
            )
            sensor = lidar_std.lidar_carla(world, vehicle, config=LidarConfig.load(path))
        sensor.init_lidar()
        find = world.get_blueprint_library.return_value.find
        find.assert_called_once_with("sensor.lidar.ray_cast")
        attributes = dict(call.args for call in find.return_value.set_attribute.call_args_list)
        self.assertEqual(attributes["channels"], "32")
        self.assertEqual(attributes["rotation_frequency"], "12.5")
        self.assertEqual(attributes["sensor_tick"], "0.1")
        self.assertEqual(attributes["noise_stddev"], "0.0")
        self.assertEqual(attributes["dropoff_general_rate"], "0.0")
        self.assertEqual(attributes["atmosphere_attenuation_rate"], "0.005")
        mount = world.spawn_actor.call_args.args[1]
        self.assertEqual(mount.location.x, 1.0)
        self.assertAlmostEqual(mount.location.z, 2.1, places=5)
        self.assertAlmostEqual(mount.rotation.yaw, 90.0, places=5)
        self.assertEqual(world.spawn_actor.call_args.kwargs, {
            "attach_to": vehicle, "attachment_type": carla.AttachmentType.Rigid,
        })
        world.spawn_actor.return_value.listen.assert_called_once_with(sensor._pcs_callback)


@unittest.skipUnless(hasattr(lidar_std, "carla"), "CARLA Python package is required")
class CarlaStaticGroundTruthTests(unittest.TestCase):
    def setUp(self):
        self.carla = lidar_std.carla
        self.world = Mock()
        self.ego = SimpleNamespace(id=1)
        self.world.get_actors.return_value.filter.return_value = [self.ego]
        self.sensor = lidar_std.lidar_carla(
            self.world, self.ego, lidar_para={"range": "20.0"}, need_gt=True,
        )
        self.sensor.lidar = Mock()
        self.sensor.lidar.get_transform.return_value = self.carla.Transform()
        patcher = patch.object(
            lidar_std, "carla", SimpleNamespace(CityObjectLabel=SimpleNamespace(Car=1, Bicycle=2)),
        )
        patcher.start()
        self.addCleanup(patcher.stop)

    def make_box(self, center, yaw=0):
        box = self.carla.BoundingBox(self.carla.Location(*center), self.carla.Vector3D(2, 1, 0.5))
        box.rotation = self.carla.Rotation(yaw=yaw)
        return box

    def test_scan_pose_stays_bound_to_the_points_returned_to_the_dataset(self):
        self.sensor.need_gt = False

        def scan(x, timestamp):
            return SimpleNamespace(
                raw_data=np.array([[x, 2, 3, 0.5]], dtype=np.float32).tobytes(),
                timestamp=timestamp,
                transform=self.carla.Transform(self.carla.Location(x=x)),
            )

        self.sensor._pcs_callback(scan(4, 0.05))
        points, _ = self.sensor.get_single_frame()
        self.sensor._pcs_callback(scan(8, 0.10))
        np.testing.assert_array_equal(points, [[4, -2, 3, 0.5]])
        self.assertEqual(self.sensor.last_scan_pose[0], 0.05)
        self.assertEqual(self.sensor.last_scan_pose[1][0][3], 4)
        points, _ = self.sensor.get_single_frame()
        np.testing.assert_array_equal(points, [[8, -2, 3, 0.5]])
        self.assertEqual(self.sensor.last_scan_pose[0], 0.10)
        self.assertEqual(self.sensor.last_scan_pose[1][0][3], 8)

    def test_ego_box_uses_rigid_lidar_mount_and_flips_y(self):
        self.ego.bounding_box = self.make_box((1, 2, 0.8), yaw=30)
        self.sensor._lidar_mount = self.carla.Transform(
            self.carla.Location(-0.5, 0, 1.8), self.carla.Rotation(yaw=90),
        )
        np.testing.assert_allclose(
            self.sensor.ego_box_in_lidar(), [2, 1.5, -1, 4, 2, 1, np.pi / 3], atol=1e-5,
        )
        self.sensor.lidar.get_transform.assert_not_called()

    def test_merges_actors_and_map_objects_and_reuses_map_geometry(self):
        parked = SimpleNamespace(bounding_box=self.make_box((10, 7, 4), yaw=120))
        far = SimpleNamespace(bounding_box=self.make_box((80, 7, 4)))
        bicycle = SimpleNamespace(bounding_box=self.make_box((11, 12, 3), yaw=90))
        self.world.get_environment_objects.side_effect = {1: [parked, far], 2: [bicycle]}.__getitem__
        npc = SimpleNamespace(
            id=2, bounding_box=self.make_box((0, 0, 0)), attributes={"number_of_wheels": "4"},
            get_transform=Mock(return_value=self.carla.Transform(self.carla.Location(10, 10, 3))),
        )
        self.world.get_actors.return_value.filter.return_value = [self.ego, npc]
        self.sensor.lidar.get_transform.return_value = self.carla.Transform(
            self.carla.Location(10, 5, 3), self.carla.Rotation(yaw=90),
        )

        _, gt = self.sensor.get_single_frame()
        np.testing.assert_allclose(gt, [
            [5, 0, 0, 4, 2, 1, np.pi / 2, 1],
            [2, 0, 1, 4, 2, 1, -np.pi / 6, 1],
            [7, 1, 0, 4, 2, 1, 0, 3],
        ], atol=1e-5)
        self.assertEqual(self.world.get_environment_objects.call_count, 2)

        self.sensor.lidar.get_transform.return_value = self.carla.Transform(self.carla.Location(80, 5, 3))
        _, gt = self.sensor.get_single_frame()
        self.assertEqual(self.world.get_environment_objects.call_count, 2)
        np.testing.assert_allclose(gt[-1], [0, -2, 1, 4, 2, 1, 0, 1], atol=1e-5)

    def test_legacy_vehicle_tag(self):
        lidar_std.carla.CityObjectLabel = SimpleNamespace(Vehicles=99)
        self.world.get_environment_objects.return_value = [
            SimpleNamespace(bounding_box=self.make_box((3, 4, 1), yaw=45)),
        ]
        _, gt = self.sensor.get_single_frame()
        self.world.get_environment_objects.assert_called_once_with(99)
        np.testing.assert_allclose(gt, [[3, -4, 1, 4, 2, 1, -np.pi / 4, 1]], atol=1e-5)

    def test_no_environment_api_keeps_empty_ground_truth(self):
        del self.world.get_environment_objects
        _, gt = self.sensor.get_single_frame()
        self.assertIsNone(gt)
