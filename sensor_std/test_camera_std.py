import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock

from sensor_std import CameraConfig, camera_carla, load_camera_configs
from sensor_std import lidar_std


class CarlaCameraTests(unittest.TestCase):
    @unittest.skipUnless(hasattr(lidar_std, "carla"), "CARLA Python package is required")
    def test_front_config_mount_lifecycle_and_latest_frame(self):
        path = Path(__file__).resolve().parents[1] / "configs" / "camera_front.yaml"
        config = CameraConfig.load(path)
        world, vehicle, actor = Mock(), Mock(), Mock()
        world.spawn_actor.return_value = actor
        camera = camera_carla(world, vehicle, config)
        self.addCleanup(camera.close)
        self.assertIsNone(camera.get_single_frame())

        camera.init_camera()
        camera.init_camera()
        world.spawn_actor.assert_called_once()
        library = world.get_blueprint_library.return_value
        library.find.assert_called_once_with("sensor.camera.rgb")
        self.assertEqual(dict(call.args for call in library.find.return_value.set_attribute.call_args_list), {
            "image_size_x": "960", "image_size_y": "540", "fov": "90.0", "sensor_tick": "0.1",
        })
        mount = world.spawn_actor.call_args.args[1]
        self.assertGreater(mount.location.x, 0)
        self.assertEqual((mount.location.y, mount.rotation.yaw), (0, 0))
        self.assertEqual(world.spawn_actor.call_args.kwargs, {
            "attach_to": vehicle, "attachment_type": lidar_std.carla.AttachmentType.Rigid,
        })
        callback = actor.listen.call_args.args[0]
        for frame in (12, 13):
            callback(SimpleNamespace(frame=frame, timestamp=0.1, width=1, height=1,
                                     raw_data=b"\x00\x00\xff\xff"))
        self.assertEqual(camera.get_single_frame().frame_id, 13)
        self.assertEqual(camera.get_single_frame().bgra, b"\x00\x00\xff\xff")
        camera.close()
        actor.stop.assert_called_once()
        actor.destroy.assert_called_once()
        self.assertIsNone(camera.get_single_frame())

    @unittest.skipUnless(hasattr(lidar_std, "carla"), "CARLA Python package is required")
    def test_depth_camera_reuses_rgb_mount_and_preserves_raw_frame(self):
        config = CameraConfig(width=100, height=60, fov=70, sensor_tick=.15, location={"x": 2, "z": 1.5})
        world, vehicle, listener = Mock(), Mock(), Mock()
        camera = camera_carla(world, vehicle, config, on_frame=listener, blueprint_id="sensor.camera.depth")
        self.addCleanup(camera.close)
        camera.init_camera()
        world.get_blueprint_library.return_value.find.assert_called_once_with("sensor.camera.depth")
        blueprint, mount = world.spawn_actor.call_args.args
        self.assertEqual(dict(call.args for call in blueprint.set_attribute.call_args_list), {
            "image_size_x": "100", "image_size_y": "60", "fov": "70", "sensor_tick": "0.15",
        })
        self.assertEqual((mount.location.x, mount.location.z), (2, 1.5))
        callback = world.spawn_actor.return_value.listen.call_args.args[0]
        callback(SimpleNamespace(frame=23, timestamp=1.0, width=1, height=1,
                                 raw_data=b"\x12\x34\x56\xff", transform=mount))
        frame = listener.call_args.args[0]
        self.assertEqual((frame.frame_id, frame.bgra, frame.pose), (23, b"\x12\x34\x56\xff", mount.get_matrix()))

    def test_nuscenes_rig_channel_order_and_mounts(self):
        path = Path(__file__).resolve().parents[1] / "configs" / "camera_nuscenes.yaml"
        configs = load_camera_configs(path)
        self.assertEqual([config.name for config in configs], [
            "CAM_FRONT", "CAM_FRONT_LEFT", "CAM_FRONT_RIGHT",
            "CAM_BACK", "CAM_BACK_LEFT", "CAM_BACK_RIGHT",
        ])
        self.assertEqual([config.rotation["yaw"] for config in configs], [0, -55, 55, 180, -110, 110])
        self.assertTrue(all((cfg.width, cfg.height, cfg.sensor_tick) == (800, 450, 0.1) for cfg in configs))
        self.assertEqual(configs[3].fov, 110)

    def test_rig_requires_unique_names(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "rig.yaml"
            path.write_text("cameras: [{name: front}, {name: front}]", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "duplicate camera name"):
                load_camera_configs(path)

    def test_invalid_camera_geometry(self):
        for kwargs in ({"width": True}, {"height": 0}, {"fov": 180}, {"sensor_tick": -1},
                       {"location": {"yaw": 1}}, {"rotation": {"yaw": float("nan")}}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                CameraConfig(**kwargs)
