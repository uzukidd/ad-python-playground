import logging
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from time import monotonic, sleep
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from kitti_capture import CaptureConfig, KittiRecorder
from kitti_capture.geometry import ActorBox, actor_boxes, camera_matrix, intrinsics, labels
from sensor_std.camera_std import CameraFrame


class KittiCaptureTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def recorder(self, **kwargs):
        config = CaptureConfig(self.root, (("Car", ("vehicle.*",)),), **kwargs)
        recorder = KittiRecorder(config, 90.0, logging.getLogger(__name__))
        self.addCleanup(recorder.close)
        return recorder

    def wait_state(self, recorder, state):
        deadline = monotonic() + 3
        while monotonic() < deadline:
            status = recorder.status()
            if status["state"] == state:
                return status
            sleep(0.01)
        self.fail(recorder.status())

    @staticmethod
    def sample_camera(recorder, frame_id, timestamp=1.0):
        recorder.add_camera(CameraFrame(frame_id, timestamp, 100, 60, bytes((10, 20, 30, 255)) * 6000, np.eye(4)))

    @staticmethod
    def sample_world(recorder, frame_id):
        snapshot = SimpleNamespace(frame=frame_id, find=lambda _: None)
        world = SimpleNamespace(get_snapshot=lambda: snapshot, get_actors=lambda: [])
        pose = np.eye(4)
        pose[:3, 3] = (10, 1, 0)
        with patch("kitti_capture.recorder.actor_boxes", return_value=[ActorBox("Cyclist", pose, np.array([1, .5, .8]))]):
            recorder.add_world(world, 1, frame_id)

    def test_default_rules_match_blueprint_ids_in_order(self):
        config = CaptureConfig.load(Path(__file__).parents[1] / "configs/kitti_capture.yaml")
        self.assertEqual(config.label_for("vehicle.bh.crossbike"), "Cyclist")
        self.assertEqual(config.label_for("vehicle.tesla.model3"), "Car")
        self.assertEqual(config.label_for("walker.pedestrian.0001"), "Pedestrian")
        self.assertIsNone(config.label_for("controller.ai.walker"))

    def test_box_uses_actor_snapshot_and_excludes_ego(self):
        import carla

        box = carla.BoundingBox(carla.Location(x=1, z=.7), carla.Vector3D(x=2, y=.6, z=.8))
        box.rotation = carla.Rotation(yaw=90)
        actors = [SimpleNamespace(id=i, type_id=type_id, bounding_box=box) for i, type_id in (
            (1, "vehicle.bh.crossbike"), (2, "vehicle.bh.crossbike"), (3, "sensor.camera.rgb"),
        )]
        snapshot = SimpleNamespace(find=lambda _: SimpleNamespace(
            get_transform=lambda: carla.Transform(carla.Location(x=10)),
        ))
        config = CaptureConfig(self.root, (("Cyclist", ("vehicle.*.crossbike",)),))
        boxes = actor_boxes(SimpleNamespace(get_actors=lambda: actors), snapshot, 1, config)
        self.assertEqual([b.label for b in boxes], ["Cyclist"])
        np.testing.assert_allclose(boxes[0].pose[:3, 3], [11, 0, .7], atol=1e-6)
        np.testing.assert_allclose(boxes[0].pose[:3, 0], [0, 1, 0], atol=1e-6)

    def test_writes_standard_kitti_layout_for_matching_frame_only(self):
        recorder = self.recorder(max_frames=1)
        started = recorder.start()
        output = Path(started["output"])
        points = np.array([[1, -2, 3, .5]], dtype=np.float32)
        self.sample_camera(recorder, 11)
        recorder.add_lidar((points * 2, 1.0, np.eye(4), 10))
        self.sample_world(recorder, 11)
        self.assertEqual(recorder.status()["saved"], 0)
        recorder.add_lidar((points, 1.0, np.eye(4), 11))
        self.assertEqual(self.wait_state(recorder, "completed")["saved"], 1)
        training = output / "training"
        with Image.open(training / "image_2/000000.png") as image:
            self.assertEqual(image.getpixel((0, 0)), (30, 20, 10))
        np.testing.assert_equal(np.fromfile(training / "velodyne/000000.bin", dtype="<f4"), points.ravel())
        self.assertEqual((output / "ImageSets/train.txt").read_text(), "000000\n")
        row = (training / "label_2/000000.txt").read_text().split()
        self.assertEqual((len(row), row[0], row[2]), (15, "Cyclist", "3"))
        np.testing.assert_allclose(list(map(float, row[8:])), [1.6, 1, 2, 1, .8, 10, -np.pi / 2], atol=1e-6)
        calib = dict(line.split(": ") for line in (training / "calib/000000.txt").read_text().splitlines())
        velo_to_cam = np.fromstring(calib["Tr_velo_to_cam"], sep=" ").reshape(3, 4)
        np.testing.assert_allclose(velo_to_cam @ [10, -1, 0, 1], [1, 0, 10])

    def test_sampling_uses_simulation_seconds_not_frame_id_gaps(self):
        recorder = self.recorder(sample_interval_seconds=0.2, max_frames=3)
        output = Path(recorder.start()["output"])
        for frame_id, timestamp in ((10, 1.0), (19, 1.1), (20, 1.2), (21, 1.25), (22, 1.4)):
            self.sample_camera(recorder, frame_id, timestamp)
            self.sample_world(recorder, frame_id)
            recorder.add_lidar((np.array([[frame_id, 0, 0, 0]]), timestamp, np.eye(4), frame_id))
        self.assertEqual(self.wait_state(recorder, "completed")["saved"], 3)
        saved_ids = [np.fromfile(output / f"training/velodyne/{i:06d}.bin", dtype="<f4")[0]
                     for i in range(3)]
        self.assertEqual(saved_ids, [10, 20, 22])

    def test_config_validates_interval_and_supports_legacy_stride(self):
        path = self.root / "capture.yaml"
        base = "output_dir: out\nclasses: {Car: ['vehicle.*']}\n"
        path.write_text(base, encoding="utf-8")
        self.assertEqual(CaptureConfig.load(path).sample_interval_seconds, 0.10)
        path.write_text(base + "frame_stride: 3\n", encoding="utf-8")
        self.assertEqual(CaptureConfig.load(path).frame_stride, 3)
        for invalid in ("0", "-1", ".inf", "true", "null", "0.10\nframe_stride: 2"):
            with self.subTest(invalid=invalid):
                path.write_text(base + f"sample_interval_seconds: {invalid}\n", encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "sample_interval_seconds"):
                    CaptureConfig.load(path)

    def test_stop_flushes_accepted_frame_and_restart_has_separate_output(self):
        recorder = self.recorder()
        started = recorder.start()
        entered, release = Event(), Event()
        self.addCleanup(release.set)
        write = recorder._write_sample

        def delayed(*args):
            entered.set()
            if not release.wait(2):
                raise TimeoutError("test writer not released")
            return write(*args)

        with patch.object(recorder, "_write_sample", side_effect=delayed):
            self.sample_camera(recorder, 30)
            self.sample_world(recorder, 30)
            recorder.add_lidar((np.zeros((1, 4)), 1.0, np.eye(4), 30))
            self.assertTrue(entered.wait(1))
            self.assertEqual(recorder.stop()["state"], "stopping")
            with self.assertRaises(ValueError):
                recorder.start()
            release.set()
            self.assertEqual(self.wait_state(recorder, "stopped")["saved"], 1)
        restarted = recorder.start()
        self.assertNotEqual(started["output"], restarted["output"])
        self.assertEqual(recorder.stop()["saved"], 0)

    def test_projection_drops_out_of_view_boxes_and_clips_truncation(self):
        half = np.array([1, 1, 1])
        boxes = []
        for xyz in ((10, 9, 0), (10, 100, 0), (-10, 0, 0)):
            pose = np.eye(4)
            pose[:3, 3] = xyz
            boxes.append(ActorBox("Car", pose, half))
        rows = labels(boxes, intrinsics(100, 60, 90), camera_matrix(np.eye(4)), 100, 60, 200, 0)
        self.assertEqual(len(rows), 1)
        row = rows[0].split()
        self.assertGreater(float(row[1]), 0)
        self.assertEqual(float(row[6]), 99)
