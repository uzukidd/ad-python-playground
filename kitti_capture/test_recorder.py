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
from kitti_capture.geometry import camera_matrix, intrinsics, labels
from kitti_capture.occlusion import decode_depth
from kitti_capture.test_visibility import depth_frame, road_grid
from sensor_std.camera_std import CameraFrame
from sensor_std.ground_truth import GroundTruthBox, GroundTruthConfig, GroundTruthSource, actor_boxes, boxes_in_lidar


class KittiCaptureTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def recorder(self, **kwargs):
        config = CaptureConfig(self.root, **kwargs)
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
        pose = np.eye(4)
        pose[:3, 3] = (10, 1, 0)
        recorder.add_ground_truth(frame_id, (GroundTruthBox("Cyclist", pose, np.array([1, .5, .8])),))

    def test_default_rules_match_blueprint_ids_in_order(self):
        config = GroundTruthConfig.load(Path(__file__).parents[1] / "configs/carla_gt.yaml")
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
        config = GroundTruthConfig(classes=(("Cyclist", ("vehicle.*.crossbike",)),))
        boxes = list(actor_boxes(SimpleNamespace(get_actors=lambda: actors), snapshot, 1, config))
        self.assertEqual([b.label for b in boxes], ["Cyclist"])
        np.testing.assert_allclose(boxes[0].pose[:3, 3], [11, 0, .7], atol=1e-6)
        np.testing.assert_allclose(boxes[0].pose[:3, 0], [0, 1, 0], atol=1e-6)

    def test_shared_gt_uses_configured_labels_without_recording(self):
        import carla

        config = GroundTruthConfig(classes=(("Walker", ("walker.pedestrian.*",)),
                                            ("Crossbike", ("vehicle.*.crossbike",))), max_distance=20)
        bbox = carla.BoundingBox(carla.Location(z=0.8), carla.Vector3D(0.2, 0.3, 0.8))
        actors = [SimpleNamespace(id=i, type_id=name, bounding_box=bbox) for i, name in (
            (1, "vehicle.bh.crossbike"), (2, "walker.pedestrian.0001"),
            (3, "vehicle.bh.crossbike"), (4, "vehicle.tesla.model3"), (5, "walker.pedestrian.0002"),
        )]
        locations = {1: carla.Location(), 5: carla.Location(x=25)}
        snapshot = SimpleNamespace(frame=9, find=lambda identifier: SimpleNamespace(
            get_transform=lambda: carla.Transform(locations.get(identifier, carla.Location(x=10, y=3))),
        ))
        world = SimpleNamespace(get_snapshot=lambda: snapshot, get_actors=lambda: actors)
        source = GroundTruthSource(world, 1, config)
        self.assertIsNone(source.collect(8))
        world_boxes = source.collect(9)
        lidar_pose = carla.Transform(carla.Location(x=1, y=2)).get_matrix()
        boxes, names = boxes_in_lidar(world_boxes, lidar_pose)
        self.assertEqual(names, ["Walker", "Crossbike"])
        np.testing.assert_allclose(boxes, [[9, -1, .8, .4, .6, 1.6, 0]] * 2, atol=1e-6)
        rows = labels(world_boxes, intrinsics(100, 60, 90), camera_matrix(np.eye(4)), 100, 60, 0)
        self.assertEqual([row.split()[0] for row in rows], names)
        self.assertFalse((self.root / "training").exists())

    def test_merges_map_components_but_not_separate_parked_cars(self):
        import carla
        from sensor_std.ground_truth import environment_boxes

        tag_name = "Car" if hasattr(carla.CityObjectLabel, "Car") else "Vehicles"
        config = GroundTruthConfig(environment_classes=(("Car", (tag_name,)),))

        def component(identifier, name, x):
            box = carla.BoundingBox(carla.Location(x=x), carla.Vector3D(2, 1, .5))
            return SimpleNamespace(id=identifier, name=name, bounding_box=box)

        objects = [component(1, "Parked_A_SM_0", 10), component(2, "Parked_A_SM_1", 10.5),
                   component(3, "Parked_B_SM_0", 11)]
        world = SimpleNamespace(get_environment_objects=lambda _: objects)
        merged, neighbor = environment_boxes(world, config)
        np.testing.assert_allclose(merged.pose[:3, 3], [10.25, 0, 0])
        np.testing.assert_allclose(merged.half, [2.25, 1, .5])
        np.testing.assert_allclose(neighbor.pose[:3, 3], [11, 0, 0])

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

    def test_optional_depth_and_plane_keep_frame_alignment_and_filter_only_labels(self):
        recorder = self.recorder(max_frames=1, occlusion_from_depth=True, occlusion_filter=True, road_plane=True)
        self.assertFalse(recorder.wants_road_points(11, 1.0))
        recorder.start()
        self.assertTrue(recorder.wants_road_points(11, 1.0))
        self.sample_camera(recorder, 11)
        pose, hidden = np.eye(4), np.eye(4)
        pose[:3, 3] = 10, -3, 0
        hidden[:3, 3] = 10, 3, 0
        boxes = [GroundTruthBox(name, box_pose, np.array([1, 1, 1]))
                 for name, box_pose in (("Car", pose), ("Cyclist", hidden))]
        recorder.add_ground_truth(11, boxes, road_grid())
        recorder.add_lidar((np.array([[1, 2, 3, .5]]), 1.0, np.eye(4), 11))
        recorder.add_depth(depth_frame(10, 5))
        self.assertEqual(recorder.status()["saved"], 0)
        bgra = bytearray(depth_frame(11, 25).bgra)
        dark = depth_frame(11, 5).bgra[:4] * 50
        for y in range(60):
            bgra[(y * 100 + 50) * 4:(y + 1) * 400] = dark
        with patch("kitti_capture.recorder.decode_depth", wraps=decode_depth) as decode:
            recorder.add_depth(depth_frame(11, 25)._replace(bgra=bytes(bgra)))
            self.assertEqual(self.wait_state(recorder, "completed")["saved"], 1)
            decode.assert_called_once()
        training = self.root / "training"
        rows = (training / "label_2/000000.txt").read_text().splitlines()
        self.assertEqual([row.split()[0:3] for row in rows], [["Car", "0.000000", "0"]])
        plane = (training / "planes/000000.txt").read_text().splitlines()[3]
        np.testing.assert_allclose(np.fromstring(plane, sep=" "), [0, -1, 0, 0], atol=1e-8)
        np.testing.assert_equal(np.fromfile(training / "velodyne/000000.bin", dtype="<f4"), [1, 2, 3, .5])

    def test_unreliable_road_plane_skips_entire_sample_and_leaves_no_index_gap(self):
        recorder = self.recorder(max_frames=1, road_plane=True)
        recorder.start()
        self.sample_camera(recorder, 11, 1.0)
        self.sample_world(recorder, 11)
        recorder.add_lidar((np.zeros((1, 4)), 1.0, np.eye(4), 11))
        with recorder._lock:
            self.assertEqual(recorder._last, 11)
        self.assertFalse(recorder.wants_road_points(12, 1.05))
        recorder.stop()
        self.assertEqual(self.wait_state(recorder, "stopped")["skipped_no_plane"], 1)
        split = self.root / "ImageSets/train.txt"
        self.assertEqual(split.read_bytes(), b"")
        self.assertEqual(list((self.root / "training").glob("*/*")), [])
        self.assertEqual(recorder.start()["skipped_no_plane"], 0)
        recorder.add_ground_truth(12, (), road_grid())
        self.sample_camera(recorder, 12, 1.25)
        recorder.add_lidar((np.zeros((1, 4)), 1.25, np.eye(4), 12))
        self.assertEqual(self.wait_state(recorder, "completed")["saved"], 1)
        self.assertEqual(split.read_bytes(), b"000000\n")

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
        base = "output_dir: out\n"
        path.write_text(base, encoding="utf-8")
        self.assertEqual(CaptureConfig.load(path).sample_interval_seconds, 0.10)
        path.write_text(base + "frame_stride: 3\n", encoding="utf-8")
        self.assertEqual(CaptureConfig.load(path).frame_stride, 3)
        for invalid in ("0", "-1", ".inf", "true", "null", "0.10\nframe_stride: 2"):
            with self.subTest(invalid=invalid):
                path.write_text(base + f"sample_interval_seconds: {invalid}\n", encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "sample_interval_seconds"):
                    CaptureConfig.load(path)

    def test_stop_flushes_accepted_frame_and_restart_appends_to_same_output(self):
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
        self.assertEqual(started["output"], str(self.root))
        self.assertEqual(restarted["output"], started["output"])
        self.assertEqual(restarted["saved"], 0)
        self.sample_camera(recorder, 31)
        self.sample_world(recorder, 31)
        recorder.add_lidar((np.ones((1, 4)), 1.0, np.eye(4), 31))
        recorder.stop()
        self.assertEqual(self.wait_state(recorder, "stopped")["saved"], 1)
        self.assertEqual((self.root / "ImageSets/train.txt").read_text().splitlines(), ["000000", "000001"])
        for sample_id, expected in (("000000", 0), ("000001", 1)):
            np.testing.assert_equal(np.fromfile(self.root / f"training/velodyne/{sample_id}.bin", dtype="<f4"),
                                    np.full(4, expected))

    def test_existing_dataset_resumes_after_highest_id_without_rewriting_old_entries(self):
        first = self.recorder()
        first.start()
        first.stop()
        first.close()
        cloud = self.root / "training/velodyne/000012.bin"
        cloud.write_bytes(b"existing cloud")
        split = self.root / "ImageSets/train.txt"
        split.write_bytes(b"000004\r\n000009")

        recorder = self.recorder(max_frames=1)
        self.assertEqual(recorder.start()["saved"], 0)
        self.sample_camera(recorder, 40)
        self.sample_world(recorder, 40)
        recorder.add_lidar((np.zeros((1, 4)), 1.0, np.eye(4), 40))
        self.assertEqual(self.wait_state(recorder, "completed")["saved"], 1)
        self.assertEqual(cloud.read_bytes(), b"existing cloud")
        self.assertTrue((self.root / "training/image_2/000013.png").is_file())
        self.assertEqual(split.read_bytes(), b"000004\r\n000009\n000013\n")

    def test_write_collision_never_overwrites_or_removes_existing_file(self):
        recorder = self.recorder()
        recorder.start()
        cloud = self.root / "training/velodyne/000000.bin"
        cloud.write_bytes(b"existing cloud")
        frame = {"camera": CameraFrame(50, 1.0, 1, 1, b"\x00\x00\x00\xff", np.eye(4)),
                 "lidar": (np.zeros((1, 4)), np.eye(4)), "boxes": []}
        with self.assertRaises(FileExistsError):
            recorder._write_sample(self.root, 0, frame)
        self.assertEqual(cloud.read_bytes(), b"existing cloud")
        self.assertFalse((self.root / "training/image_2/000000.png").exists())
        self.assertEqual((self.root / "ImageSets/train.txt").read_bytes(), b"")

    def test_projection_drops_out_of_view_boxes_and_clips_truncation(self):
        half = np.array([1, 1, 1])
        boxes = []
        for xyz in ((10, 9, 0), (10, 100, 0), (-10, 0, 0)):
            pose = np.eye(4)
            pose[:3, 3] = xyz
            boxes.append(GroundTruthBox("Car", pose, half))
        rows = labels(boxes, intrinsics(100, 60, 90), camera_matrix(np.eye(4)), 100, 60, 0)
        self.assertEqual(len(rows), 1)
        row = rows[0].split()
        self.assertGreater(float(row[1]), 0)
        self.assertEqual(float(row[6]), 99)
