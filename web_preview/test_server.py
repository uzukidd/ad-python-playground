import json
import socket
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from time import monotonic, sleep
from unittest.mock import Mock, patch
from urllib.error import HTTPError
from urllib.request import Request, build_opener, ProxyHandler

import numpy as np

from web_preview import WebPointCloudPreview
from web_preview.reconstruction_config import ReconstructionConfig


class WebPointCloudPreviewTests(unittest.TestCase):
    def setUp(self):
        self.preview = WebPointCloudPreview(["detector", "second pass"], port=0, max_points=2)
        self.addCleanup(self.preview.close)
        self.url = self.preview.start().rstrip("/")
        self.opener = build_opener(ProxyHandler({}))

    def get(self, path, headers=None, data=None):
        request = Request(self.url + path, headers=headers or {}, data=data)
        try:
            response = self.opener.open(request, timeout=3)
        except HTTPError as error:
            response = error
        with response:
            return response.code, response.headers, response.read()

    def test_speed_updates_without_a_sensor_channel(self):
        preview = WebPointCloudPreview([], port=0)
        self.addCleanup(preview.close)
        self.url = preview.start().rstrip("/")
        self.assertEqual(self.get("/api/speed")[0], 204)
        for speed in (0.0, 10.4):
            preview.publish_speed(speed)
            code, _, body = self.get("/api/speed")
            self.assertEqual((code, json.loads(body)), (200, {"speed_kmh": speed}))
        preview.publish_speed(None)
        self.assertEqual(self.get("/api/speed")[0], 204)

    def test_lane_map_matches_published_cloud_without_altering_its_body(self):
        self.assertEqual(self.get("/api/map?channel=detector")[0], 404)
        preview = WebPointCloudPreview(["detector", "other"], port=0, lane_gt=True)
        self.addCleanup(preview.close)
        self.url = preview.start().rstrip("/")
        self.assertEqual(self.get("/api/channels")[1]["X-Lane-GT-Enabled"], "1")
        map_url = "/api/map?channel=detector"
        self.assertEqual(self.get(map_url)[0], 204)
        self.assertEqual(self.get(map_url + "&frame_id=bad")[0], 400)
        points = np.array([[7, 8, 9]], dtype="<f4")
        lanes = {"ego_lane": [12, 1, -2], "ground_z": -1.8,
                 "lanes": [{"key": [12, 1, -2], "vertices": [0, 1, 2] * 3}]}
        with patch("web_preview.server.monotonic_ns", side_effect=[1, 2, 1_000_000_001]):
            preview.publish("detector", 10, points, lane_map=lanes)
            preview.publish("detector", 11, points, lane_map={"ego_lane": None, "lanes": []})
            self.assertEqual(self.get(map_url + "&frame_id=11")[0], 204)
            preview.publish("detector", 12, points, lane_map={"ego_lane": None, "lanes": []})
        self.assertEqual(json.loads(self.get(map_url + "&frame_id=10")[2]), {**lanes, "frame_id": 10})
        self.assertEqual(json.loads(self.get(map_url)[2]), {"frame_id": 12, "ego_lane": None, "lanes": []})
        self.assertEqual(self.get("/api/map?channel=other&frame_id=10")[0], 204)
        code, headers, body = self.get("/api/frame?channel=detector")
        self.assertEqual((code, headers["X-Frame-Id"], body[:12]), (200, "12", points.tobytes()))
        self.assertEqual(json.loads(body[12:]), {"gt": [], "pred": []})

    def test_recording_start_and_stop_require_local_json(self):
        self.assertEqual(self.get("/api/recording")[0], 404)
        recorder = Mock()
        recorder.status.return_value = {"state": "idle", "saved": 0, "output": None, "error": None}
        recorder.start.return_value = {**recorder.status.return_value, "state": "recording"}
        recorder.stop.return_value = {**recorder.status.return_value, "state": "stopped"}
        preview = WebPointCloudPreview(["detector"], port=0, recorder=recorder)
        self.addCleanup(preview.close)
        self.url = preview.start().rstrip("/")
        self.assertEqual(self.get("/recording.js")[0], 200)
        self.assertEqual(json.loads(self.get("/api/recording")[2])["state"], "idle")
        headers = {"Content-Type": "application/json", "Origin": self.url}
        self.assertEqual(self.get("/api/recording/start", {**headers, "Origin": "https://other.test"}, b"{}")[0], 403)
        self.assertEqual(self.get("/api/recording/start", headers, b'{"output":"other"}')[0], 400)
        recorder.start.assert_not_called()
        self.assertEqual(json.loads(self.get("/api/recording/start", headers, b"{}")[2])["state"], "recording")
        self.assertEqual(json.loads(self.get("/api/recording/stop", headers, b"{}")[2])["state"], "stopped")

    def test_camera_stream_is_optional_and_independent_of_lidar(self):
        from io import BytesIO
        from types import SimpleNamespace

        from PIL import Image
        from sensor_std.camera_std import CameraFrame
        from web_preview.camera import CameraPreview

        self.assertIsNone(json.loads(self.get("/api/camera")[2]))
        self.assertEqual(self.get("/api/camera/frame")[0], 404)
        sensor = Mock(config=SimpleNamespace(name="Front RGB"))
        sensor.get_single_frame.return_value = None
        preview = WebPointCloudPreview(["detector"], port=0, camera=CameraPreview(sensor))
        self.addCleanup(preview.close)
        self.url = preview.start().rstrip("/")
        self.assertEqual(json.loads(self.get("/api/camera")[2]), "Front RGB")
        self.assertEqual(self.get("/api/camera/frame")[0], 204)
        sensor.get_single_frame.return_value = CameraFrame(41, 2.0, 8, 8, b"\x00\x00\xff\xff" * 64)
        code, headers, body = self.get("/api/camera/frame")
        self.assertEqual((code, headers["Content-Type"], headers["X-Frame-Id"]), (200, "image/jpeg", "41"))
        with Image.open(BytesIO(body)) as image:
            self.assertEqual(image.size, (8, 8))
            red, green, blue = image.getpixel((0, 0))
            self.assertGreater(red, 250)
            self.assertLess(max(green, blue), 5)
        cached = {"If-None-Match": headers["ETag"]}
        self.assertEqual(self.get("/api/camera/frame", cached)[0], 304)
        self.assertEqual(self.get("/api/frame?channel=detector")[0], 204)
        sensor.get_single_frame.return_value = sensor.get_single_frame.return_value._replace(frame_id=42)
        code, headers, _ = self.get("/api/camera/frame", cached)
        self.assertEqual((code, headers["X-Frame-Id"]), (200, "42"))

    def test_select_camera_by_name_with_independent_frame_cache(self):
        from types import SimpleNamespace

        from sensor_std.camera_std import CameraFrame
        from web_preview.camera import CameraPreview

        def camera(name, pixel):
            sensor = Mock(config=SimpleNamespace(name=name))
            sensor.get_single_frame.return_value = CameraFrame(42, 2.1, 8, 8, pixel * 64)
            return CameraPreview(sensor)

        front = camera("CAM_FRONT", b"\x00\x00\xff\xff")
        back = camera("CAM_BACK", b"\xff\x00\x00\xff")
        preview = WebPointCloudPreview(["detector"], port=0, cameras=[front, back])
        self.addCleanup(preview.close)
        self.url = preview.start().rstrip("/")
        self.assertEqual(json.loads(self.get("/api/cameras")[2]), ["CAM_FRONT", "CAM_BACK"])
        _, front_headers, front_jpeg = self.get("/api/camera/frame")
        cached_front = {"If-None-Match": front_headers["ETag"]}
        code, back_headers, back_jpeg = self.get("/api/camera/frame?name=CAM_BACK", cached_front)
        self.assertEqual(code, 200)
        self.assertEqual(back_headers["X-Frame-Id"], "42")
        self.assertNotEqual(front_headers["ETag"], back_headers["ETag"])
        self.assertNotEqual(front_jpeg, back_jpeg)
        self.assertEqual(self.get("/api/camera/frame?name=CAM_UNKNOWN")[0], 404)

    def test_road_plane_overlay_requires_opt_in_and_matching_camera_frame(self):
        from io import BytesIO
        from types import SimpleNamespace

        from PIL import Image
        from sensor_std.camera_std import CameraFrame
        from web_preview.camera import CameraPreview

        sensor = Mock(config=SimpleNamespace(name="Front RGB", fov=90))
        pose = np.eye(4)
        pose[2, 3] = 1.5
        sensor.get_single_frame.return_value = CameraFrame(41, 2.0, 160, 90, b"\x20\x20\x20\xff" * 14400, pose)
        camera = CameraPreview(sensor, road_plane_tolerance=.12)
        preview = WebPointCloudPreview([], port=0, camera=camera)
        self.addCleanup(preview.close)
        self.url = preview.start().rstrip("/")
        _, headers, cameras = self.get("/api/cameras")
        self.assertEqual((headers["X-Road-Plane-Camera"], json.loads(cameras)), ("0", ["Front RGB"]))
        plain_path = "/api/camera/frame"
        road_path = plain_path + "?road_plane=1"
        _, plain_headers, plain = self.get(plain_path)
        self.assertFalse(camera.wants_road_points())
        points = [(x, y, 0) for x in (4, 6, 9) for y in (-1.7, 0, 1.7)]
        camera.add_road_points(40, points)
        code, missing_headers, missing = self.get(road_path)
        self.assertEqual((code, missing_headers["X-Road-Plane"], missing), (200, "0", plain))
        self.assertTrue(camera.wants_road_points())
        camera.add_road_points(41, points)
        code, drawn_headers, drawn = self.get(road_path, {"If-None-Match": missing_headers["ETag"]})
        self.assertEqual((code, drawn_headers["X-Frame-Id"], drawn_headers["X-Road-Plane"]), (200, "41", "1"))
        with Image.open(BytesIO(drawn)) as image:
            red, green, blue = image.getpixel((80, 65))
            self.assertGreater(green, red + 30)
            self.assertGreater(blue, red + 15)
            self.assertEqual(image.getpixel((80, 25)), (32, 32, 32))
        self.assertEqual(self.get(road_path, {"If-None-Match": drawn_headers["ETag"]})[0], 304)
        self.assertEqual(self.get(plain_path, {"If-None-Match": plain_headers["ETag"]})[0], 304)
        sensor.get_single_frame.return_value = sensor.get_single_frame.return_value._replace(frame_id=42)
        self.assertEqual(self.get(road_path)[1]["X-Road-Plane"], "0")

    def test_default_port_falls_back_but_explicit_port_does_not(self):
        with socket.socket() as listener:
            if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
                listener.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
            listener.bind(("127.0.0.1", 0))
            listener.listen()
            occupied_port = listener.getsockname()[1]
            with patch("web_preview.server._DEFAULT_PORT", occupied_port):
                preview = WebPointCloudPreview(["detector"])
                self.addCleanup(preview.close)
                url = preview.start()
                self.assertNotEqual(url, f"http://127.0.0.1:{occupied_port}/")
                with self.opener.open(url, timeout=3) as response:
                    self.assertEqual(response.status, 200)

                explicit = WebPointCloudPreview(["detector"], port=occupied_port)
                self.addCleanup(explicit.close)
                with self.assertRaises(OSError):
                    explicit.start()

    def test_routes_and_initial_state(self):
        self.assertIn(b"CARLA Point Cloud", self.get("/")[2])
        self.assertEqual(self.get("/viewer.js")[0], 200)
        self.assertEqual(json.loads(self.get("/api/channels")[2]), ["detector", "second pass"])
        self.assertEqual(self.get("/api/points?channel=detector")[0], 204)
        self.assertEqual(self.get("/api/frame?channel=detector")[0], 204)
        self.assertEqual(self.get("/api/frame?channel=unknown")[0], 404)
        self.assertEqual(self.get("/server.py")[0], 404)
        self.assertEqual(self.get("/api/channels", {"Host": "other.example"})[0], 403)

    def test_tracking_annotations_preserve_binary_geometry(self):
        preview = WebPointCloudPreview(["detector"], port=0, tracking=True)
        self.addCleanup(preview.close)
        self.url = preview.start().rstrip("/")
        self.assertEqual(self.get("/api/channels")[1]["X-Tracking-Enabled"], "1")
        points = np.array([[7, 8, 9]], dtype=np.float32)
        preview.publish("detector", 42, points, tracks=[
            (3, np.array([[1., 2., 3.], [4., 5., 6.]])),
            (4, np.array([[0., 0., 0.], [0., np.nan, 0.]])),
        ])
        code, headers, body = self.get("/api/frame?channel=detector")
        self.assertEqual((code, headers["X-Frame-Id"]), (200, "42"))
        self.assertEqual(body[:12], self.get("/api/points?channel=detector")[2])
        self.assertEqual(json.loads(body[12:]), {
            "gt": [], "pred": [], "tracks": [[3, [1., 2., 3., 4., 5., 6.]]],
        })

    def test_confidence_updates_and_rejects_stale_snapshots(self):
        fit_started, release_fit = Event(), Event()
        triangle = np.eye(3, dtype=np.float32)

        def fit(points, boxes, labels, scores):
            if scores[0] < 0.8:
                fit_started.set()
                if not release_fit.wait(3):
                    raise TimeoutError("test did not release the old fit")
            return (triangle,)

        preview = WebPointCloudPreview(["detector"], port=0, reconstruct=fit, confidence=0.4)
        self.addCleanup(preview.close)
        self.addCleanup(release_fit.set)
        self.url = preview.start().rstrip("/")
        path = "/api/frame?channel=detector&reconstruction=1"
        headers = {"Content-Type": "application/json", "Origin": self.url}
        points = np.zeros((1, 3), dtype=np.float32)
        boxes = [[0, 0, 0, 4, 2, 1, 0]]
        self.assertEqual(self.get("/api/channels")[1]["X-Min-Confidence"], "0.4")
        self.assertEqual(self.get(path)[0], 204)
        with patch("web_preview.reconstruction.monotonic", return_value=1):
            preview.publish("detector", 1, points, pred_boxes=boxes, pred_scores=[0.6], confidence_revision=0)
        self.assertTrue(fit_started.wait(2))
        stale_tag = self.get(path)[1]["ETag"]
        for raw in (b'{"threshold":1.1}', b'{"threshold":NaN}', b'{"threshold":true}', b'[]'):
            self.assertEqual(self.get("/api/confidence", headers, raw)[0], 400)
        self.assertEqual(self.get("/api/confidence", {**headers, "Origin": "http://example.com"},
                                  b'{"threshold":0.8}')[0], 403)
        self.assertEqual(self.get("/api/confidence", headers, b'{"threshold":0.8}')[0], 204)
        self.assertEqual(preview.confidence_settings(), (0.8, 1))
        self.assertEqual(self.get("/api/confidence", headers, b'{"threshold":0.8}')[0], 204)
        self.assertEqual(preview.confidence_settings(), (0.8, 1))
        preview.publish("detector", 2, points, confidence_revision=0)
        code, response_headers, _ = self.get(path, {"If-None-Match": stale_tag})
        self.assertEqual((code, response_headers["X-Min-Confidence"]), (204, "0.8"))
        with patch("web_preview.reconstruction.monotonic", return_value=2):
            preview.publish("detector", 3, points, pred_boxes=boxes, pred_scores=[0.9], confidence_revision=1)
        self.assertEqual(self.get(path)[1]["X-Frame-Id"], "3")
        release_fit.set()
        deadline = monotonic() + 2
        while True:
            _, current, _ = self.get(path)
            self.assertEqual(current["X-Frame-Id"], "3")
            if current["X-Recon-Snapshot"] == "1" or monotonic() >= deadline:
                break
            sleep(0.01)
        self.assertEqual(current["X-Recon-Snapshot"], "1")

    def test_tracked_shape_refits_from_current_scan_and_keeps_last_success(self):
        mesh = np.array([[0., 0., 0.], [1., 0., 0.], [0., 2., 0.]])
        fitter = Mock()

        def fit(points, boxes, labels, scores):
            scale = points[0, 0]
            return [(0, mesh * scale + boxes[0, :3])] if scale > 0 else ()

        fitter.fit_indexed.side_effect = fit
        logger = Mock()
        with TemporaryDirectory() as directory:
            config_path = Path(directory) / "reconstruction.yaml"
            config_path.write_text("refit_interval_frames: 6\n", encoding="utf-8")
            config = ReconstructionConfig.load(config_path)
        preview = WebPointCloudPreview(["detector"], port=0, reconstruct=fitter, max_fps=1e9, logger=logger,
                                       reconstruction_config=config)
        self.addCleanup(preview.close)
        self.url = preview.start().rstrip("/")
        path = "/api/frame?channel=detector&reconstruction=1"
        self.assertEqual(self.get(path)[0], 204)

        def publish_and_wait(frame_id, hits, x=10., yaw=0., visible=True, active=True, scale=1., scan=None):
            boxes = [[x, 0., 0., 4., 2., 1., yaw]] if visible else None
            with patch("web_preview.server.monotonic_ns", return_value=frame_id):
                preview.publish(
                    "detector", frame_id, np.array([[scale, 0., 0.]]), pred_boxes=boxes,
                    pred_labels=["Car"], pred_scores=[.9],
                    reconstruction_tracking=(frame_id if scan is None else scan,
                                             ((0, 1, hits),) if visible else (),
                                             frozenset({1} if active else ())),
                )
            deadline = monotonic() + 2
            while monotonic() < deadline:
                _, headers, body = self.get(path)
                if headers["X-Recon-Snapshot"] == "1" and headers["X-Frame-Id"] == str(frame_id):
                    return int(headers["X-Recon-Count"]), body
                sleep(.01)
            self.fail(f"No reconstruction snapshot for frame {frame_id}")

        self.assertEqual(publish_and_wait(1, 1)[0], 0)
        self.assertEqual(publish_and_wait(2, 2)[0], 0)
        fitter.fit_indexed.assert_not_called()
        self.assertEqual(publish_and_wait(3, 3)[0], 1)
        self.assertEqual(publish_and_wait(4, 0, visible=False)[0], 0)
        count, body = publish_and_wait(5, 1, x=12., yaw=np.pi / 2)
        self.assertEqual(count, 1)
        np.testing.assert_allclose(np.frombuffer(body[40:76], dtype="<f4").reshape(3, 3),
                                   [[12., 0., 0.], [12., 1., 0.], [10., 0., 0.]], atol=1e-6)
        self.assertEqual(preview.latest_reconstruction_timing("detector")[2], 0.)
        fitter.fit_indexed.assert_called_once()
        self.assertEqual(publish_and_wait(8, 8, scale=2)[0], 1)
        fitter.fit_indexed.assert_called_once()
        count, body = publish_and_wait(9, 9, scale=2)
        self.assertEqual(count, 1)
        expected = [[10., 0., 0.], [12., 0., 0.], [10., 4., 0.]]
        np.testing.assert_allclose(np.frombuffer(body[40:76], dtype="<f4").reshape(3, 3), expected)
        self.assertEqual(publish_and_wait(23, 9, scale=3, scan=9)[0], 1)
        self.assertEqual(fitter.fit_indexed.call_count, 2)
        count, body = publish_and_wait(24, 19, scale=0, scan=15)
        self.assertEqual(count, 1)
        np.testing.assert_allclose(np.frombuffer(body[40:76], dtype="<f4").reshape(3, 3), expected)
        fitter.fit_indexed.side_effect = RuntimeError("solver failed")
        self.assertEqual(publish_and_wait(33, 29)[0], 1)
        logger.exception.assert_called_once()
        self.assertEqual(fitter.fit_indexed.call_count, 4)
        self.assertEqual(publish_and_wait(34, 0, visible=False, active=False)[0], 0)
        self.assertEqual(publish_and_wait(35, 1)[0], 0)
        fitter.assert_not_called()

    def test_reconstruction_snapshot_stays_aligned_and_live_view_continues(self):
        started, finish = Event(), Event()
        mesh = np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9]])

        def fit(points, boxes, labels, scores):
            started.set()
            if not finish.wait(3):
                raise TimeoutError("test did not release reconstruction")
            return (mesh,)

        logger = Mock()
        preview = WebPointCloudPreview(["detector"], port=0, max_fps=1e9, reconstruct=fit, logger=logger)
        self.addCleanup(preview.close)
        self.addCleanup(finish.set)
        self.url = preview.start().rstrip("/")
        live = "/api/frame?channel=detector"
        reconstruct = live + "&reconstruction=1"
        self.assertEqual(self.get("/api/channels")[1]["X-Recon-Enabled"], "1")
        self.assertEqual(self.get(reconstruct)[0], 204)
        with patch("web_preview.server.monotonic_ns", return_value=1), \
             patch("web_preview.reconstruction.monotonic", return_value=1):
            preview.publish("detector", 40, np.array([[9, 8, 7]]),
                            pred_boxes=[[1, 2, 3, 4, 5, 6, 0]], pred_labels=["Car"], pred_scores=[0.9],
                            compute_seconds=0.25)
        self.assertTrue(started.wait(2))
        _, pending, _ = self.get(reconstruct)
        self.assertEqual(pending["X-Recon-Snapshot"], "0")
        with patch("web_preview.server.monotonic_ns", return_value=2), \
             patch("web_preview.reconstruction.monotonic", return_value=1):
            preview.publish("detector", 41, np.array([[6, 5, 4]]))
        self.assertEqual(self.get(live)[1]["X-Frame-Id"], "41")
        finish.set()
        deadline = monotonic() + 2
        while True:
            _, headers, body = self.get(reconstruct)
            if headers["X-Recon-Snapshot"] == "1" or monotonic() >= deadline:
                break
            sleep(0.01)
        self.assertEqual(headers["X-Frame-Id"], "40")
        self.assertEqual(headers["X-Recon-Snapshot"], "1")
        self.assertEqual(headers["X-Recon-Count"], "1")
        self.assertEqual(headers["X-Recon-Vertices"], "3")
        np.testing.assert_array_equal(np.frombuffer(body[:76], dtype="<f4"),
                                      np.r_[[9, 8, 7, 1, 2, 3, 4, 5, 6, 0], mesh.ravel()])
        self.assertEqual(json.loads(body[76:])["pred"], [["Car", 0.9]])
        self.assertEqual(self.get(reconstruct, {"If-None-Match": headers["ETag"]})[0], 304)
        self.assertEqual(self.get(live)[1]["X-Recon-Count"], "0")
        channel = "detector"
        frame_id, pipeline_time, reconstruction_time = preview.latest_reconstruction_timing(channel)
        self.assertEqual(frame_id, 40)
        self.assertGreaterEqual(pipeline_time, 0.25)
        self.assertGreater(reconstruction_time, 0)
        logger.info.assert_not_called()

    def test_ego_filter_keeps_nearby_detections_and_original_annotations(self):
        from web_preview.reconstruction import without_ego_prediction

        ego = np.array([1, -2, -1, 4, 2, 1, np.pi / 2])
        prediction = {
            "boxes_lidar": np.array([
                [1, -0.5, -1, 4, 2, 1, np.pi / 2],  # Inside the rotated ego body.
                [2.1, -2, -1, 4, 2, 1, 0],          # Nearby, but outside its side.
                [1, -2, -1, 1, 1, 1, 0],
            ]),
            "name": np.array(["Car", "Car", "Pedestrian"]),
            "score": np.array([0.99, 0.8, 0.7]),
            "pred_labels": np.array([1, 1, 2]),
        }
        filtered = without_ego_prediction(prediction, ego)
        for key, values in prediction.items():
            self.assertEqual(len(values), 3)
            np.testing.assert_array_equal(filtered[key], values[1:])

    def test_default_ego_mesh_without_detections(self):
        fitter = Mock()
        ego = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=np.float32)
        preview = WebPointCloudPreview(["detector"], port=0, reconstruct=fitter, ego_mesh=ego)
        self.addCleanup(preview.close)
        self.url = preview.start().rstrip("/")
        live = "/api/frame?channel=detector"
        reconstruct = live + "&reconstruction=1"
        self.assertEqual(self.get(reconstruct)[0], 204)
        preview.publish("detector", 8, np.empty((0, 3)))
        deadline = monotonic() + 2
        while True:
            _, headers, body = self.get(reconstruct)
            if headers["X-Recon-Snapshot"] == "1" or monotonic() >= deadline:
                break
            sleep(0.01)
        self.assertEqual(headers["X-Recon-Count"], "1")
        self.assertEqual(headers["X-Recon-Vertices"], "3")
        np.testing.assert_array_equal(np.frombuffer(body[:36], dtype="<f4").reshape(-1, 3), ego)
        self.assertEqual(json.loads(body[36:]), {"gt": [], "pred": []})
        self.assertEqual(self.get(live)[1]["X-Recon-Count"], "0")
        fitter.assert_not_called()

    def test_latest_xyz_snapshot_and_polling(self):
        points = np.arange(16, dtype=np.float32).reshape(4, 4)
        with patch("web_preview.server.monotonic_ns", side_effect=[1, 2, 200_000_000, 200_000_001]):
            self.preview.publish("detector", 42, points)
            points.fill(-1)  # Changing producer memory does not change the published frame.
            self.preview.publish("detector", 43, points)  # Dropped by the same channel's rate limit.
            path = "/api/points?channel=detector"
            code, headers, body = self.get(path)
            self.assertEqual(code, 200)
            self.assertEqual(headers["X-Frame-Id"], "42")
            self.assertEqual(headers["X-Source-Points"], "4")
            np.testing.assert_array_equal(np.frombuffer(body, dtype="<f4"), [0, 1, 2, 12, 13, 14])
            cached = {"If-None-Match": headers["ETag"]}
            self.assertEqual(self.get(path, cached)[0], 304)

            self.preview.publish("detector", 44, points)
            self.preview.publish("second pass", 44, np.empty((0, 4), dtype=np.float32))
            code, headers, body = self.get(path, cached)
            self.assertEqual(code, 200)
            self.assertEqual(headers["X-Frame-Id"], "44")
            np.testing.assert_array_equal(np.frombuffer(body, dtype="<f4"), [-1] * 6)
            code, headers, body = self.get("/api/points?channel=second+pass")
            self.assertEqual((code, headers["X-Frame-Id"], body), (200, "44", b""))

    def test_layers_share_one_frame_and_reset_when_absent(self):
        points = np.array([[1, 2, 3, 0.1]], dtype=np.float32)
        gt = np.array([[4, 5, 6, 1, 2, 3, 0.5, 1], [0] * 8])
        pred = np.array([
            [0, 0, np.nan, 1, 1, 1, 0, 0],
            [7, 8, 9, 2, 4, 1, -0.5, 0.9],
            [1, 2, 3, 1, 2, 3, 0.0, 0.1],
        ])
        path = "/api/frame?channel=detector"
        with patch("web_preview.server.monotonic_ns", side_effect=[1, 2, 200_000_000]):
            self.preview.publish(
                "detector", 10, points, gt_boxes=gt, gt_labels=["Car", "Invalid"],
                pred_boxes=pred, pred_labels=["Invalid", "骑行者", "Pedestrian"],
                pred_scores=[0.05, 0.9, np.nan],
            )
            self.preview.publish("detector", 11, points)  # Fall within the throttle window.
            code, headers, body = self.get(path)
            self.assertEqual(code, 200)
            names = ("X-Frame-Id", "X-Point-Count", "X-GT-Count", "X-Pred-Count")
            self.assertEqual([headers[name] for name in names], ["10", "1", "1", "2"])
            geometry_end = (3 + 3 * 7) * 4
            np.testing.assert_array_equal(
                np.frombuffer(body[:geometry_end], dtype="<f4"),
                np.r_[points[0, :3], gt[0, :7], pred[1:, :7].ravel()],
            )
            self.assertEqual(json.loads(body[geometry_end:]), {
                "gt": [["Car", None]],
                "pred": [["骑行者", 0.9], ["Pedestrian", None]],
            })
            self.assertEqual(self.get("/api/points?channel=detector")[2], body[:12])
            cached = {"If-None-Match": headers["ETag"]}
            self.assertEqual(self.get(path, cached)[0], 304)

            self.preview.publish("detector", 12, points, gt_boxes=gt)
            code, headers, body = self.get(path, cached)
            self.assertEqual(code, 200)
            self.assertEqual([headers[name] for name in names], ["12", "1", "1", "0"])
            self.assertEqual(json.loads(body[40:]), {"gt": [["Unknown", None]], "pred": []})
