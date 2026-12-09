from utils import *
import carla

from carla_control import carla_client
from carla_control.environment import EnvironmentConfig

# from utils.mods.post_processing import mono_label_distance_tracker, multi_classes_assemble_tracker
import numpy as np
import open3d as o3d
import torch
import time

import os
os.environ["CUDA_LAUNCH_BLOCKING"] = "1"

import pcdet.config

import argparse
from copy import deepcopy
from itertools import repeat
from math import hypot
from pathlib import Path

from sensor_std import LidarConfig
from sensor_std.ground_truth import GroundTruthConfig, GroundTruthSource, boxes_in_lidar


def parse_arguments():
    argparser = argparse.ArgumentParser(description=__doc__)
    argparser.add_argument(
        "--host",
        metavar="H",
        default="127.0.0.1",
        help="IP of the host server (default: 127.0.0.1)",
    )
    argparser.add_argument(
        "-p",
        "--port",
        metavar="P",
        default=2000,
        type=int,
        help="TCP port to listen to (default: 2000)",
    )
    argparser.add_argument(
        "-c",
        "--config-filename",
        default="./configs/carla_predict_eval.yaml",
        help="config filename (*.yaml)",
    )
    argparser.add_argument(
        "-r",
        "--rolename",
        default="hero",
        help="rolename of the ego vehicle",
    )
    preview = argparser.add_mutually_exclusive_group()
    preview.add_argument(
        "-v",
        "--preview",
        action="store_true",
        help="preview current frame in Open3D",
    )
    preview.add_argument(
        "--web-preview",
        action="store_true",
        help="preview the current point cloud in a local browser",
    )
    argparser.add_argument(
        "--web-preview-port",
        type=int,
        metavar="PORT",
        help=(
            "browser preview port (default: 8765 with fallback to a free port; "
            "0 always picks a free port)"
        ),
    )
    argparser.add_argument(
        "--camera-config",
        metavar="YAML",
        help="attach RGB cameras from a single-camera or rig YAML (requires --web-preview)",
    )
    argparser.add_argument(
        "--web-road-plane",
        action="store_true",
        help="offer the road-plane overlay in the Web RGB camera even without KITTI recording",
    )
    argparser.add_argument(
        "--web-lane-gt",
        action="store_true",
        help="render nearby lane ground truth in the Web 3D preview",
    )
    argparser.add_argument(
        "--lidar-config",
        metavar="YAML",
        help="attach a LiDAR with this YAML (no LiDAR if omitted)",
    )
    argparser.add_argument(
        "--env-config",
        metavar="YAML",
        help="set the CARLA map, weather, lighting and time of day (optional)",
    )
    argparser.add_argument(
        "--gt-config",
        metavar="YAML",
        default=Path(__file__).resolve().parent / "configs" / "carla_gt.yaml",
        help="shared ground-truth rules for preview and KITTI export (default: configs/carla_gt.yaml)",
    )
    argparser.add_argument(
        "--kitti-capture-config",
        metavar="YAML",
        help="enable local KITTI recording controls (requires --web-preview and --camera-config)",
    )
    argparser.add_argument(
        "--object-detect",
        action="store_true",
        help="enable PointPillar object detection (off by default)",
    )
    argparser.add_argument(
        "--reconstruction-config",
        metavar="YAML",
        help="enable GCPR16 vehicle reconstruction in the Web preview using this YAML",
    )
    argparser.add_argument(
        "-n",
        "--noisy-lidar",
        action="store_true",
        help="switch to noisy lidar",
    )
    argparser.add_argument(
        "-e",
        "--evaluate",
        action="store_true",
        help="evaluate result after finishing replay",
    )
    args = argparser.parse_args()
    if args.web_preview_port is not None and not 0 <= args.web_preview_port <= 65535:
        argparser.error("--web-preview-port must be between 0 and 65535")
    if args.camera_config and not args.web_preview:
        argparser.error("--camera-config requires --web-preview")
    if args.web_lane_gt and not args.web_preview:
        argparser.error("--web-lane-gt requires --web-preview")
    if args.web_lane_gt and not args.lidar_config:
        argparser.error("--web-lane-gt requires --lidar-config")
    if args.web_road_plane and not (args.web_preview and args.camera_config):
        argparser.error("--web-road-plane requires --web-preview and --camera-config")
    if args.kitti_capture_config and not (args.web_preview and args.camera_config):
        argparser.error("--kitti-capture-config requires --web-preview and --camera-config")
    if args.reconstruction_config and not args.web_preview:
        argparser.error("--reconstruction-config requires --web-preview")
    if args.evaluate and not args.object_detect:
        argparser.error("--evaluate requires --object-detect")
    if not args.lidar_config:
        for flag, enabled in (
            ("--preview", args.preview), ("--kitti-capture-config", args.kitti_capture_config),
            ("--object-detect", args.object_detect), ("--reconstruction-config", args.reconstruction_config),
        ):
            if enabled:
                argparser.error(f"{flag} requires --lidar-config")
    return args


class replay_finished(Exception):
    pass


def carla_ticking(client, idx, data_dict):
    before_time = time.perf_counter()
    frame_id = client.carla_world.tick()
    after_time = time.perf_counter()
    return after_time - before_time, frame_id


def model_forwarding(model, idx, data_dict, score_threshold=None):
    pred_dicts, final_boxes, final_scores, final_labels = None, None, None, None
    before_time = time.perf_counter()

    if data_dict["points"] is not None:
        if score_threshold is not None:
            # Apply the UI setting on the inference thread, before OpenPCDet runs NMS.
            model.model_cfg.POST_PROCESSING.SCORE_THRESH = score_threshold
        pred_dicts, ret_dict = model.forward(data_dict)

        if isinstance(pred_dicts, list):
            cls_preds = pred_dicts[0]["pred_scores"]
            box_preds = pred_dicts[0]["pred_boxes"]
            label_preds = pred_dicts[0]["pred_labels"]
        else:
            cls_preds = pred_dicts["pred_scores"]
            box_preds = pred_dicts["pred_boxes"]
            label_preds = pred_dicts["pred_labels"]
            selected, selected_scores = class_agnostic_nms(
                box_scores=cls_preds, box_preds=box_preds,
                score_thresh=0.1 if score_threshold is None else score_threshold,
            )
            cls_preds = cls_preds[selected]
            label_preds = label_preds[selected]
            box_preds = box_preds[selected]
            pred_dicts = [
                {
                    "pred_scores": cls_preds,
                    "pred_labels": label_preds,
                    "pred_boxes": box_preds,
                }
            ]

        final_scores = cls_preds
        final_labels = label_preds
        final_boxes = box_preds
    after_time = time.perf_counter()
    return after_time - before_time, pred_dicts, final_boxes, final_scores, final_labels


def scene_rendering(
    idx,
    points,
    vis,
    final_boxes=None,
    final_scores=None,
    final_labels=None,
    gt_boxes=None,
):
    before_time = time.perf_counter()
    if points is not None:
        draw_scenes(
            vis,
            points=points[:, 1:],
            ref_boxes=final_boxes,
            ref_scores=final_scores,
            ref_labels=final_labels,
            gt_boxes=gt_boxes,
            confidence=None,
        )

    vis.poll_events()
    vis.update_renderer()
    vis.clear_geometries()
    after_time = time.perf_counter()
    return after_time - before_time, None


def main(args):
    logger = create_logger()
    lidar_config = None
    if args.lidar_config:
        try:
            lidar_config = LidarConfig.load(args.lidar_config)
        except (OSError, ValueError) as exc:
            raise SystemExit(f"Invalid LiDAR config: {exc}") from exc
    try:
        env_config = EnvironmentConfig.load(args.env_config) if args.env_config else EnvironmentConfig()
    except (OSError, ValueError) as exc:
        raise SystemExit(f"Invalid environment config: {exc}") from exc
    gt_config = None
    if lidar_config is not None:
        try:
            gt_config = GroundTruthConfig.load(args.gt_config)
        except (OSError, ValueError) as exc:
            raise SystemExit(f"Invalid GT config: {exc}") from exc
    camera_configs = ()
    if args.camera_config:
        from sensor_std import load_camera_configs

        try:
            camera_configs = load_camera_configs(args.camera_config)
        except (OSError, ValueError) as exc:
            raise SystemExit(f"Invalid camera config: {exc}") from exc

    capture_config = None
    if args.kitti_capture_config:
        from kitti_capture import CaptureConfig

        try:
            capture_config = CaptureConfig.load(args.kitti_capture_config)
        except (OSError, ValueError) as exc:
            raise SystemExit(f"Invalid KITTI capture config: {exc}") from exc
        if not any(camera.name == capture_config.camera for camera in camera_configs):
            raise SystemExit(f"KITTI capture camera {capture_config.camera!r} is not in --camera-config")

    reconstruction_config = None
    if args.reconstruction_config:
        from web_preview.reconstruction_config import ReconstructionConfig

        try:
            reconstruction_config = ReconstructionConfig.load(args.reconstruction_config)
        except (OSError, ValueError) as exc:
            raise SystemExit(f"Invalid reconstruction config: {exc}") from exc

    client = carla_client(host=args.host, port=args.port, logger=logger)
    client.init_client(timeout=60.0 if env_config.map is not None else 10.0)
    client.start_client(map_name=env_config.map)
    try:
        client.synchronize_client()
        env_config.apply(client.carla_world)
        client.launch_custom_scenario()
        lidar = client.attach_lidar(lidar_config) if lidar_config is not None else None
        run_perception(args, client, lidar, gt_config, camera_configs, capture_config, logger,
                       reconstruction_config=reconstruction_config)
    finally:
        try:
            if client.lidar_t is not None:
                client.lidar_t.close()
        finally:
            client.close_client()
        print("\nCarLA client closed!")


def run_perception(args, client, lidar, gt_config, camera_configs, capture_config, logger, *, reconstruction_config=None):
    initial_frame = client.carla_world.tick()  # Let the ego vehicle initialize.
    gt_source = None
    pcs_dataset = None
    if lidar is not None:
        gt_source = GroundTruthSource(client.carla_world, client.vehicle.id, gt_config)
        cfg = pcdet.config.cfg_from_yaml_file(args.config_filename, pcdet.config.cfg)
        dataset_cfg = cfg.DATA_CONFIG
        if not args.object_detect:
            # Keep preview filters, but skip voxelization used only by the detector.
            dataset_cfg = deepcopy(dataset_cfg)
            for channel, processors in (dataset_cfg.DATA_PROCESSOR or {}).items():
                dataset_cfg.DATA_PROCESSOR[channel] = [
                    step for step in processors if step["NAME"] != "transform_points_to_voxels"
                ]
        pcs_dataset = carla_point_cloud_dataset(
            dataset_cfg=dataset_cfg,
            logger=logger,
            lidar=lidar,
            class_names=cfg.CLASS_NAMES,
        )
    else:
        logger.info("LiDAR disabled; pass --lidar-config to enable it")
    preview_channels = pcs_dataset.preview_channel if pcs_dataset is not None else ()

    model = None
    if args.object_detect:
        try:
            from pcdet.models import build_network

            cfg_from_yaml_file("./cfgs/kitti_models/pointpillar.yaml", cfg)
            model = build_network(
                model_cfg=cfg.MODEL, num_class=len(cfg.CLASS_NAMES), dataset=pcs_dataset
            )
            model.load_params_from_file(
                filename="./model_zoo/pcdet/carla/pointpillar_fintune_30epoches.pth", logger=logger, to_cpu=True
            )
            model.cuda()
            model.eval()
        except Exception as e:
            model = None
            logger.error("Failed to load PointPillar: %s", e)
    else:
        logger.info("PointPillar detection disabled; pass --object-detect to enable it")

    visualizers = None
    web_preview = None
    cameras = []
    recorder = None
    road_source = None
    road_preview = None
    lane_source = None
    gt_frames = {}
    reconstruct = None
    ego_box = None
    timing_width = 0
    trackers = {}
    tracking_revision = None
    gt_annos = {channel_name: [] for channel_name in preview_channels}
    det_annos = {channel_name: [] for channel_name in preview_channels}
    try:
        if args.preview:
            visualizers = {}
            with open("./assets/view_status.json", "r") as input_stream:
                view_status = input_stream.read()

            for channel_name in preview_channels:
                vis = o3d.visualization.Visualizer()
                vis.create_window(window_name=channel_name, width=1920, height=1080)
                visualizers[channel_name] = vis
                vis.set_view_status(view_status)
        elif args.web_preview:
            from web_preview import WebPointCloudPreview
            from web_preview.reconstruction import without_ego_prediction

            if model is not None:
                from ekf_tracking import LidarTracking

                trackers = {channel: LidarTracking() for channel in preview_channels}
                ego_box = lidar.ego_box_in_lidar()
            ego_mesh = None
            if reconstruction_config is not None:
                try:
                    from web_preview.reconstruction import VehicleShapeReconstructor

                    reconstructor = VehicleShapeReconstructor(reconstruction_config)
                    ego_geometry = ego_box if ego_box is not None else lidar.ego_box_in_lidar()
                    ego_mesh = reconstructor.ego_mesh(ego_geometry)
                    ego_box = ego_geometry
                    reconstruct = reconstructor
                except (ImportError, OSError, RuntimeError, ValueError) as e:
                    logger.warning("GCPR16 reconstruction unavailable; keeping Web preview: %s", e)
            camera_previews = []
            if camera_configs:
                from sensor_std import camera_carla
                from web_preview.camera import CameraPreview

                for config in camera_configs:
                    capture_camera = capture_config is not None and config.name == capture_config.camera
                    if capture_camera:
                        from kitti_capture import KittiRecorder

                        recorder = KittiRecorder(capture_config, config.fov, logger)
                    camera = camera_carla(
                        client.carla_world, client.vehicle, config,
                        on_frame=recorder.add_camera if capture_camera else None,
                    )
                    cameras.append(camera)
                    try:
                        show_road = (
                            capture_camera and (capture_config.road_plane or args.web_road_plane)
                        ) or (capture_config is None and args.web_road_plane and road_preview is None)
                        tolerance = ((capture_config.road_plane_fit_tolerance_m if capture_camera else 0.12)
                                     if show_road else None)
                        preview = CameraPreview(camera, road_plane_tolerance=tolerance)
                        camera.init_camera()
                        camera_previews.append(preview)
                        if show_road:
                            road_preview = preview
                    except (RuntimeError, ValueError, ImportError) as exc:
                        if capture_camera:
                            raise SystemExit(f"KITTI capture camera {config.name!r} unavailable: {exc}") from exc
                        logger.warning("RGB camera %s unavailable: %s", config.name, exc)
                    if capture_camera and capture_config.occlusion_from_depth:
                        depth = camera_carla(client.carla_world, client.vehicle, config,
                                             on_frame=recorder.add_depth, blueprint_id="sensor.camera.depth")
                        cameras.append(depth)
                        try:
                            depth.init_camera()
                        except (RuntimeError, ValueError, ImportError) as exc:
                            raise SystemExit(f"KITTI depth camera for {config.name!r} unavailable: {exc}") from exc
            if recorder is not None:
                lidar.on_scan = recorder.add_lidar
            if args.web_lane_gt:
                from sensor_std.lane_ground_truth import LaneGroundTruthSource

                lane_source = LaneGroundTruthSource(client.carla_world, client.vehicle.id)
            if road_preview is not None:
                from kitti_capture.road_plane import RoadPlaneSource

                try:
                    road_source = RoadPlaneSource(client.carla_world, client.vehicle.id)
                except (RuntimeError, ValueError) as exc:
                    raise SystemExit(f"Road plane unavailable: {exc}") from exc
            initial_threshold = (
                float(model.model_cfg.POST_PROCESSING.SCORE_THRESH) if model is not None else None
            )
            web_preview = WebPointCloudPreview(
                preview_channels, port=args.web_preview_port,
                reconstruct=reconstruct, ego_mesh=ego_mesh, logger=logger,
                confidence=initial_threshold, tracking=bool(trackers), cameras=camera_previews,
                recorder=recorder, lane_gt=lane_source is not None, reconstruction_config=reconstruction_config,
            )
            try:
                url = web_preview.start()
            except OSError as e:
                port = args.web_preview_port
                if port:
                    raise SystemExit(
                        f"Cannot start Web preview on 127.0.0.1:{port}: {e}\n"
                        "Try --web-preview-port 0 to select a free port."
                    ) from e
                raise SystemExit(f"Cannot start Web preview on 127.0.0.1: {e}") from e
            print(f"Web preview: {url}", flush=True)

        want_gt = lidar is not None and (args.preview or args.web_preview or args.evaluate)
        if want_gt:
            initial_boxes = gt_source.collect(initial_frame)
            if initial_boxes is not None:
                gt_frames[initial_frame] = initial_boxes
        lane_snapshots = {}
        last_lane_scan = None
        lane_map = None
        if lane_source is not None:
            ground_box = ego_box if ego_box is not None else lidar.ego_box_in_lidar()
            lane_ground_z = float(ground_box[2] - ground_box[5] / 2)
            snapshot = client.carla_world.get_snapshot()
            lane_snapshots[snapshot.frame] = snapshot
        with torch.no_grad():
            data_stream = pcs_dataset if pcs_dataset is not None else repeat({})
            for idx, data_series in enumerate(data_stream):
                if client.vehicle.actor_state == carla.ActorState.Invalid:
                    raise replay_finished()

                ticking_time, capture_frame = carla_ticking(client, idx, None)
                snapshot = None
                if web_preview is not None:
                    snapshot = client.carla_world.get_snapshot()
                    ego = snapshot.find(client.vehicle.id)
                    velocity = ego.get_velocity() if ego is not None else None
                    web_preview.publish_speed(
                        3.6 * hypot(velocity.x, velocity.y, velocity.z) if velocity is not None else None
                    )
                if lane_source is not None and snapshot is not None:
                    lane_snapshots[snapshot.frame] = snapshot
                    if len(lane_snapshots) > 32:
                        del lane_snapshots[next(iter(lane_snapshots))]
                    scan_frame = lidar.last_scan_frame
                    if lidar.last_scan_pose is not None and scan_frame != last_lane_scan:
                        lane_map = lane_source.collect(lane_snapshots.get(scan_frame), lidar.last_scan_pose[1])
                        lane_map["ground_z"] = lane_ground_z
                        last_lane_scan = scan_frame
                road_points = None
                wants_road_recording = False
                if road_source is not None:
                    wants_road_preview = road_preview.wants_road_points()
                    if wants_road_preview or (recorder is not None and capture_config.road_plane):
                        snapshot = client.carla_world.get_snapshot()
                        if snapshot.frame == capture_frame:
                            wants_road_recording = recorder is not None and recorder.wants_road_points(
                                capture_frame, snapshot.timestamp.elapsed_seconds,
                            )
                            if wants_road_preview or wants_road_recording:
                                road_points = road_source.collect(snapshot)
                                if wants_road_preview:
                                    road_preview.add_road_points(capture_frame, road_points)
                live_boxes, live_labels = None, None
                if want_gt:
                    boxes = gt_source.collect(capture_frame)
                    if boxes is not None:
                        gt_frames[capture_frame] = boxes
                        if recorder is not None:
                            if not capture_config.road_plane:
                                recorder.add_ground_truth(capture_frame, boxes)
                            elif wants_road_recording:
                                recorder.add_ground_truth(capture_frame, boxes, road_points)
                    for old_frame in tuple(gt_frames):
                        if old_frame < capture_frame - 31:
                            del gt_frames[old_frame]
                    scan_pose = client.lidar_t.last_scan_pose
                    if scan_pose is not None:
                        live_boxes, live_labels = boxes_in_lidar(
                            gt_frames.get(client.lidar_t.last_scan_frame), scan_pose[1],
                        )
                evaluation_boxes = None
                if args.evaluate and live_boxes is not None:
                    ids = {name: i for i, name in enumerate(cfg.CLASS_NAMES, 1)}
                    class_ids = np.array([ids.get(name, 0) for name in live_labels])
                    xmin, ymin, _, xmax, ymax, _ = dataset_cfg.POINT_CLOUD_RANGE
                    x, y = live_boxes[:, :2].T
                    keep = (class_ids > 0) & (x >= xmin) & (x <= xmax) & (y >= ymin) & (y <= ymax)
                    evaluation_boxes = np.column_stack((live_boxes[keep], class_ids[keep]))

                for channel_name, data_dict in data_series.items():
                    vis = visualizers.get(channel_name) if visualizers else None

                    pre_time = data_dict["pre_time"]
                    forward_time, render_time = 0.0, 0.0
                    final_boxes, final_scores, final_labels = None, None, None
                    tracking_time = 0.0

                    if data_dict["points"] is not None:
                        score_threshold, confidence_revision = (
                            web_preview.confidence_settings() if web_preview is not None else (None, None)
                        )
                        preview_prediction = {}
                        if model is not None or vis:
                            batch_dict = pcs_dataset.collate_batch([data_dict])

                        if model is not None:
                            load_data_to_gpu(batch_dict)
                            (
                                forward_time,
                                pred_dicts,
                                final_boxes,
                                final_scores,
                                final_labels,
                            ) = model_forwarding(model, idx, batch_dict, score_threshold=score_threshold)
                            annos = pcs_dataset.generate_prediction_dicts(
                                batch_dict,
                                pred_dicts,
                                cfg.CLASS_NAMES,
                                output_path=None,
                            )

                            if args.evaluate and channel_name in gt_annos:
                                gt_annos[channel_name].append(
                                    {
                                        "frame_id": data_dict["frame_id"],
                                        "gt_boxes": evaluation_boxes,
                                    }
                                )
                                det_annos[channel_name].extend(annos)
                            if web_preview is not None and annos:
                                # Reuse the postprocessed boxes and annotations already on the CPU.
                                preview_prediction = annos[0]
                        if web_preview is not None:
                            before_preview = time.perf_counter()
                            if ego_box is not None:
                                preview_prediction = without_ego_prediction(preview_prediction, ego_box)
                            tracks = None
                            scan_frame = lidar.last_scan_frame
                            reconstruction_tracking = (scan_frame, (), frozenset()) if reconstruct is not None else None
                            if trackers:
                                if tracking_revision is not None and tracking_revision != confidence_revision:
                                    trackers = {channel: LidarTracking() for channel in trackers}
                                tracking_revision = confidence_revision
                                tracker = trackers.get(channel_name)
                                scan_pose = client.lidar_t.last_scan_pose
                                if tracker is not None and scan_pose is not None:
                                    started_tracking = time.perf_counter()
                                    tracks = tracker.update(
                                        preview_prediction, *scan_pose,
                                        frame_number=scan_frame,
                                    )
                                    if reconstruct is not None:
                                        reconstruction_tracking = (scan_frame, tracker.assignments, tracker.active_ids)
                                    tracking_time = time.perf_counter() - started_tracking
                            web_preview.publish(
                                channel_name,
                                data_dict["frame_id"],
                                data_dict["points"],
                                gt_boxes=live_boxes,
                                gt_labels=live_labels,
                                pred_boxes=preview_prediction.get("boxes_lidar"),
                                pred_labels=preview_prediction.get("name"),
                                pred_scores=preview_prediction.get("score"),
                                tracks=tracks, lane_map=lane_map,
                                reconstruction_tracking=reconstruction_tracking,
                                confidence_revision=confidence_revision,
                                compute_seconds=(
                                    pre_time + ticking_time + forward_time
                                    + (time.perf_counter() - before_preview)
                                ),
                            )
                            render_time = time.perf_counter() - before_preview
                        if vis:
                            render_time, _ = scene_rendering(
                                idx,
                                batch_dict["points"],
                                vis,
                                final_boxes,
                                final_scores,
                                final_labels,
                                live_boxes,
                            )

                        # render_time = time.perf_counter()

                        # if final_boxes is not None:
                        #     object_tracker.updates_object(final_boxes[np.newaxis, :, :], final_labels[np.newaxis, :], final_scores[np.newaxis, :])

                        # bounding_boxes, box_scores, box_labels, tracks = object_tracker.get_all_object()

                        # draw_scenes(vis,
                        #     points=data_dict['points'][:, 1:], ref_boxes=bounding_boxes,
                        #     ref_scores=box_scores, ref_labels=box_labels, confidence=None, tracks=tracks
                        # )
                        # draw_scenes(vis,
                        #     points=data_dict['points'][:, 1:], ref_boxes=None,
                        #     ref_scores=None, ref_labels=None, confidence=None, tracks=None
                        # )
                        # vis.poll_events()
                        # vis.update_renderer()
                        # vis.clear_geometries()

                        # render_time = time.perf_counter() - render_time

                        pipeline_time = pre_time + ticking_time + forward_time + render_time
                        timing_line = (
                            f"Compute time: {pre_time:.3f} + {ticking_time:.3f} + "
                            f"{forward_time:.3f} + {render_time:.3f} = {pipeline_time:.3f}s"
                        )
                        if trackers and tracking_time > 0:
                            timing_line += f" | EKF {tracking_time * 1000:.1f}ms"
                        if web_preview is not None and reconstruct is not None:
                            timing = web_preview.latest_reconstruction_timing(channel_name)
                            if timing is None:
                                timing_line += " | Recon: waiting"
                            else:
                                frame_id, frame_pipeline, recon_time = timing
                                timing_line += (
                                    f" | Recon frame {frame_id}: {frame_pipeline:.3f}s pipeline + "
                                    f"{recon_time:.3f}s recon = {frame_pipeline + recon_time:.3f}s"
                                )
                        print("\r" + timing_line.ljust(timing_width), end="", flush=True)
                        timing_width = len(timing_line)
                        # print(
                        #     f"Target amount: {len(final_boxes if (final_boxes is not None) else [])}"
                        # )
                        # logger.info(f"current uuid:{object_tracker.get_last_uuid()}")
    except replay_finished:
        print("\nreplay finished!")
    except KeyboardInterrupt:
        print("\nreplay interrupted!")
    except Exception as e:
        import traceback

        traceback.print_exc()
    finally:
        if web_preview is not None:
            web_preview.close()
        if recorder is not None:
            client.lidar_t.on_scan = None
            recorder.close()
        for camera in reversed(cameras):
            try:
                camera.close()
            except RuntimeError as exc:
                logger.warning("Could not close camera %s (%s): %s", camera.config.name, camera.blueprint_id, exc)
        if visualizers:
            for vis in visualizers.values():
                vis.destroy_window()

    if args.evaluate:
        print("start evaluation")
        res_dict, res_str = evaluation_result(gt_annos, det_annos, cfg.CLASS_NAMES)
        print(res_str)
        import os
        import json

        result_filename = os.path.join(
            "./evaluation_result",
            os.path.splitext(os.path.basename(args.recorder_filename))[0]
            + ("_noisy" if args.noisy_lidar else "")
            + ".json",
        )
        with open(result_filename, "w", encoding="utf-8") as f:
            json.dump(res_dict, f, indent=4, ensure_ascii=False, default=str)


if __name__ == "__main__":
    args = parse_arguments()
    main(args)
