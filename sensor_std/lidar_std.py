try:
    from beamngpy import BeamNGpy, Scenario, Vehicle, set_up_simple_logging
    from beamngpy.sensors import Lidar
    from beamngpy.sensors.lidar import MAX_LIDAR_POINTS, LidarVisualiser
except:
    pass

try:
    import carla
except:
    pass

from threading import Thread
import time
import numpy as np
from queue import Queue


# Match the existing CARLA GT IDs: 1 for cars and 3 for two-wheelers.
_STATIC_VEHICLE_LABELS = (
    ("Car", 1), ("Truck", 1), ("Bus", 1), ("Motorcycle", 3), ("Bicycle", 3),
)


class lidar:
    def __init__(
        self,
        client,
        vehicle,
        lidar_para={},
        callback=None,
        logger=None,
        need_gt=False,
        pcs_cache=False,
    ) -> None:
        self.stream_thread = Thread(target=self.update_stream, args=[])
        self.vehicle = vehicle
        self.callback = callback
        self.lidar = Lidar("lidar", client, vehicle, **lidar_para)
        self.logger = logger
        self.need_gt = need_gt

        self.pcs_cache = pcs_cache

    def get_single_frame(self) -> np.array:
        def rotate(points, n):
            # Step 1
            n = n / np.linalg.norm(n)
            # Step 2
            theta = np.arctan2(n[1], n[0])
            phi = -np.arctan2(n[2], np.sqrt(n[0] ** 2 + n[1] ** 2))
            # Step 3
            R_z = np.array(
                [
                    [np.cos(theta), -np.sin(theta), 0],
                    [np.sin(theta), np.cos(theta), 0],
                    [0, 0, 1],
                ]
            )

            R_y = np.array(
                [
                    [np.cos(phi), 0, np.sin(phi)],
                    [0, 1, 0],
                    [-np.sin(phi), 0, np.cos(phi)],
                ]
            )
            points = np.dot(points, R_z)
            points = np.dot(points, R_y)
            return points

        self.vehicle.sensors.poll()
        points = self.lidar.poll()["pointCloud"]
        dir_lidar = np.array(self.lidar.get_direction())
        pos_lidar = np.array(self.lidar.get_position())

        points_np = np.array(points).reshape(-1, 3)
        points_np = points_np[points_np != [0, 0, 0]].reshape(-1, 3)
        points_np = points_np - pos_lidar[np.newaxis, :]
        points_np = rotate(points_np, dir_lidar)
        count = points_np.shape[0]
        _ = np.zeros(shape=(count, 4))
        _[:, 0:3] = points_np
        points_np = _

        if self.pcs_cache:
            points_np.astype(np.float32).tofile("./.np_cache/beamng_pcs.bin")

        return points_np

    def start_stream(self) -> None:
        self.stream_thread.run()

    def update_stream(self) -> None:
        while True:
            pre_time = time.perf_counter()
            points_np = self.get_single_frame()
            self.callback(points_np)
            aft_time = time.perf_counter()
            # self.logger.info(f"FPS:{1.0/(aft_time - pre_time)}")


class lidar_carla:
    def __init__(
        self,
        carla_world,
        vehicle,
        lidar_para={
            "upper_fov": "2.0",
            "lower_fov": "-24.8",
            "channels": "64.0",
            "range": "120.0",
            "points_per_second": "3300000",
            "semantic": False,
            "no_noise": False,
            "delta": 0.05,
            # "rotation_frequency":"20"
        },
        logger=None,
        need_gt=False,
        pcs_cache=False,
        pcs_frames_cache=1,
        *,
        config=None,
    ) -> None:
        self.config = config
        self._latest_scan = None
        self.on_scan = None
        self.last_scan_pose = None
        self.last_scan_frame = None
        self.vehicle = vehicle
        self.carla_world = carla_world
        self.logger = logger
        self.lidar_para = lidar_para
        self.lidar = None
        self._lidar_mount = None

        self.need_gt = need_gt
        self.ground_truth = None
        self._static_vehicle_boxes = None

        self.pcs_cache = pcs_cache

    def init_lidar(self):
        if self.config is None:
            lidar_bp = self.generate_lidar_bp(self.lidar_para, self.carla_world)
            self._lidar_mount = carla.Transform(carla.Location(x=-0.5, z=1.8))
        else:
            fixed_delta = self.carla_world.get_settings().fixed_delta_seconds
            lidar_bp = self.carla_world.get_blueprint_library().find("sensor.lidar.ray_cast")
            for name, value in self.config.attributes(fixed_delta).items():
                lidar_bp.set_attribute(name, value)
            self._lidar_mount = carla.Transform(
                carla.Location(**self.config.location), carla.Rotation(**self.config.rotation),
            )

        self.lidar = self.carla_world.spawn_actor(
            lidar_bp, self._lidar_mount, attach_to=self.vehicle,
            attachment_type=carla.AttachmentType.Rigid,
        )
        try:
            self.lidar.listen(self._pcs_callback)
        except BaseException:
            self.close()
            raise

    def close(self):
        actor, self.lidar = self.lidar, None
        self.on_scan = None
        if actor is not None and actor.is_alive:
            try:
                actor.stop()
            finally:
                actor.destroy()

    def ego_box_in_lidar(self):
        """Return the rigidly attached ego's [center, size, yaw] in point-cloud coordinates."""
        box = self.vehicle.bounding_box
        vehicle_to_lidar = np.asarray(self._lidar_mount.get_inverse_matrix())
        rotation = vehicle_to_lidar[:3, :3]
        center = rotation @ [box.location.x, box.location.y, box.location.z] + vehicle_to_lidar[:3, 3]
        forward = box.rotation.get_forward_vector()
        heading = rotation @ [forward.x, forward.y, forward.z]
        extent = box.extent
        return np.array([center[0], -center[1], center[2],
                         2 * extent.x, 2 * extent.y, 2 * extent.z,
                         np.arctan2(-heading[1], heading[0])])

    def generate_lidar_bp(self, arg, world):
        """Generates a CARLA blueprint based on the script parameters"""
        if arg["semantic"]:
            lidar_bp = world.get_blueprint_library().find(
                "sensor.lidar.ray_cast_semantic"
            )
        else:
            lidar_bp = world.get_blueprint_library().find("sensor.lidar.ray_cast")
            if arg["no_noise"]:
                lidar_bp.set_attribute("dropoff_general_rate", "0.0")
                lidar_bp.set_attribute("dropoff_intensity_limit", "1.0")
                lidar_bp.set_attribute("dropoff_zero_intensity", "0.0")
            else:
                lidar_bp.set_attribute("noise_stddev", "0.02")

        lidar_bp.set_attribute("upper_fov", arg["upper_fov"])
        lidar_bp.set_attribute("lower_fov", str(arg["lower_fov"]))
        lidar_bp.set_attribute("channels", str(arg["channels"]))
        lidar_bp.set_attribute("range", str(arg["range"]))
        lidar_bp.set_attribute("rotation_frequency", str(1 / arg["delta"]))
        lidar_bp.set_attribute("points_per_second", str(arg["points_per_second"]))
        return lidar_bp

    def _load_static_vehicle_boxes(self):
        """Cache map vehicle geometry in world coordinates, not actor boxes."""
        get_objects = getattr(self.carla_world, "get_environment_objects", None)
        labels = getattr(carla, "CityObjectLabel", None)
        rows = []
        if get_objects is not None and labels is not None:
            # Older CARLA releases expose a single Vehicles tag.
            vehicle_tags = (
                _STATIC_VEHICLE_LABELS if hasattr(labels, "Car") else (("Vehicles", 1),)
            )
            for name, class_id in vehicle_tags:
                tag = getattr(labels, name, None)
                if tag is None:
                    continue
                for obj in get_objects(tag):
                    box = obj.bounding_box  # Unlike an actor box, this is already in world space.
                    center, extent = box.location, box.extent
                    forward = box.rotation.get_forward_vector()
                    rows.append((
                        center.x, center.y, center.z,
                        2 * extent.x, 2 * extent.y, 2 * extent.z,
                        forward.x, forward.y, forward.z, class_id,
                    ))
        boxes = np.asarray(rows, dtype=np.float64).reshape(-1, 10)
        valid = np.isfinite(boxes).all(axis=1) & (boxes[:, 3:6] > 0).all(axis=1)
        return boxes[valid]

    def _static_ground_truth(self, lidar_transform):
        if self._static_vehicle_boxes is None:
            self._static_vehicle_boxes = self._load_static_vehicle_boxes()
        boxes = self._static_vehicle_boxes
        origin = lidar_transform.location
        offsets = boxes[:, :3] - (origin.x, origin.y, origin.z)
        max_range = float(self.lidar_para["range"])
        boxes = boxes[np.sum(offsets ** 2, axis=1) < max_range ** 2]
        if not len(boxes):
            return np.empty((0, 8), dtype=boxes.dtype)

        world_to_lidar = np.asarray(lidar_transform.get_inverse_matrix())
        rotation = world_to_lidar[:3, :3]
        centers = boxes[:, :3] @ rotation.T + world_to_lidar[:3, 3]
        headings = boxes[:, 6:9] @ rotation.T
        # Apply the same Y reflection as the point-cloud callback.
        centers[:, 1] *= -1
        yaw = np.arctan2(-headings[:, 1], headings[:, 0])
        return np.column_stack((centers, boxes[:, 3:6], yaw, boxes[:, 9]))

    def _update_ground_truth(self) -> None:
        ground_truth = []
        lidar_transform = self.lidar.get_transform()

        def rotate_yaw(points, yaw):
            theta = yaw
            R_z = np.array(
                [
                    [np.cos(theta), -np.sin(theta), 0],
                    [np.sin(theta), np.cos(theta), 0],
                    [0, 0, 1],
                ]
            )

            points = np.dot(points, R_z)
            return points

        def rotate_pitch(points, pitch):
            theta = pitch
            R_y = np.array(
                [
                    [np.cos(theta), 0, np.sin(theta)],
                    [0, 1, 0],
                    [-np.sin(theta), 0, np.cos(theta)],
                ]
            )

            points = np.dot(points, R_y)
            return points

        for npc in self.carla_world.get_actors().filter("*vehicle*"):
            if npc.id != self.vehicle.id:
                npc_transform = npc.get_transform()
                dist = npc_transform.location.distance(lidar_transform.location)

                if dist < 120:
                    # coordinate transformation bbox -> world -> lidar(ego vehicle)
                    bounding_box_loc = (
                        npc.bounding_box.location
                        + npc_transform.location
                        - lidar_transform.location
                    )
                    bounding_box_lwh = npc.bounding_box.extent
                    bounding_box_rot = (
                        npc.bounding_box.rotation.yaw
                        + npc_transform.rotation.yaw
                        - lidar_transform.rotation.yaw
                    )

                    boudning_box_np = np.zeros(8)

                    boudning_box_np[0] = bounding_box_loc.x
                    boudning_box_np[1] = bounding_box_loc.y
                    boudning_box_np[2] = bounding_box_loc.z

                    # semi lwh -> full lwh
                    boudning_box_np[3] = bounding_box_lwh.x * 2.0
                    boudning_box_np[4] = bounding_box_lwh.y * 2.0
                    boudning_box_np[5] = bounding_box_lwh.z * 2.0

                    boudning_box_np[6] = -np.radians(bounding_box_rot)

                    boudning_box_np[7] = 1 if int(npc.attributes["number_of_wheels"]) > 2 else 3

                    boudning_box_np[0:3] = rotate_yaw(
                        boudning_box_np[0:3],
                        np.radians(lidar_transform.rotation.yaw),
                    )
                    boudning_box_np[0:3] = rotate_pitch(
                        boudning_box_np[0:3],
                        np.radians(-lidar_transform.rotation.pitch),
                    )
                    boudning_box_np[1] = -boudning_box_np[1]
                    ground_truth.append(boudning_box_np)

        ground_truth.extend(self._static_ground_truth(lidar_transform))
        if ground_truth:
            self.ground_truth = np.stack(ground_truth)
        else:
            self.ground_truth = None

    def get_single_frame(self) -> np.array:
        scan = self._latest_scan
        res = None if scan is None else scan[0]
        self.last_scan_pose = None if scan is None else scan[1:3]
        self.last_scan_frame = None if scan is None else scan[3]
        if self.need_gt:
            self._update_ground_truth()
        return res, self.ground_truth

    def _pcs_callback(self, point_cloud) -> None:
        data = np.copy(np.frombuffer(point_cloud.raw_data, dtype=np.dtype("f4")))
        data = data.reshape((-1, 4))
        data[:, 1] = -data[:, 1]
        # Publish points, simulation timestamp, and sensor pose as one callback snapshot.
        scan = (data, point_cloud.timestamp, point_cloud.transform.get_matrix(),
                getattr(point_cloud, "frame", None))
        self._latest_scan = scan
        callback = self.on_scan
        if callback is not None:
            callback(scan)

        if self.pcs_cache:
            data.astype(np.float32).tofile("./.np_cache/carla_pcs.bin")
