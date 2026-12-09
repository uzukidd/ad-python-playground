"""GCPR16 fitting for the Web preview, with coalescing background jobs."""

from threading import Condition, Thread
from time import monotonic, perf_counter

import numpy as np

from .reconstruction_config import ReconstructionConfig


def without_ego_prediction(prediction, ego_box):
    """Drop display-only Car predictions whose centers are inside the ego body."""
    boxes = prediction.get("boxes_lidar")
    labels = prediction.get("name")
    if ego_box is None or boxes is None or labels is None or not len(boxes):
        return prediction

    offset = boxes[:, :3] - ego_box[:3]
    c, s = np.cos(ego_box[6]), np.sin(ego_box[6])
    local = np.column_stack((offset[:, 0] * c + offset[:, 1] * s,
                             -offset[:, 0] * s + offset[:, 1] * c, offset[:, 2]))
    is_car = np.char.lower(np.asarray(labels, dtype=str)) == "car"
    keep = ~(is_car & (np.abs(local) <= ego_box[3:6] / 2).all(axis=1))
    if keep.all():
        return prediction
    filtered = prediction.copy()
    for key in ("boxes_lidar", "name", "score", "pred_labels"):
        if key in filtered:
            filtered[key] = np.asarray(filtered[key])[keep]
    return filtered


def _yaw_rotation(yaw):
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


class VehicleShapeReconstructor:
    """Fit a small set of confident car detections in the LiDAR coordinate frame."""

    def __init__(self, config):
        # Fail early if the optional marching-cubes dependency is unavailable.
        import skimage.measure
        from vehicle_reconstruction_gcpr16 import GCPR16Reconstructor, GCPR16Scene

        self._config = config
        self._model = GCPR16Reconstructor(matrices_dir=config.matrices_dir)
        self._scene = GCPR16Scene

    def ego_mesh(self, box):
        """Decode the mean shape once and align its bounds with the ego vehicle."""
        box = np.asarray(box, dtype=float)
        if box.shape != (7,) or not np.isfinite(box).all() or np.any(box[3:6] <= 0):
            raise ValueError("ego box must have finite geometry and positive dimensions")
        meshes = self._model.decode(np.zeros(self._model.k), to_meshes=True)
        vertices, faces = meshes.verts_list()[0], meshes.faces_list()[0]
        if not len(faces):
            raise ValueError("GCPR16 mean shape has no surface")
        # Canonical GCPR16 points face -Z with -Y up; the ego LiDAR frame faces +X.
        local = vertices[:, [2, 0, 1]] * [-1, 1, -1]
        lower, upper = local.min(axis=0), local.max(axis=0)
        local = (local - (lower + upper) / 2) * (box[3:6] / (upper - lower))
        placed = local @ _yaw_rotation(box[6]).T + box[:3]
        return placed[faces].reshape(-1, 3)

    def __call__(self, points, boxes, labels, scores):
        return tuple(mesh for _, mesh in self.fit_indexed(points, boxes, labels, scores))

    def fit_indexed(self, points, boxes, labels, scores):
        """Return successful meshes paired with their original detection row."""
        if boxes is None or labels is None or scores is None or not len(boxes):
            return ()
        config = self._config
        boxes = np.asarray(boxes, dtype=np.float64)[:, :7]
        scores = np.asarray(scores)
        is_car = np.char.lower(np.asarray(labels, dtype=str)) == "car"
        valid = (is_car & np.isfinite(boxes).all(axis=1) & np.isfinite(scores)
                 & (boxes[:, 3:6] > 0).all(axis=1) & (np.linalg.norm(boxes[:, :2], axis=1) <= config.max_distance_m))
        indices = np.flatnonzero(valid)
        if not len(indices):
            return ()
        indices = indices[np.argsort(-scores[indices], kind="stable")]
        xyz = np.asarray(points[:, :3], dtype=np.float64)
        xyz = xyz[np.isfinite(xyz).all(axis=1)]

        # Crop the strongest detections first and skip those with too few returns.
        candidate_rows = indices[:config.max_candidate_boxes]
        bounds = boxes[candidate_rows]
        scene = self._scene(xyz, bounds, coordinate_frame="lidar", vehi_reconstructor=self._model)
        vehicles = scene.get_vehicles()
        selected = np.flatnonzero(vehicles.pts.num_points_per_cloud() >= config.min_points)[:config.max_fitted_vehicles]
        if not len(selected):
            return ()
        if len(selected) != len(bounds):
            scene = self._scene(xyz, bounds[selected], coordinate_frame="lidar", vehi_reconstructor=self._model)
        scene.pose_estimate(iter=config.fit_iterations, point_threshold=config.min_points - 1,
                            max_solver_iterations=config.max_solver_iterations,
                            cost_tolerance=config.cost_tolerance, max_distance=None)
        vehicles = scene.get_vehicles()
        meshes, _ = vehicles.reconstruct_at_scene(self._model, threshold=config.min_points - 1)
        return tuple(
            (int(candidate_rows[selected[index]]), vertices[faces].reshape(-1, 3))
            for index, vertices, faces in zip(vehicles.reconstructed_indices, meshes.verts_list(), meshes.faces_list())
            if len(faces)
        )


class TrackedVehicleShapes:
    """Refresh active tracks periodically and place their latest meshes in each frame."""

    def __init__(self, fit_indexed, logger, config):
        self._config = config
        self._fit_indexed = fit_indexed
        self._logger = logger
        self._revision = None
        self._meshes = {}
        self._last_fit_attempt = {}

    def update(self, revision, scan_frame, points, boxes, labels, scores, assignments, active_ids):
        if revision != self._revision:
            self._revision = revision
            self._meshes.clear()
            self._last_fit_attempt.clear()
        for track_id in self._last_fit_attempt.keys() - active_ids:
            del self._last_fit_attempt[track_id]
            self._meshes.pop(track_id, None)
        if boxes is None or labels is None or scores is None or not len(boxes):
            return (), 0.0

        boxes = np.asarray(boxes, dtype=float)
        assigned = [(row, track_id, hits) for row, track_id, hits in assignments
                    if track_id in active_ids and 0 <= row < len(boxes)
                    and np.isfinite(boxes[row, :7]).all() and (boxes[row, 3:6] > 0).all()]
        config = self._config
        candidates = [(row, track_id) for row, track_id, hits in assigned
                      if scan_frame is not None and hits >= config.min_consecutive_hits
                      and str(labels[row]).lower() == "car"
                      and scan_frame - self._last_fit_attempt.get(track_id, -float("inf")) >= config.refit_interval_frames]
        elapsed = 0.0
        if candidates:
            # Fit the longest-waiting tracks first so the per-job vehicle limit is shared.
            candidates.sort(key=lambda pair: (self._last_fit_attempt.get(pair[1], -float("inf")), -scores[pair[0]]))
            rows, ids = zip(*candidates[:config.max_fitted_vehicles])
            rows = list(rows)
            self._last_fit_attempt.update(dict.fromkeys(ids, scan_frame))
            started = perf_counter()
            try:
                for index, mesh in self._fit_indexed(points, boxes[rows], labels[rows], scores[rows]):
                    box = boxes[rows[index]]
                    self._meshes[ids[index]] = (mesh - box[:3]) @ _yaw_rotation(box[6])
            except Exception:
                self._logger.exception("GCPR16 tracked shape fit failed for scan %s", scan_frame)
            elapsed = perf_counter() - started

        meshes = tuple(self._meshes[track_id] @ _yaw_rotation(boxes[row, 6]).T + boxes[row, :3]
                       for row, track_id, _ in assigned if track_id in self._meshes)
        return meshes, elapsed


class ReconstructionWorker:
    """Run fits serially; only the latest pending job per channel is retained."""

    def __init__(self, fit, on_complete, logger, config=None):
        self._config = config if config is not None else ReconstructionConfig()
        self._fit = fit
        self._on_complete = on_complete
        self._logger = logger
        self._condition = Condition()
        self._pending = {}
        self._last_submission = {}
        self._tracked_shapes = {}
        self._closed = False
        self._thread = Thread(target=self._run, name="web-vehicle-reconstruction", daemon=True)
        self._thread.start()

    def submit(self, channel, frame, points, boxes, labels, scores, tracking=None):
        now = monotonic()
        with self._condition:
            if self._closed:
                return
            if tracking is None:
                last = self._last_submission.get(channel, -float("inf"))
                if now - last < self._config.untracked_fit_interval_seconds:
                    return
            self._last_submission[channel] = now
            if boxes is None or not len(boxes):
                job = (frame, None, None, None, None, tracking)
            else:
                job = (frame, np.array(points[:, :3], copy=True), np.array(boxes, copy=True),
                       np.array(labels, copy=True) if labels is not None else None,
                       np.array(scores, copy=True) if scores is not None else None, tracking)
            self._pending[channel] = job
            self._condition.notify()

    def _run(self):
        while True:
            with self._condition:
                self._condition.wait_for(lambda: self._closed or self._pending)
                if self._closed:
                    return
                channel = next(iter(self._pending))
                frame, points, boxes, labels, scores, tracking = self._pending.pop(channel)
            started = perf_counter()
            elapsed = 0.0
            try:
                if tracking is not None:
                    if channel not in self._tracked_shapes:
                        self._tracked_shapes[channel] = TrackedVehicleShapes(
                            self._fit.fit_indexed, self._logger, self._config,
                        )
                    scan_frame, assignments, active_ids = tracking
                    meshes, elapsed = self._tracked_shapes[channel].update(
                        frame.confidence_revision, scan_frame, points, boxes, labels, scores, assignments, active_ids,
                    )
                else:
                    meshes = self._fit(points, boxes, labels, scores) if boxes is not None else ()
                    elapsed = perf_counter() - started if boxes is not None else 0.0
            except Exception:
                self._logger.exception("GCPR16 preview reconstruction failed for frame %s", frame.frame_id)
                meshes, elapsed = (), perf_counter() - started
            with self._condition:
                if self._closed:
                    return
                self._on_complete(channel, frame, meshes, elapsed)

    def close(self):
        with self._condition:
            self._closed = True
            self._pending.clear()
            self._condition.notify_all()
        # The solver itself has iteration limits; do not block CARLA cleanup on a fit in progress.
        self._thread.join(timeout=0.2)
