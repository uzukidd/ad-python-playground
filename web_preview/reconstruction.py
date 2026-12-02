"""GCPR16 fitting for the Web preview, with coalescing background jobs."""

from threading import Condition, Thread
from time import monotonic, perf_counter

import numpy as np


MAX_CANDIDATE_BOXES = 8
MAX_FITTED_VEHICLES = 5
MIN_CONSECUTIVE_HITS = 3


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

    def __init__(self, matrices_dir=None):
        # Fail early if the optional marching-cubes dependency is unavailable.
        import skimage.measure
        from vehicle_reconstruction_gcpr16 import GCPR16Reconstructor, GCPR16Scene

        self._model = GCPR16Reconstructor(matrices_dir=matrices_dir)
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
        boxes = np.asarray(boxes, dtype=np.float64)[:, :7]
        scores = np.asarray(scores)
        is_car = np.char.lower(np.asarray(labels, dtype=str)) == "car"
        valid = (is_car & np.isfinite(boxes).all(axis=1) & np.isfinite(scores)
                 & (boxes[:, 3:6] > 0).all(axis=1) & (np.linalg.norm(boxes[:, :2], axis=1) <= 45))
        indices = np.flatnonzero(valid)
        if not len(indices):
            return ()
        indices = indices[np.argsort(-scores[indices], kind="stable")]
        xyz = np.asarray(points[:, :3], dtype=np.float64)
        xyz = xyz[np.isfinite(xyz).all(axis=1)]

        # Check at most the eight highest-scoring ROIs, and fit at most three with enough returns.
        # An oriented-box crop is cheaper than running the solver on nearly empty detections.
        candidate_rows = indices[:MAX_CANDIDATE_BOXES]
        bounds = boxes[candidate_rows]
        scene = self._scene(xyz, bounds, coordinate_frame="lidar", vehi_reconstructor=self._model)
        vehicles = scene.get_vehicles()
        selected = np.flatnonzero(vehicles.pts.num_points_per_cloud() >= 20)[:MAX_FITTED_VEHICLES]
        if not len(selected):
            return ()
        if len(selected) != len(bounds):
            scene = self._scene(xyz, bounds[selected], coordinate_frame="lidar", vehi_reconstructor=self._model)
        scene.pose_estimate(iter=3, point_threshold=19, max_solver_iterations=16, max_distance=None)
        vehicles = scene.get_vehicles()
        meshes, _ = vehicles.reconstruct_at_scene(self._model, threshold=19)
        return tuple(
            (int(candidate_rows[selected[index]]), vertices[faces].reshape(-1, 3))
            for index, vertices, faces in zip(vehicles.reconstructed_indices, meshes.verts_list(), meshes.faces_list())
            if len(faces)
        )


class TrackedVehicleShapes:
    """Retain successful meshes in box-local coordinates for each active track."""

    def __init__(self, fit_indexed):
        self._fit_indexed = fit_indexed
        self._revision = None
        self._meshes = {}
        self._next_fit = 0.0

    def update(self, revision, points, boxes, labels, scores, assignments, active_ids):
        if revision != self._revision:
            self._revision = revision
            self._meshes.clear()
            self._next_fit = 0.0
        self._meshes = {track_id: mesh for track_id, mesh in self._meshes.items()
                        if track_id in active_ids}
        if boxes is None or labels is None or scores is None or not len(boxes):
            return (), 0.0

        boxes = np.asarray(boxes, dtype=float)
        assigned = [(row, track_id, hits) for row, track_id, hits in assignments
                    if track_id in active_ids and 0 <= row < len(boxes)
                    and np.isfinite(boxes[row, :7]).all() and (boxes[row, 3:6] > 0).all()]
        candidates = [(row, track_id) for row, track_id, hits in assigned
                      if hits >= MIN_CONSECUTIVE_HITS and track_id not in self._meshes
                      and str(labels[row]).lower() == "car"]
        elapsed = 0.0
        now = monotonic()
        if candidates and now >= self._next_fit:
            self._next_fit = now + 0.5
            rows, ids = zip(*candidates)
            rows = list(rows)
            started = perf_counter()
            for index, mesh in self._fit_indexed(points, boxes[rows], labels[rows], scores[rows]):
                box = boxes[rows[index]]
                self._meshes[ids[index]] = (mesh - box[:3]) @ _yaw_rotation(box[6])
            elapsed = perf_counter() - started

        meshes = tuple(self._meshes[track_id] @ _yaw_rotation(boxes[row, 6]).T + boxes[row, :3]
                       for row, track_id, _ in assigned if track_id in self._meshes)
        return meshes, elapsed


class ReconstructionWorker:
    """Run fits serially; only the latest pending job per channel is retained."""

    def __init__(self, fit, on_complete, logger):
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
            if tracking is None and now - self._last_submission.get(channel, -float("inf")) < 0.5:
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
                        self._tracked_shapes[channel] = TrackedVehicleShapes(self._fit.fit_indexed)
                    meshes, elapsed = self._tracked_shapes[channel].update(
                        frame.confidence_revision, points, boxes, labels, scores, *tracking,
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
