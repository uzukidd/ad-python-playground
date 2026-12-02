"""CPU multi-object tracking using a coordinated-turn extended Kalman filter."""

from collections import deque
from dataclasses import dataclass

import numpy as np
from scipy.optimize import linear_sum_assignment


@dataclass
class _Track:
    id: int
    label: str
    state: np.ndarray
    covariance: np.ndarray
    last_seen: float
    trail: deque
    consecutive_hits: int = 1


def _predict_state(state, dt):
    """State [x, y, z, vx, vy, yaw_rate]; trapezoidal integration of rotating velocity."""
    angle = state[5] * dt
    c, s = np.cos(angle), np.sin(angle)
    rotation = np.array([[c, -s], [s, c]])
    velocity = rotation @ state[3:5]
    d_velocity = dt * np.array([-velocity[1], velocity[0]])
    predicted = state.copy()
    predicted[:2] += (state[3:5] + velocity) * (dt / 2)
    predicted[3:5] = velocity

    jacobian = np.eye(6)
    jacobian[:2, 3:5] = (np.eye(2) + rotation) * (dt / 2)
    jacobian[:2, 5] = d_velocity * (dt / 2)
    jacobian[3:5, 3:5] = rotation
    jacobian[3:5, 5] = d_velocity
    return predicted, jacobian


class EKFTracker:
    """Track labelled XYZ detections in a fixed world frame using simulation seconds."""

    def __init__(self, *, history_size=50, max_gap=0.6, max_tracks=128):
        self.history_size = history_size
        self.max_gap = max_gap
        self.max_tracks = max_tracks
        self._tracks = []
        self._next_id = 1
        self._timestamp = None
        self._frame_number = None
        self._assignments = self._last_scan_assignments = ()
        self._observations = None
        self._measurement_noise = np.diag([0.45**2, 0.45**2, 0.60**2])

    def update(self, centers, labels, timestamp, *, frame_number=None):
        if not np.isfinite(timestamp):
            raise ValueError("timestamp must be finite")
        centers = np.asarray(centers, dtype=float).reshape(-1, 3)
        labels = np.asarray(labels, dtype=str)
        if labels.shape != (len(centers),):
            raise ValueError("labels must match detection centers")
        if self._timestamp is not None and timestamp == self._timestamp:
            old_centers, old_labels = self._observations
            self._assignments = (
                self._last_scan_assignments
                if np.array_equal(centers, old_centers, equal_nan=True) and np.array_equal(labels, old_labels)
                else ()
            )
            return self.trajectories()
        previous_timestamp = self._timestamp
        self._observations = (centers.copy(), labels.copy())
        if self._timestamp is not None and timestamp < self._timestamp:
            self._tracks.clear()
        dt = 0.0 if self._timestamp is None else max(0.0, timestamp - self._timestamp)
        consecutive_frame = (frame_number is None or self._frame_number is None
                             or frame_number == self._frame_number + 1)
        self._frame_number = frame_number
        self._timestamp = timestamp
        self._tracks = [track for track in self._tracks if timestamp - track.last_seen <= self.max_gap]
        valid = np.isfinite(centers).all(axis=1)
        original_indices = np.flatnonzero(valid)
        centers, labels = centers[valid], labels[valid]
        assignments = []

        distance_gate_squared = 5.0**2
        # Above the 99% chi-square gate for a three-coordinate measurement.
        rejected = 1e6
        costs = np.full((len(self._tracks), len(centers)), rejected)
        innovation_covariances = []
        process_noise = np.diag([dt**3 * 4, dt**3 * 4, dt * 0.1, dt * 4, dt * 4, dt * 0.3])
        for i, track in enumerate(self._tracks):
            track.state, jacobian = _predict_state(track.state, dt)
            track.covariance = jacobian @ track.covariance @ jacobian.T + process_noise
            innovation = track.covariance[:3, :3] + self._measurement_noise
            innovation_covariances.append(innovation)
            candidates = np.flatnonzero(labels == track.label)
            offsets = centers[candidates] - track.state[:3]
            dist_squared = np.einsum("ij,ij->i", offsets, offsets)
            near = dist_squared <= distance_gate_squared
            offsets, candidates = offsets[near], candidates[near]
            if len(candidates):
                mahalanobis = np.einsum("ij,ji->i", offsets, np.linalg.solve(innovation, offsets.T))
                gated = mahalanobis <= 11.345
                costs[i, candidates[gated]] = mahalanobis[gated]

        matched = set()
        for row, column in zip(*linear_sum_assignment(costs)):
            if costs[row, column] >= rejected:
                continue
            matched.add(column)
            track = self._tracks[row]
            gain = np.linalg.solve(innovation_covariances[row], track.covariance[:3, :]).T
            track.state += gain @ (centers[column] - track.state[:3])
            residual = np.eye(6)
            residual[:, :3] -= gain
            # Joseph form keeps the covariance symmetric and positive semidefinite.
            track.covariance = (residual @ track.covariance @ residual.T
                                + gain @ self._measurement_noise @ gain.T)
            track.consecutive_hits = (track.consecutive_hits + 1
                                      if consecutive_frame and track.last_seen == previous_timestamp else 1)
            track.last_seen = timestamp
            track.trail.append(track.state[:3].copy())
            assignments.append((int(original_indices[column]), track.id, track.consecutive_hits))

        for column, (center, label) in enumerate(zip(centers, labels)):
            if len(self._tracks) >= self.max_tracks:
                break
            if column in matched:
                continue
            state = np.r_[center, 0.0, 0.0, 0.0]
            covariance = np.diag([0.45**2, 0.45**2, 0.60**2, 12.0**2, 12.0**2, 1.0])
            self._tracks.append(_Track(
                self._next_id, label, state, covariance, timestamp,
                deque([center.copy()], maxlen=self.history_size),
            ))
            assignments.append((int(original_indices[column]), self._next_id, 1))
            self._next_id += 1
        self._assignments = self._last_scan_assignments = tuple(assignments)
        return self.trajectories()

    @property
    def assignments(self):
        """(Detection row, track ID, consecutive hits) for the current scan."""
        return self._assignments

    @property
    def active_ids(self):
        return frozenset(track.id for track in self._tracks)

    def trajectories(self):
        """Return (track ID, filtered XYZ history); omit single-point detections."""
        return [(track.id, np.stack(track.trail)) for track in self._tracks if len(track.trail) >= 2]


class LidarTracking:
    """Run the tracker in world coordinates and project its trails into the current scan."""

    def __init__(self, **tracker_options):
        self._tracker = EKFTracker(**tracker_options)

    @property
    def assignments(self):
        return self._tracker.assignments

    @property
    def active_ids(self):
        return self._tracker.active_ids

    def update(self, prediction, timestamp, lidar_to_world, *, frame_number=None):
        boxes = prediction.get("boxes_lidar")
        labels = prediction.get("name")
        if boxes is None or labels is None or not len(boxes):
            points, labels = np.empty((0, 3)), []
        else:
            points = np.asarray(boxes)[:, :3]
        # CARLA's sensor pose expects +Y right; detection points use +Y left.
        matrix = np.asarray(lidar_to_world, dtype=float)
        axes = matrix[:3, :3] * [1, -1, 1]
        origin = matrix[:3, 3]
        world_points = points @ axes.T + origin
        trails = self._tracker.update(world_points, labels, timestamp, frame_number=frame_number)
        return [(track_id, (trail - origin) @ axes) for track_id, trail in trails]
