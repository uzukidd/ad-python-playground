import unittest

import numpy as np

from ekf_tracking import EKFTracker, LidarTracking
from ekf_tracking.tracker import _predict_state


class EKFTrackingTests(unittest.TestCase):
    def test_coordinated_turn_jacobian(self):
        state = np.array([1., 2., 3., 4., -2., .4])
        dt = .15
        _, jacobian = _predict_state(state, dt)
        step = 1e-5
        numerical = np.column_stack([
            (_predict_state(state + axis * step, dt)[0]
             - _predict_state(state - axis * step, dt)[0]) / (2 * step)
            for axis in np.eye(6)
        ])
        np.testing.assert_allclose(jacobian, numerical, atol=1e-8)

    def test_track_ids_lifecycle_and_duplicate_scan(self):
        tracker = EKFTracker(history_size=3, max_gap=.5)
        tracker.update([[0, 0, 0], [10, 0, 0]], ["Car", "Car"], 0.)
        trails = dict(tracker.update([[9.7, 0, 0], [.3, 0, 0]], ["Car", "Car"], .1))
        self.assertEqual(list(trails), [1, 2])
        self.assertLess(trails[1][-1, 0], 1.)
        self.assertGreater(trails[2][-1, 0], 9.)
        same_scan = dict(tracker.update([[40, 0, 0]], ["Car"], .1))
        np.testing.assert_array_equal(same_scan[1], trails[1])
        tracker.update([[.6, 0, 0]], ["Car"], .2)
        trails = dict(tracker.update([[.9, 0, 0]], ["Car"], .3))
        self.assertEqual(len(trails[1]), 3)
        self.assertEqual(len(trails[2]), 2)
        self.assertEqual(tracker.update([], [], .9), [])

    def test_consecutive_hits_count_unique_frames_and_reset_after_misses(self):
        tracker = EKFTracker()
        point = [[5, 0, 0]]
        for frame, hits in [(10, 1), (11, 2), (11, 2), (13, 1), (14, 2), (15, 3)]:
            tracker.update(point, ["Car"], frame * .05, frame_number=frame)
            self.assertEqual(tracker.assignments, ((0, 1, hits),))
        tracker.update([], [], .8, frame_number=16)
        self.assertEqual(tracker.assignments, ())
        self.assertEqual(tracker.active_ids, {1})
        tracker.update(point, ["Car"], .85, frame_number=17)
        self.assertEqual(tracker.assignments, ((0, 1, 1),))
        tracker.update([], [], 1.5, frame_number=30)
        self.assertEqual(tracker.active_ids, set())
        tracker.update(point, ["Car"], 1.55, frame_number=31)
        self.assertEqual(tracker.assignments, ((0, 2, 1),))

    def test_ego_motion_does_not_create_target_motion(self):
        tracker = LidarTracking()
        # A static world point (10, 3, 1); the sensor then moves and rotates 90 degrees.
        def prediction(xyz):
            return {"boxes_lidar": [xyz + [4, 2, 1, 0]], "name": ["Car"]}

        self.assertEqual(tracker.update(prediction([10, -3, 1]), 0., np.eye(4)), [])
        pose = np.array([[0., -1., 0., 2.], [1., 0., 0., 1.],
                         [0., 0., 1., 0.], [0., 0., 0., 1.]])
        trail_id, trail = tracker.update(prediction([2, 8, 1]), .1, pose)[0]
        self.assertEqual(trail_id, 1)
        np.testing.assert_allclose(trail, [[2, 8, 1], [2, 8, 1]])
