"""Round-3 depth counterexamples for both the XYZ scalar and NumPy adapters."""
import importlib.util
import math
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor

from patrol_vn.contracts import Pose2D
from patrol_vn.depth_guard import DepthGuard, native_intrinsics
from patrol_vn.geo import SE2


GROUND = [(2., y, 0.) for y in (-.4, 0., .4)]
BACKENDS = (False, True) if importlib.util.find_spec("numpy") else (False,)
INTR = native_intrinsics(640, 480)


def feed(guard, t, hits=(), pose=None, speed=0.):
    return guard.process_points(GROUND + list(hits), pose=pose, speed_mps=speed,
                                timestamp_s=t, now_s=t)


class SurfaceTests(unittest.TestCase):
    def test_bottom_loss_with_upper_return_in_same_xy_voxel(self):
        low = (.740, -.43, .50)
        for backend in BACKENDS:
            for odometry in (False, True):
                for yaw in (0., math.radians(-1)):
                    with self.subTest(numpy=backend, pose=odometry, yaw=yaw):
                        guard = DepthGuard(use_numpy=backend, intrinsics=INTR)
                        start = Pose2D(0., 0., 0.) if odometry else None
                        end = Pose2D(.008, 0., yaw)
                        high = (*low[:2], .75)
                        first = feed(guard, 0., [high, low], start, .25)
                        self.assertEqual(first.status, "STOP_OBSTACLE")
                        self.assertEqual({h.z for h in guard._near}, {.5, .75})
                        xy = SE2.from_pose(end).inverse().apply(high[:2])
                        last = feed(guard, 1/30, [(*xy, high[2])], end if odometry else None, .25)
                        self.assertEqual(last.status, "STOP_BLIND_LATCHED")
                        self.assertTrue(last.latched)
                        self.assertIsNotNone(last.nearest_m)

    def test_higher_neighbor_inside_vertical_tolerance_cannot_cancel_bottom_loss(self):
        for backend in BACKENDS:
            for pose in (None, Pose2D(0., 0., 0.)):
                guard = DepthGuard(use_numpy=backend)
                # 10 cm is within the ordinary vertical tolerance for a face.
                feed(guard, 0., [(.740, 0., .50)], pose)
                self.assertEqual(feed(guard, .1, [(.741, 0., .60)], pose).status,
                                 "STOP_BLIND_LATCHED")

    def test_bottom_edge_survives_two_surfaces_inside_one_voxel(self):
        for backend in BACKENDS:
            guard = DepthGuard(use_numpy=backend)
            low, high = (.793, 0., .450), (.793, 0., .599)
            self.assertEqual(guard._cell(*low), guard._cell(*high))
            self.assertEqual(feed(guard, 0., [low, high]).status, "STOP_OBSTACLE")
            self.assertEqual(feed(guard, .1, [high]).status, "STOP_BLIND_LATCHED")

    def test_disappearance_alone_does_not_establish_a_wall_turn(self):
        for backend in BACKENDS:
            guard = DepthGuard(use_numpy=backend)
            upper = [(.74, i*.035, .59) for i in range(-9, 10)]
            self.assertEqual(feed(guard, 0., upper + [(.74, 0., .50)]).status, "STOP_OBSTACLE")
            self.assertEqual(feed(guard, .1, upper).status, "STOP_BLIND_LATCHED")

    def test_outer_stationary_neighbor_cannot_replace_an_inward_edge(self):
        for backend in BACKENDS:
            for odometry in (False, True):
                guard = DepthGuard(use_numpy=backend)
                for i in range(6):
                    t = i/30
                    pose = Pose2D(.25*t, 0., 0.) if odometry else None
                    hits = [(.953 + (4-i)*.25/30, .619, .35)]
                    if i < 5:
                        hits.append((.8951 + (4-i)*.25/30, .56163 + (4-i)*.70/30, .35))
                    result = feed(guard, t, hits, pose, .25)
                    self.assertEqual(result.status, "STOP_BLIND_LATCHED" if i == 5 else "CLEAR")

    def test_crossing_buffer_requires_inward_motion_and_projected_entry(self):
        for backend in BACKENDS:
            for side in (-1, 1):
                for odometry in (False, True):
                    for dy, final, expect in ((.70/30, .56163, True), (0., .56163, False),
                                              (-.01, .64, False), (.002, .76, False)):
                        with self.subTest(numpy=backend, side=side, pose=odometry, dy=dy):
                            guard = DepthGuard(use_numpy=backend)
                            for i in range(6):
                                t = i/30
                                pose = Pose2D(.25*t, 0., 0.) if odometry else None
                                hits = [] if i == 5 else [(.8951 + (4-i)*.25/30,
                                                         side*(final+(4-i)*dy), .35)]
                                result = feed(guard, t, hits, pose, .25)
                                self.assertEqual(result.status, "STOP_BLIND_LATCHED"
                                                 if expect and i == 5 else "CLEAR")

    def test_stationary_exterior_wall_is_not_a_crossing(self):
        for backend in BACKENDS:
            for pose in (None, Pose2D(0., 0., 0.)):
                guard = DepthGuard(use_numpy=backend)
                wall = [(.91 + i*.025, .57, .35) for i in range(7)]
                for i in range(8):
                    self.assertFalse(feed(guard, i/30, wall if i < 7 else [], pose).stop)

    def test_yaw_does_not_excuse_translation_or_loss_of_a_separate_object(self):
        for backend in BACKENDS:
            for speed, travel in ((0., 0.), (.25, 0.), (0., .01)):
                guard = DepthGuard(use_numpy=backend)
                wall = [(1.1, i*.04, z) for i in range(-9, 10) for z in (.45, .6, .75)]
                start = Pose2D(0., 0., 0.)
                target = Pose2D(travel, 0., math.radians(-1.))
                delta = SE2.from_pose(target).inverse()
                low = (.74, -.43, .50)
                first = feed(guard, 0., wall+[low], start, speed)
                self.assertFalse(first.latched)
                rotated = [(*delta.apply((x, y)), z) for x, y, z in wall]
                self.assertEqual(feed(guard, 1/30, rotated, target, speed).status,
                                 "STOP_BLIND_LATCHED")


class AcquisitionTests(unittest.TestCase):
    def test_iterator_errors_fail_closed_without_renewing_time(self):
        for backend in BACKENDS:
            for error in (OSError, RuntimeError, ValueError, TypeError, LookupError):
                with self.subTest(numpy=backend, error=error):
                    guard = DepthGuard(use_numpy=backend)
                    self.assertFalse(feed(guard, 1.).stop)

                    def broken():
                        yield from GROUND
                        raise error("sensor disconnected")

                    decision = guard.process_points(broken(), timestamp_s=1.2, now_s=1.2)
                    self.assertEqual(decision.status, "FAULT_ACQUISITION_FAILED")
                    self.assertTrue(decision.stop and decision.latched)
                    self.assertEqual(guard._last_s, 1.)
                    self.assertEqual(guard.watchdog(1.21), decision)
                    self.assertTrue(guard.watchdog(1.3).stop)
                    self.assertTrue(feed(guard, 1.31).latched)

    def test_watchdog_expires_during_blocked_acquisition(self):
        for backend in BACKENDS:
            guard = DepthGuard(use_numpy=backend)
            self.assertFalse(feed(guard, 1.).stop)
            entered, release = threading.Event(), threading.Event()

            def stalled():
                entered.set()
                if not release.wait(3.):
                    raise TimeoutError("test release")
                yield from GROUND
                raise OSError("read interrupted")

            with ThreadPoolExecutor(1) as executor:
                read = executor.submit(guard.process_points, stalled(), timestamp_s=1.24, now_s=1.24)
                try:
                    self.assertTrue(entered.wait(2.))
                    self.assertEqual(guard._last_s, 1.)
                    self.assertEqual(guard.watchdog(1.26).status, "FAULT_STALE_DEPTH")
                finally:
                    release.set()
                self.assertEqual(read.result().status, "FAULT_ACQUISITION_FAILED")
                self.assertTrue(guard.watchdog(1.27).stop)

    def test_interrupt_publishes_fault_before_propagating(self):
        def interrupted():
            yield from GROUND
            raise KeyboardInterrupt

        guard = DepthGuard(use_numpy=False)
        self.assertFalse(feed(guard, 1.).stop)
        with self.assertRaises(KeyboardInterrupt):
            guard.process_points(interrupted(), timestamp_s=1.1, now_s=1.1)
        self.assertEqual(guard.watchdog(1.11).status, "FAULT_ACQUISITION_FAILED")
        self.assertEqual(guard._last_s, 1.)
