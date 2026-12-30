"""Analytic Round-2 depth regressions, independent of the simulator."""
import math
import unittest

from patrol_vn.contracts import Intrinsics, Pose2D
from patrol_vn.depth_guard import DepthGuard, native_intrinsics
from patrol_vn.geo import SE3, chest_d435

try:
    import numpy as np
except ImportError:
    np = None


BACKENDS = (False, True) if np is not None else (False,)
INTR = native_intrinsics(640, 480)


def cloud(z=0., width=.40):
    return [(2., y, z) for y in (-width, 0., width)]


def sample(guard, t, points, pose=None):
    return guard.process_points(points, timestamp_s=t, now_s=t, pose=pose)


class DepthValidityTests(unittest.TestCase):
    @unittest.skipIf(np is None, "requires optional NumPy")
    def test_fully_masked_depth_and_cloud_invalidate_a_clear_frame(self):
        for backend in BACKENDS:
            for method, data in (("process", np.full((48, 64), 4, dtype=np.int16)),
                                 ("process", np.full((48, 64), 4., dtype=np.float32)),
                                 ("process_points", np.array(cloud()))):
                with self.subTest(backend=backend, method=method, dtype=data.dtype):
                    guard = DepthGuard(use_numpy=backend)
                    ingest = getattr(guard, method)
                    self.assertEqual(ingest(data, timestamp_s=0., now_s=0.).status, "CLEAR")
                    result = ingest(np.ma.array(data, mask=True), timestamp_s=.1, now_s=.1)
                    self.assertEqual(result.status, "FAULT_INVALID_DEPTH")
                    self.assertTrue(result.stop)
                    self.assertEqual(guard.watchdog(.11), result)

    @unittest.skipIf(np is None, "requires optional NumPy")
    def test_masked_outliers_and_obstacles_never_contribute(self):
        for backend in BACKENDS:
            guard = DepthGuard(use_numpy=backend)
            depth = np.ma.array(np.full((48, 64), 4., dtype=np.float32))
            depth[:25] = 1000.  # A majority of the raw pixels have invalid units.
            depth[24, 32] = .4
            depth[:25] = np.ma.masked
            clear = guard.process(depth, timestamp_s=0., now_s=0.)
            self.assertEqual(clear.status, "CLEAR")
            self.assertIsNone(clear.nearest_m)
            depth.mask[24, 32] = False
            self.assertEqual(guard.process(depth, timestamp_s=.1, now_s=.1).status, "STOP_OBSTACLE")

            points = np.ma.array(cloud())
            points[1, 2] = np.ma.masked  # No usable centre-sector observation.
            result = sample(DepthGuard(use_numpy=backend), 0., points)
            self.assertEqual(result.status, "FAULT_INVALID_DEPTH")

    def test_optical_ranges_field_of_view_and_physical_height_gate_coverage(self):
        # A wide level camera isolates height and radial range from FOV.
        level = SE3(((0, 0, 1), (-1, 0, 0), (0, -1, 0)), (0., 0., 1.))
        wide = dict(camera=level, intrinsics=Intrinsics(320, 180, 320, 240, 640, 480))
        cases = [
            ("height", wide, cloud(3.), [cloud(z) for z in (999., -999., -20., 3.01, -.26)]),
            ("nominal", {}, cloud(-.25), [cloud(z) for z in (999., -999., -20., 1.6)]),
            ("horizontal", dict(intrinsics=Intrinsics(1800, 433, 320, 240, 640, 480)),
             cloud(width=.3), [cloud()]),
            # x=2 m is inside the sector for both tests. With the pitched
            # camera, optical Z ranges from 1.816 to 2.023 m as height varies.
            ("optical_min", dict(min_range_m=1.9), cloud(), [cloud(.8)]),
            ("optical_max", dict(max_range_m=2.), cloud(.5), [cloud()]),
            ("radial", dict(wide, max_range_m=2.), cloud(), [cloud(3.)]),
        ]
        for backend in BACKENDS:
            for name, options, control, failures in cases:
                with self.subTest(backend=backend, case=name):
                    guard = DepthGuard(use_numpy=backend, **options)
                    self.assertEqual(sample(guard, 0., control).status, "CLEAR")
                    for points in failures:
                        guard = DepthGuard(use_numpy=backend, **options)
                        self.assertEqual(sample(guard, 0., points).status, "FAULT_INVALID_DEPTH")

    def test_invalid_speed_overwrites_clear_before_raising(self):
        for backend in BACKENDS:
            for method, data in (("process", [[4.] * 64 for _ in range(48)]),
                                 ("process_points", cloud())):
                for speed in (math.nan, math.inf, -math.inf, None, True, "0.25", 1e308):
                    with self.subTest(backend=backend, method=method, speed=speed):
                        guard = DepthGuard(use_numpy=backend)
                        ingest = getattr(guard, method)
                        self.assertEqual(ingest(data, timestamp_s=0., now_s=0.).status, "CLEAR")
                        with self.assertRaises(ValueError):
                            ingest(data, timestamp_s=.1, now_s=.1, speed_mps=speed)
                        result = guard.watchdog(.11)
                        self.assertEqual(result.status, "FAULT_INVALID_SPEED")
                        self.assertTrue(result.stop)
                        self.assertTrue(result.latched)


class BlindLossTests(unittest.TestCase):
    def test_oblique_box_last_visible_corner_crosses_bottom_not_side(self):
        # The far top corner is the last point of the box above the lower
        # frustum plane. It moves inward horizontally while disappearing.
        optical = chest_d435().inverse()
        for degrees, crossing_x, frame in ((-52, .835, 31), (-45, .805, 30)):
            c, s = math.cos(math.radians(degrees)), math.sin(math.radians(degrees))
            for backend in BACKENDS:
                for odometry in (False, True):
                    guard = DepthGuard(use_numpy=backend, intrinsics=INTR)
                    for i in (frame, frame+1):
                        t = i/30
                        corner = (crossing_x - .25*t + .25*c - .02*s,
                                  -1.05 + .70*t + .25*s + .02*c, .50)
                        x, y, z = optical.apply(corner)
                        u, v = INTR.cx + INTR.fx*x/z, INTR.cy + INTR.fy*y/z
                        self.assertTrue(0 < u < INTR.width)
                        self.assertEqual(v < INTR.height, i == frame)
                        points = cloud() + ([corner] if v < INTR.height else [])
                        result = guard.process_points(points, timestamp_s=t, now_s=t, speed_mps=.25,
                                                      pose=Pose2D(.25*t, 0, 0) if odometry else None)
                        self.assertEqual(result.status, "STOP_OBSTACLE" if i == frame
                                         else "STOP_BLIND_LATCHED")

    def test_rotated_point_still_inside_image_but_outside_corridor(self):
        yaw = -.25
        x, y, z = 1.5, .5, .1
        rotated = (x*math.cos(yaw) + y*math.sin(yaw), y*math.cos(yaw) - x*math.sin(yaw), z)
        xo, yo, zo = chest_d435().inverse().apply(rotated)
        self.assertAlmostEqual(INTR.cx + INTR.fx*xo/zo, 40.12, places=2)
        self.assertAlmostEqual(INTR.cy + INTR.fy*yo/zo, 434.92, places=2)
        for backend in BACKENDS:
            for returns in ([], [rotated]):
                with self.subTest(backend=backend, visible=bool(returns)):
                    guard = DepthGuard(use_numpy=backend)
                    first = sample(guard, 0., cloud() + [(x, y, z)], Pose2D(0, 0, 0))
                    self.assertEqual(first.status, "CLEAR")
                    self.assertAlmostEqual(first.nearest_m, x)
                    result = sample(guard, .1, cloud() + returns, Pose2D(0, 0, yaw))
                    self.assertEqual(result.status, "CLEAR" if returns else "STOP_BLIND_LATCHED")

    def test_pure_yaw_side_exit_requires_clearance_from_lower_edge(self):
        # For this point yaw -.35 places u=-24 and v=457. At yaw -.42
        # it crosses the horizontal boundary AND enters the last eight rows.
        for backend in BACKENDS:
            for pose, expected in ((Pose2D(0, 0, -.35), "CLEAR"),
                                   (Pose2D(0, 0, -.42), "STOP_BLIND_LATCHED"),
                                   (Pose2D(0, -1., -.001), "STOP_BLIND_LATCHED"),
                                   (Pose2D(0, -1., 0.), "STOP_BLIND_LATCHED")):
                guard = DepthGuard(use_numpy=backend)
                first = sample(guard, 0., cloud() + [(1.5, .5, .1)], Pose2D(0, 0, 0))
                self.assertEqual(first.status, "CLEAR")
                self.assertEqual(sample(guard, .1, cloud(), pose).status, expected)

    def test_no_pose_only_accepts_side_border_away_from_bottom_and_braking_zone(self):
        for backend in BACKENDS:
            for u, v, d, expected in ((.5, 240, .65, "CLEAR"),
                                      (639.5, 240, .65, "CLEAR"),
                                      (10., 240, .65, "STOP_BLIND_LATCHED"),
                                      (40., 240, .65, "STOP_BLIND_LATCHED"),
                                      (.5, 479.5, .65, "STOP_BLIND_LATCHED"),
                                      (.5, 240, .425, "STOP_BLIND_LATCHED")):
                with self.subTest(backend=backend, pixel=(u, v), depth=d):
                    point = chest_d435().apply(((u-INTR.cx)*d/INTR.fx, (v-INTR.cy)*d/INTR.fy, d))
                    guard = DepthGuard(use_numpy=backend)
                    first = sample(guard, 0., cloud() + [point])
                    self.assertAlmostEqual(first.nearest_m, point[0])
                    self.assertFalse(first.latched)
                    self.assertEqual(sample(guard, .1, cloud()).status, expected)

    def test_strip_boundary_motion_then_tall_obstacle_disappearance(self):
        for backend in BACKENDS:
            for pose in (None, Pose2D(0., 0., 0.)):
                guard = DepthGuard(use_numpy=backend)
                for t, y in ((0., .199), (.1, .201)):
                    result = sample(guard, t, cloud() + [(1.5, y, .5)], pose)
                    self.assertEqual(result.status, "CLEAR")
                self.assertEqual(sample(guard, .2, cloud(), pose).status, "STOP_BLIND_LATCHED")
                self.assertTrue(sample(guard, .3, cloud(), pose).latched)
