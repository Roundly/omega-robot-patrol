"""Depth safety regressions. Analytic pinhole and box fixtures need no simulator."""
import math
import sys
import unittest
from unittest.mock import patch

from patrol_vn.contracts import Pose2D
from patrol_vn.depth_guard import DepthGuard, blind_zone_m, native_intrinsics, stopping_distance
from patrol_vn.geo import chest_d435

try:
    import numpy as np
except ImportError:
    np = None

PATHS = (False, "auto") if np is not None else (False,)
GROUND = [(2., y, 0.) for y in (-.4, 0., .4)]
INTR = native_intrinsics(64, 48)


def frame(value):
    return [[value]*INTR.width for _ in range(INTR.height)]


def ground_rays():
    """For each pixel, get its floor and horizontal box-top intersections."""
    camera = chest_d435()
    tx, ty, tz = camera.translation
    for row in range(INTR.height):
        for col in range(INTR.width):
            dx, dy, dz = camera.rotate(((col+.5-INTR.cx)/INTR.fx, (row+.5-INTR.cy)/INTR.fy, 1))
            if dz >= 0:
                continue
            floor = -tz/dz
            top = (.10-tz)/dz
            yield row, col, floor, top, tx+dx*top, ty+dy*top, dx, dy


RAYS = list(ground_rays())


def box_frame(front, length):
    """Ray cast a 10 cm high box with vertical front and a continuous top."""
    depth = frame(0.)
    tx, ty, _ = chest_d435().translation
    for row, col, floor, top, x, y, dx, dy in RAYS:
        face = (front-tx)/dx
        if front <= x <= front+length and abs(y) <= .25:
            depth[row][col] = top
        elif top <= face <= floor and abs(ty+dy*face) <= .25:
            depth[row][col] = face
        else:
            depth[row][col] = floor
    return depth


class DepthHardening(unittest.TestCase):
    def test_low_boxes_latch_before_front_disappears(self):
        for vectorized in PATHS:
            for length in (.20, .60, 1.00):
                with self.subTest(length=length, vectorized=vectorized):
                    guard = DepthGuard(use_numpy=vectorized, intrinsics=INTR)
                    first = None
                    for i in range(55):
                        front = 1.85 - i*.5/30
                        d = guard.process(box_frame(front, length), timestamp_s=i/30,
                                          now_s=i/30, speed_mps=.5)
                        if d.stop and first is None:
                            first = front
                            self.assertGreater(i, 0)
                            self.assertEqual(d.status, "STOP_BLIND_APPROACH")
                            self.assertGreater(first - guard.x_front_m, .80)
                            self.assertGreater(first, blind_zone_m(height_m=.10))
                        if first is not None:
                            self.assertTrue(d.latched)
                    self.assertIsNotNone(first)

    def test_bottom_row_is_independent_of_visibility_margin(self):
        for path in PATHS:
            guard = DepthGuard(use_numpy=path, visibility_margin_m=0., bottom_edge_rows=1)
            depth = frame(4.)
            row, col, _, top, x, *_ = next(r for r in RAYS if r[0:2] == (47, 32))
            self.assertGreater(x, blind_zone_m(height_m=.1))
            depth[row][col] = top
            d = guard.process(depth, timestamp_s=0, now_s=0)
            self.assertEqual(d.status, "STOP_BLIND_APPROACH")
            self.assertTrue(d.latched)

    def test_protection_includes_front_and_height_specific_visibility(self):
        self.assertAlmostEqual(stopping_distance(-.5, x_front_m=.40),
                               .40 + .5*.25 + .5**2/(2*.8) + .20)
        guard = DepthGuard()
        for i, z in enumerate((.1, .2, .3)):
            x = blind_zone_m(height_m=z) + .15
            for sign in (1, -1):
                t = i + (.05 if sign == 1 else .10)
                d = guard.process_points(GROUND+[(x+sign*.001, 0., z)], timestamp_s=t, now_s=t)
                self.assertEqual(d.status, "CLEAR" if sign == 1 else "STOP_BLIND_APPROACH")
            guard.reset("manual")
        d = guard.process_points(GROUND+[(1.9, .1, .10)], speed_mps=2, timestamp_s=4, now_s=4)
        self.assertEqual(d.status, "STOP_BLIND_APPROACH")

    def test_range_units_far_background_and_sparse_frames(self):
        sparse = frame(0.)
        sparse[0][0] = 2.
        mixed = frame(4.)
        mixed[:25] = frame(95.)[:25]
        for path in PATHS:
            for bad in (frame(95.), frame(1000.), frame(.1), frame(5.01), frame(math.nan),
                        sparse, mixed):
                g = DepthGuard(use_numpy=path)
                d = g.process(bad, timestamp_s=0, now_s=0)
                self.assertEqual(d.status, "FAULT_INVALID_DEPTH")
                self.assertTrue(g.watchdog(.01).stop)
            # Known far-plane pixels do not participate in unit estimation.
            g = DepthGuard(use_numpy=path, far_clip_m=95.)
            d = g.process(mixed, timestamp_s=0, now_s=0)
            self.assertEqual(d.status, "CLEAR")
            self.assertIsNone(d.nearest_m)
            self.assertEqual(g.process(frame(95.), timestamp_s=.1, now_s=.1).status,
                             "FAULT_INVALID_DEPTH")

    def test_sector_coverage_rejects_blind_corridor_even_with_many_returns(self):
        camera_y = chest_d435().translation[1]
        for path in PATHS:
            for sector in (-1, 0, 1):
                depth = frame(4.)
                for row, col, floor, _, _, _, _, dy in RAYS:
                    y = camera_y + dy*floor
                    if (-1 if y < -.56/3 else 1 if y > .56/3 else 0) == sector:
                        depth[row][col] = 0.
                g = DepthGuard(use_numpy=path)
                self.assertEqual(g.process(depth, timestamp_s=0, now_s=0).status,
                                 "FAULT_INVALID_DEPTH")
        for points in ([], [(2, 0, 0)], GROUND[:2], [(2, 1, 0)]*50, [(95, 0, 0)]*100 + GROUND):
            d = DepthGuard().process_points(points, timestamp_s=0, now_s=0)
            self.assertEqual(d.status, "FAULT_INVALID_DEPTH")

    def test_shape_and_dtype_fault_overwrite_clear_and_latch(self):
        malformed = [{}, {"depth": frame(4.)}, frame(4.)[:-1],
                     [[[4.]]*INTR.width for _ in range(INTR.height)],
                     frame("4"), frame(True), [[], [0]]]
        if np is not None:
            malformed += [np.ones((480, 640, 1)), np.ones((48, 64), dtype=object),
                          np.ones((48, 64), dtype=complex)]
        for path in PATHS:
            for bad in malformed:
                g = DepthGuard(use_numpy=path, intrinsics=INTR)
                self.assertFalse(g.process(frame(4.), timestamp_s=0., now_s=0.).stop)
                d = g.process(bad, timestamp_s=.1, now_s=.1)
                self.assertEqual(d.status, "FAULT_MALFORMED_DEPTH")
                self.assertTrue(d.latched)
                self.assertEqual(g.watchdog(.11), d)
                self.assertTrue(g.process(frame(4.), timestamp_s=.2, now_s=.2).stop)

    @unittest.skipIf(np is None, "optional NumPy")
    def test_ndarray_point_cloud_path_matches_scalar(self):
        for data in (GROUND, GROUND+[(1.25, .10, .10)], GROUND[:2], [(95, 0, .1)]):
            points = np.asarray(data, dtype=np.float32)
            decisions = [DepthGuard(use_numpy=path).process_points(points, timestamp_s=0, now_s=0)
                         for path in PATHS]
            self.assertEqual(decisions[0], decisions[1])

    def test_elevator_feedback_and_calibration_interlocks(self):
        for method, data in (("process_points", GROUND), ("process", frame(4.))):
            guard = DepthGuard(require_elevator_feedback=True)
            hit = guard.process_points(GROUND+[(1.25, 0., .1)], timestamp_s=0, now_s=0,
                                       elevator_h_m=.60)
            self.assertTrue(hit.latched)
            for i, options in enumerate(({}, dict(elevator_h_m=.75), dict(elevator_h_m=.60,
                                       elevator_moving=True), dict(elevator_h_m=math.nan)), 1):
                d = getattr(guard, method)(data, timestamp_s=i/30, now_s=i/30, **options)
                self.assertEqual(d.status, "FAULT_ELEVATOR_MISMATCH")
                self.assertTrue(d.latched)
            real = DepthGuard(synthetic=False, require_vectorized=False)
            d = getattr(real, method)(data, timestamp_s=0, now_s=0)
            self.assertEqual(d.status, "FAULT_UNCALIBRATED")
            calibrated = chest_d435(calibration=chest_d435().matrix)
            real = DepthGuard(synthetic=False, camera=calibrated, require_vectorized=False)
            d = getattr(real, method)(data, timestamp_s=0, now_s=0, elevator_h_m=.605)
            self.assertEqual(d.status, "CLEAR")

    def test_pose_compensated_mall_wall_turn(self):
        # Mall block_05's west face is x=6.6, y=4.6..7.4, z=0..0.6.
        optical = chest_d435().inverse()
        for with_pose in (True, False):
            g = DepthGuard()
            for degree in range(91):
                yaw = math.radians(degree)
                s, c = math.sin(yaw), math.cos(yaw)
                points = GROUND.copy()
                for i in range(-150, 131):
                    x, y = .9*c+i*.01*s, -.9*s+i*.01*c
                    # Supply the actual frustum. Cropping at the corridor
                    # edge invents a disappearance inside the image at 77°.
                    xo, yo, zo = optical.apply((x, y, .60))
                    if zo > .25 and abs(xo/zo) < INTR.cx/INTR.fx and abs(yo/zo) < INTR.cy/INTR.fy:
                        points.append((x, y, .60))
                pose = Pose2D(5.7, 6.1, yaw) if with_pose else None
                d = g.process_points(points, timestamp_s=degree/30, now_s=degree/30, pose=pose)
                self.assertIn(d.status, ("STOP_OBSTACLE", "CLEAR"))
                self.assertFalse(d.latched)
            self.assertFalse(d.stop)

    def test_lateral_exit_and_unexplained_loss_on_return(self):
        g = DepthGuard()
        pose = Pose2D(0, 0, 0)
        self.assertFalse(g.process_points(GROUND+[(1.5, .50, .10)], timestamp_s=0, now_s=0,
                                          pose=pose).stop)
        self.assertFalse(g.process_points(GROUND, timestamp_s=.1, now_s=.1,
                                          pose=Pose2D(0, 0, -.35)).stop)
        self.assertEqual(g.process_points(GROUND, timestamp_s=.2, now_s=.2, pose=pose).status,
                         "STOP_BLIND_LATCHED")

    def test_unexplained_near_loss_inside_wall_still_latches(self):
        for pose in (None, Pose2D(0, 0, 0)):
            g = DepthGuard()
            wall = [(1.5, y, .6) for y in (-.10, .10, .30)]
            self.assertFalse(g.process_points(GROUND+wall, timestamp_s=0, now_s=0, pose=pose).stop)
            del wall[1]
            d = g.process_points(GROUND+wall, timestamp_s=.1, now_s=.1, pose=pose)
            self.assertEqual(d.status, "STOP_BLIND_LATCHED")

    def test_reset_never_rewinds_timestamps(self):
        g = DepthGuard()
        self.assertTrue(g.process_points(GROUND+[(1.2, 0, .1)], timestamp_s=1, now_s=1).latched)
        g.reset("manual")
        for t in (0., 1.):
            self.assertEqual(g.process_points(GROUND, timestamp_s=t, now_s=t).status,
                             "FAULT_STALE_DEPTH")
        g.reset("manual", now_s=2.)
        g.reset("manual", now_s=.5)
        self.assertEqual(g.process_points(GROUND, timestamp_s=1.99, now_s=2).status,
                         "FAULT_STALE_DEPTH")
        self.assertFalse(g.process_points(GROUND, timestamp_s=2.01, now_s=2.01).stop)

    def test_vectorization_defaults_and_required_backend(self):
        self.assertEqual(DepthGuard().use_numpy, np is not None)
        with patch.dict(sys.modules, {"numpy": None}):
            with self.assertRaisesRegex(RuntimeError, "NumPy"):
                DepthGuard(synthetic=False)
            with self.assertRaisesRegex(RuntimeError, "NumPy"):
                DepthGuard(require_vectorized=True)
            self.assertFalse(DepthGuard(synthetic=False, require_vectorized=False).use_numpy)
            self.assertFalse(DepthGuard().use_numpy)
