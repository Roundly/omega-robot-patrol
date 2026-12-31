"""Analytic XML, timestamp and native optical-depth regression checks."""
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from xml.etree import ElementTree

from patrol_vn.contracts import Pose2D, PoseSample
from patrol_vn.depth_guard import DepthGuard, blind_zone_m, native_intrinsics, stopping_distance
from patrol_vn.geo import PoseBuffer, SE2, SE3, chest_d435


class GeometryTests(unittest.TestCase):
    def assertVectorAlmostEqual(self, actual, expected):
        self.assertEqual(len(actual), len(expected))
        for a, b in zip(actual, expected):
            self.assertAlmostEqual(a, b, places=10)

    def test_optical_transform_from_xml(self):
        xml = ElementTree.parse(Path(__file__).resolve().parents[1] / "models" / "omega.xml")
        base = xml.find(".//body[@name='base_link']")
        carriage = base.find(".//body[@name='carriage']")
        lift = carriage.find("joint[@name='elevator_joint']")
        mount = carriage.find("body[@name='chest_d435_mount']")
        camera = mount.find("camera[@name='chest_d435']")
        pitch = float(mount.attrib["euler"].split()[1])
        xyz = [list(map(float, b.attrib["pos"].split())) for b in (base, carriage, mount)]
        x, y, z = map(sum, zip(*xyz))
        dx, dy, dz = map(float, camera.attrib["pos"].split())
        c, s = math.cos(pitch), math.sin(pitch)
        self.assertEqual(tuple(map(float, camera.attrib["xyaxes"].split())), (0, -1, 0, 0, 0, 1))
        nominal = chest_d435()
        self.assertFalse(nominal.calibrated)
        self.assertVectorAlmostEqual(nominal.rotate((0, 0, 1)), (c, 0, -s))
        self.assertVectorAlmostEqual(nominal.rotate((0, 1, 0)), (-s, 0, -c))
        self.assertVectorAlmostEqual(nominal.rotate((1, 0, 0)), (0, -1, 0))
        for h in map(float, lift.attrib["range"].split()):
            height = z + h - float(lift.attrib["ref"]) - s * dx + c * dz
            offset = x + c * dx + s * dz
            self.assertVectorAlmostEqual(chest_d435(h).translation, (offset, y + dy, height))
            lower = pitch + math.radians(float(camera.attrib["fovy"])) / 2
            self.assertAlmostEqual(blind_zone_m(h), offset + height / math.tan(lower))
            self.assertAlmostEqual(blind_zone_m(h, height_m=.1), offset + (height - .1) / math.tan(lower))
        self.assertGreater(blind_zone_m(intrinsics=native_intrinsics(640, 480, math.radians(42))),
                           blind_zone_m() + .3)
        with self.assertRaises(ValueError):
            chest_d435(.81)

    def test_measured_matrix_and_rigid_inverses(self):
        matrix = [[0, 0, 1, .2], [-1, 0, 0, -.01], [0, -1, 0, .95], [0, 0, 0, 1]]
        with TemporaryDirectory() as folder:
            path = Path(folder) / "measured.json"
            path.write_text(json.dumps(matrix), encoding="utf-8")
            measured = chest_d435(.75, calibration=path)
        self.assertTrue(measured.calibrated)
        self.assertVectorAlmostEqual(measured.translation, (.2, -.01, 1.10))
        self.assertVectorAlmostEqual(measured.apply((.1, .2, 1)), (1.2, -.11, .90))
        point = (3, 2, 4)
        self.assertVectorAlmostEqual((measured.inverse() @ measured).apply(point), point)
        self.assertFalse(chest_d435(calibration=SE3.from_matrix(matrix)).calibrated)
        matrix[0][2] = -1  # reflection
        with self.assertRaises(ValueError):
            chest_d435(calibration=matrix)
        pose = SE2(-1.2, 2.3, -2.8)
        self.assertVectorAlmostEqual(pose.inverse().apply(pose.apply((2, 6))), (2, 6))

    def test_odometry_interpolates_but_corrections_step(self):
        for explicit in (True, False):
            with self.subTest(explicit=explicit):
                history = PoseBuffer()
                for t, shift in ((0, 1), (.1, 4)):
                    correction = Pose2D(shift, 2, math.pi / 2)
                    history.add(PoseSample(t, shift, 2 + t, math.pi / 2, 7,
                                           odom_pose=Pose2D(t, 0, 0),
                                           map_correction=correction if explicit else None))
                mid = history.query(.05, localization_epoch=7)
                self.assertTrue(mid.ok)
                self.assertAlmostEqual(mid.pose.x_m, 1)
                self.assertAlmostEqual(mid.pose.y_m, 2.05)
                self.assertAlmostEqual(mid.sample.odom_pose.x_m, .05)
                self.assertEqual(history.query(.1).pose.x_m, 4)
                self.assertEqual(history.query(.1, localization_epoch=8).error, "epoch_mismatch")

    def test_pose_discontinuities_and_wrap(self):
        history = PoseBuffer(max_gap_s=.15)
        history.add(PoseSample(0, 0, 0, math.pi - .1, 0))
        history.add(PoseSample(.1, 0, 0, -math.pi + .1, 0))
        self.assertAlmostEqual(abs(history.query(.05).pose.yaw_rad), math.pi)
        history.add(PoseSample(.2, .2, 0, -math.pi + .1, 0))
        self.assertEqual(history.query(.15).error, "velocity_jump")
        history.add(PoseSample(.4, .2, 0, -math.pi + .1, 0))
        self.assertEqual(history.query(.3).error, "gap")
        history.add(PoseSample(.5, .2, 0, 0, 1, quality_ok=False))
        self.assertEqual(history.query(.5).error, "low_quality")
        self.assertEqual(history.query(.1, now_s=.6).error, "stale")
        with self.assertRaises(ValueError):
            history.add(PoseSample(.5, 0, 0, 0, 1))
        with self.assertRaises(ValueError):
            history.add(PoseSample(.6, 0, 0, 0, 1, synthetic=False))

    def test_held_sample_age_uses_measurement_time(self):
        history = PoseBuffer(max_age_s=.25)
        history.add(PoseSample(0, 0, 0, 0, 1))
        self.assertEqual(history.query(.24, now_s=.25).sample.timestamp_s, 0)
        self.assertEqual(history.query(.24, now_s=.48).error, "stale")

    def test_jump_rejected_for_exact_and_held_queries(self):
        for dx, yaw in ((.2, 0), (0, .4)):
            with self.subTest(dx=dx, yaw=yaw):
                history = PoseBuffer()
                history.add(PoseSample(0, 0, 0, 0, 1))
                history.add(PoseSample(.1, dx, 0, yaw, 1))
                self.assertEqual(history.query(.1).error, "velocity_jump")
                self.assertEqual(history.query(.12).error, "velocity_jump")
                history.add(PoseSample(.2, 5, 0, 0, 2))
                self.assertEqual(history.query(.1).error, "velocity_jump")
                self.assertEqual(history.query(.2).pose.x_m, 5)


class DepthTests(unittest.TestCase):
    ground = [(3., y, 0.) for y in (-.4, 0., .4)]

    def test_metric_native_depth_and_stale_latch(self):
        guard = DepthGuard(intrinsics=native_intrinsics(65, 49))
        self.assertEqual(guard.watchdog(0).status, "FAULT_STALE_DEPTH")
        depth = [[4.] * 65 for _ in range(49)]
        depth[0][:4] = [0, math.nan, -1, None]
        depth[24][32] = .4
        hit = guard.process(depth, timestamp_s=.1, now_s=.1)
        self.assertAlmostEqual(hit.nearest_m, chest_d435().apply((0, 0, .4))[0])
        self.assertEqual(hit.status, "STOP_OBSTACLE")
        stale = guard.watchdog(.4)
        self.assertEqual(stale.status, "FAULT_STALE_DEPTH")
        self.assertTrue(stale.latched)
        lost = guard.process(None, timestamp_s=.41, now_s=.41)
        self.assertEqual(lost.status, "FAULT_INVALID_DEPTH")
        self.assertTrue(lost.latched)
        with self.assertRaises(ValueError):
            guard.reset("three_empty_frames")
        guard.reset("radar_clear")
        self.assertTrue(guard.watchdog(.42).stop)
        self.assertEqual(guard.process([[.2]], timestamp_s=.43, now_s=.43).status, "FAULT_MALFORMED_DEPTH")

    def test_lost_near_sector_despite_other_returns(self):
        guard = DepthGuard()
        points = [(1.5, .1, .1), (1.5, -.1, .1)] + self.ground
        self.assertFalse(guard.process_points(points, timestamp_s=1, now_s=1).stop)
        points[0] = (4, .1, .8)
        result = guard.process_points(points, timestamp_s=1.1, now_s=1.1)
        self.assertEqual(result.status, "STOP_BLIND_LATCHED")
        guard.reset("manual")
        result = guard.process_points([(1, 0, .01), (1, 1, .3), (1, 0, 2)] + self.ground,
                                      timestamp_s=2, now_s=2)
        self.assertEqual(result.status, "CLEAR")

    def test_parametric_braking(self):
        self.assertEqual(stopping_distance(0, d_min=.72), .72)
        self.assertAlmostEqual(stopping_distance(2, t_react=.4, a_eff=2, d_margin=.3), 2.42)
        with self.assertRaises(ValueError):
            stopping_distance(1, a_eff=0)
        guard = DepthGuard()
        result = guard.process_points([(2, .1, 1)] + self.ground, timestamp_s=0, now_s=0, speed_mps=2)
        self.assertEqual(result.status, "STOP_OBSTACLE")
        self.assertAlmostEqual(result.d_req_m, stopping_distance(2))

    def test_complete_depth_loss_after_clear_frame(self):
        guard = DepthGuard()
        self.assertFalse(guard.process_points(self.ground, timestamp_s=0., now_s=0.).stop)
        for t in (.05, .10, .15, .20):
            lost = guard.process([[0.]], timestamp_s=t, now_s=t)
            self.assertEqual(lost.status, "FAULT_INVALID_DEPTH")
            self.assertTrue(lost.latched)
        self.assertTrue(guard.process_points(self.ground, timestamp_s=.25, now_s=.25).latched)
