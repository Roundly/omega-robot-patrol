"""Round-4 regressions for depth, goal supervision and recheck evidence."""
from array import array
from concurrent.futures import ThreadPoolExecutor
import importlib.util
import io
import json
import math
from pathlib import Path
import sys
import threading
import unittest
from unittest.mock import patch

from patrol_vn.contracts import (CaptureBundle, MotionState, MotionStatus, ObservationPose,
                                 Pose2D, PoseSample, RecheckRequest)
from patrol_vn.depth_guard import DepthGuard, native_intrinsics
from patrol_vn.geo import SE2, chest_d435
from patrol_vn.mission_fsm import MissionFSM, RiverFence
from patrol_vn.vision_pipeline import Detection, OpenAICompatibleVLMDetector, VisionPipeline


GROUND = [(2., y, 0.) for y in (-.4, 0., .4)]
BACKENDS = (False, True) if importlib.util.find_spec("numpy") else (False,)


class AcquisitionV6Tests(unittest.TestCase):
    def test_acquisition_timeout_cannot_renew_lease(self):
        for backend in BACKENDS:
            guard = DepthGuard(use_numpy=backend)
            guard.process_points(GROUND, timestamp_s=1., now_s=1.)
            with patch("patrol_vn.depth_guard.time.monotonic", side_effect=(0., .32)):
                result = guard.process_points(GROUND, timestamp_s=1.1, now_s=1.1)
            self.assertEqual(result.status, "FAULT_STALE_DEPTH")
            self.assertEqual(guard.watchdog(1.12), result)
            self.assertEqual(guard._last_s, 1.)

    def test_inflight_frame_cannot_replace_watchdog_reset_or_newer_commit(self):
        for backend in BACKENDS:
            for action in ("watchdog", "reset", "reset_without_time", "commit"):
                with self.subTest(numpy=backend, action=action):
                    guard = DepthGuard(use_numpy=backend)
                    guard.process_points(GROUND, timestamp_s=1., now_s=1.)
                    entered, release = threading.Event(), threading.Event()

                    def stalled():
                        entered.set()
                        if not release.wait(3):
                            raise TimeoutError("acquisition held the guard lock")
                        yield from GROUND

                    with ThreadPoolExecutor(max_workers=1) as pool:
                        future = pool.submit(guard.process_points, stalled(),
                                             timestamp_s=1.1, now_s=1.1)
                        try:
                            self.assertTrue(entered.wait(2))
                            if action == "watchdog":
                                self.assertEqual(guard.watchdog(1.26).status, "FAULT_STALE_DEPTH")
                            elif action == "commit":
                                guard.process_points(GROUND, timestamp_s=1.2, now_s=1.2)
                            else:
                                guard.reset("manual", now_s=1.15 if action == "reset" else None)
                            state = (guard._last_s, guard._watermark_s, guard._reset_after_s,
                                     guard._last, guard._generation)
                        finally:
                            release.set()
                        self.assertEqual(future.result().status, "FAULT_STALE_DEPTH")
                    self.assertEqual((guard._last_s, guard._watermark_s, guard._reset_after_s,
                                      guard._last, guard._generation), state)
                    if action == "reset":
                        self.assertEqual(guard.process_points(GROUND, timestamp_s=1.15,
                                                              now_s=1.15).status, "FAULT_STALE_DEPTH")
                    self.assertFalse(guard.process_points(GROUND, timestamp_s=1.3, now_s=1.3).stop)


class LateralV6Tests(unittest.TestCase):
    def test_inward_motion_beside_nearer_stationary_cluster(self):
        for backend in BACKENDS:
            for side in (-1, 1):
                for with_pose in (False, True):
                    with self.subTest(numpy=backend, side=side, pose=with_pose):
                        guard = DepthGuard(use_numpy=backend)
                        # A stationary dwell must not dilute the later approach.
                        for frame in range(-30, 6):
                            t = (frame+30)/30
                            points = GROUND + [(1.105-.25*frame/30, side*y, .35)
                                               for y in (.57, .585, .60)]
                            if frame < 5:
                                points.append((.8951 + (4-frame)*.25/30,
                                               side*(.56163 + (4-max(frame, 0))*.70/30), .35))
                            d = guard.process_points(points, timestamp_s=t, now_s=t, speed_mps=.25,
                                                     pose=Pose2D(.25*t, 0., 0.) if with_pose else None)
                            self.assertEqual(d.status, "STOP_BLIND_LATCHED" if frame == 5 else "CLEAR")

    def test_yaw_can_hide_inward_motion_in_base_coordinates(self):
        for backend in BACKENDS:
            guard = DepthGuard(use_numpy=backend)
            for k in range(5):
                pose = Pose2D(0., 0., math.radians(-1.5*k))
                xy = SE2.from_pose(pose).inverse().apply((.951, .61-.70*k/30))
                points = GROUND + ([(*xy, .35)] if k < 4 else [])
                decision = guard.process_points(points, timestamp_s=k/30, now_s=k/30, pose=pose)
                self.assertEqual(decision.status, "CLEAR" if k < 4 else "STOP_BLIND_LATCHED")

    def test_jitter_slow_drift_and_single_jump_do_not_predict_a_crossing(self):
        for backend in BACKENDS:
            for samples, dt in (((.579, .575, .570), 1/30), ((.61, .575), 1/30),
                                ((.60, .585, .57), .20)):
                guard = DepthGuard(use_numpy=backend)
                for i in range(len(samples) + 1):
                    t = i * dt
                    points = GROUND + ([] if i == len(samples) else [(.91, samples[i], .35)])
                    self.assertFalse(guard.process_points(points, timestamp_s=t, now_s=t,
                                                          speed_mps=.25).stop)


class TurningV6Tests(unittest.TestCase):
    def check_turn(self, wall, lower, expected, *, speed=0., travel=0.):
        for vectorized in BACKENDS:
            for with_pose in (False, True):
                with self.subTest(numpy=vectorized, with_pose=with_pose, lower=lower):
                    guard = DepthGuard(use_numpy=vectorized)
                    for frame, point in enumerate([*lower, None]):
                        pose = Pose2D(travel*frame, 0., math.radians(frame))
                        transform = SE2.from_pose(pose).inverse()
                        scene = wall + ([point] if point is not None else [])
                        points = GROUND + [(*transform.apply((x, y)), z) for x, y, z in scene]
                        decision = guard.process_points(points, timestamp_s=frame/30, now_s=frame/30,
                                                        pose=pose if with_pose else None,
                                                        speed_mps=speed)
                        self.assertEqual(decision.status, expected if point is None else "STOP_OBSTACLE")

    def test_falling_plate_below_contiguous_wall_is_not_a_rotating_wall(self):
        wall = [(.801, y*.035, .45 + .02*i) for y in range(-8, 9) for i in range(21)]
        for step in (.003, .0015):
            lower = [(.801, 0., .441 + step*i) for i in (2, 1, 0)]
            self.check_turn(wall, lower, "STOP_BLIND_LATCHED")

    def test_only_local_continuous_wall_support_on_pure_rotation(self):
        def face(offset, gap, levels):
            return [(.801, offset + i*.025, .441 + gap + j*.02)
                    for i in range(9) for j in range(levels)]

        low = [(.801, 0., .441)]
        wall = face(0., .02, 20)
        self.check_turn(wall, low, "STOP_OBSTACLE")
        self.check_turn(wall, low, "STOP_BLIND_LATCHED", speed=.01)
        self.check_turn(wall, low, "STOP_BLIND_LATCHED", travel=.002)
        for disconnected in (face(.12, .02, 20), face(0., .09, 20), face(0., .02, 6),
                             [(.801, -.049, z) for z in (.50, .56)] +
                             [(.801, .049, z) for z in (.62, .68, .76)]):
            self.check_turn(disconnected, low, "STOP_BLIND_LATCHED")

    def test_old_bottom_point_rotating_above_last_rows_still_needs_support(self):
        upper = [(.801, i*.035, z) for i in range(3, 13) for z in (.59, .68)]
        self.check_turn(upper, [(.801, .30, .454)], "STOP_BLIND_LATCHED")


@unittest.skipUnless(importlib.util.find_spec("mujoco") and importlib.util.find_spec("numpy"),
                     "optional MuJoCo and NumPy")
class V6SimulatorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root = Path(__file__).resolve().parents[1]
        with patch.object(sys, "path", [str(root), *sys.path]):
            from scripts import verify_mujoco_acceptance

        cls.sim = verify_mujoco_acceptance

    def assert_latched_without_contact(self, report):
        self.assertEqual(report["statuses"], {"with_pose": "STOP_BLIND_LATCHED",
                                              "without_pose": "STOP_BLIND_LATCHED"})
        self.assertEqual(report["wheel_contacts"], 0)
        self.assertEqual(report["contacts"], 0)

    def test_exterior_neighbors_cannot_mask_an_inward_crossing(self):
        for angle in (-52, -45, 45):
            for exterior in ("cube", "floor"):
                with self.subTest(degrees=angle, exterior=exterior):
                    report = self.sim.v6_masked_crossing(angle, exterior)
                    self.assert_latched_without_contact(report)
                    self.assertGreater(report["unbraked_control_wheel_contacts"], 0)
                    self.assertEqual(report["first_stop_s"], report["disappeared_s"])
                    self.assertAlmostEqual(abs(report["last_return"]["y_m"]), .56163, delta=5e-5)

    def test_detached_strip_and_descending_plate_during_yaw(self):
        for downward in (False, True):
            with self.subTest(downward=downward):
                report = self.sim.v6_turning_loss(downward)
                self.assert_latched_without_contact(report)
                self.assertEqual(report["disappeared_s"], (3 if downward else 1)/30)

    def test_separate_box_at_same_height_cannot_replace_clipped_return(self):
        world = self.sim.World(oblique_deg=0, slider_size=(.02, .02, .25),
                               upper_box=(.76, .33, .25), upper_size=(.04, .06, .25))
        guards = [DepthGuard(intrinsics=world.intr) for _ in range(2)]
        for frame in (0, 1):
            world.data.mocap_pos[0] = (.725-.02*frame, .21, .25)
            yaw = math.radians(frame)
            world.place(0., yaw=yaw)
            depth = world.depth()
            for guard, pose in zip(guards, (None, Pose2D(0., 0., yaw))):
                d = guard.process(depth, timestamp_s=frame/30, now_s=frame/30, pose=pose)
                self.assertEqual(d.status, "STOP_OBSTACLE" if frame == 0 else "STOP_BLIND_LATCHED")

    def test_straight_motion_past_stationary_exterior_box(self):
        report = self.sim.v6_static_exterior()
        self.assertCountEqual(report["pose_modes"], ("with_pose", "without_pose"))
        self.assertEqual(report["false_blind_latches"], 0)
        self.assertGreater(report["visible_frames"], 0)
        self.assertLess(report["visible_frames"], report["frames"])


class MissionV6Tests(unittest.TestCase):
    stop = ObservationPose("P1", "mall", 1., 2., 0., settle_time_s=0.)

    def test_motion_revokes_active_standstill_before_completion(self):
        for inspecting in (False, True):
            for state, verified in (("MOVING", True), ("STOPPED", False),
                                    ("ACK", False), ("SUCCEEDED", False)):
                for receipt in (1.30, 1.31):
                    with self.subTest(inspecting=inspecting, state=state, receipt=receipt):
                        mission = MissionFSM([self.stop])
                        goal = mission.start(1.).goal_id
                        self.assertTrue(mission.on_status(MotionStatus(goal, "SUCCEEDED", True, 1.)))
                        if inspecting:
                            self.assertTrue(mission.observe_pose(PoseSample(1., 1., 2., 0., 1)))
                        self.assertTrue(mission.watchdog(1.31, camera_s=1.31,
                                                         localization_s=1.31, network_s=1.31))
                        motion = MotionStatus(goal, state, verified, 1.34)
                        self.assertEqual(mission.on_status(motion, received_at_s=receipt),
                                         receipt == 1.31)
                        self.assertEqual(mission.state, MotionState.MOVING)
                        self.assertIsNone(mission._stopped_s)
                        self.assertIsNone(mission._settled_since)
                        self.assertIsNone(mission._inspection_s)
                        self.assertFalse(mission.complete_observation())
                        older = MotionStatus(goal, "SUCCEEDED", True, 1.32)
                        self.assertFalse(mission.on_status(older, received_at_s=1.32))
                        mission.replan(mapped=True, now_s=1.32)
                        stale = MotionStatus(goal, "STOPPED", True, 1.33)
                        self.assertFalse(mission.on_status(stale, received_at_s=1.33))
                        self.assertEqual([c.command_type for c in mission.drain_commands()], ["CANCEL"])
                        fresh = MotionStatus(goal, "STOPPED", True, 1.35)
                        self.assertTrue(mission.on_status(fresh, received_at_s=1.35))
                        self.assertEqual(mission.active_goal_id, goal + 1)

    def test_queued_active_motion_cannot_refresh_heartbeat_or_spoof_motion(self):
        mission = MissionFSM([self.stop], status_timeout_s=.5)
        goal = mission.start(1.).goal_id
        self.assertTrue(mission.on_status(MotionStatus(goal, "SUCCEEDED", True, 1.)))
        self.assertTrue(mission.observe_pose(PoseSample(1., 1., 2., 0., 1)))
        self.assertTrue(mission.watchdog(1.31, camera_s=1.31, localization_s=1.31, network_s=1.31))
        for bad in (MotionStatus(goal, "MOVING", False, 1.35, synthetic=False),
                    MotionStatus(goal + 1, "MOVING", False, 1.35),
                    MotionStatus(goal, "MOVING", False, 1.36)):
            self.assertFalse(mission.on_status(bad, received_at_s=1.30))
            self.assertEqual(mission.state, MotionState.INSPECTING)
        self.assertFalse(mission.on_status(MotionStatus(goal, "MOVING", False, 1.34),
                                           received_at_s=1.30))
        self.assertEqual(mission.state, MotionState.MOVING)
        self.assertFalse(mission.watchdog(1.51, camera_s=1.51, localization_s=1.51, network_s=1.51))
        self.assertEqual(mission.blockage_reason, "status_timeout")

    def test_inhibit_preserves_controller_deadlines(self):
        for fault in ("ack_timeout", "status_timeout", "goal_timeout"):
            with self.subTest(fault=fault):
                mission = MissionFSM([self.stop], **{fault + "_s": .5})
                goal = mission.start().goal_id
                if fault != "ack_timeout":
                    self.assertTrue(mission.on_status(MotionStatus(goal, "ACK", False, 0.)))
                mission.inhibit("blind", now_s=.6, source="DEPTH_BLIND")
                self.assertEqual(mission.state, MotionState.FAULT)
                self.assertEqual(mission.active_inhibits["CONTROLLER_FAULT"], fault)
                self.assertTrue(mission.clear_inhibit("DEPTH_BLIND"))
                self.assertTrue(mission.on_status(MotionStatus(goal, "STOPPED", True, .6)))
                self.assertIsNone(mission.resume())
                self.assertEqual([c.command_type for c in mission.drain_commands()], ["CANCEL"])

    def test_queued_future_pose_cannot_mask_river_violation(self):
        target = ObservationPose("R", "river", 2., 0., 0.)
        mission = MissionFSM([target], river_fence=RiverFence((0., 0.), 0., 1.))
        start = PoseSample(10., 1.5, 0., 0., 1)
        mission.observe_pose(start, received_at_s=10.)
        self.assertIsNotNone(mission.start(10.))
        self.assertTrue(mission.watchdog(10.12, camera_s=10.12, localization_s=10.12, network_s=10.12))
        self.assertFalse(mission.observe_pose(PoseSample(10.12, 2., 0., 0., 1), received_at_s=10.01))
        self.assertEqual((mission.state, mission.blockage_reason),
                         (MotionState.FAULT, "pose_future_timestamp"))
        self.assertEqual(mission._latest_pose, start)
        self.assertFalse(mission.observe_pose(PoseSample(10.10, .1, 0., 0., 1), received_at_s=10.12))
        self.assertIn("RIVER_GEOFENCE", mission.active_inhibits)


class VisionClosureTests(unittest.TestCase):
    @staticmethod
    def recheck(scene, category, width=640):
        goal = ObservationPose("P", scene, 0, 0, 0, settle_xy_m=0)
        target = chest_d435().apply((0., 0., 2.))[:2]
        request = RecheckRequest("req", "parent", scene, 1, goal, target, category)
        frame = CaptureBundle("c", 0, scene, "P", 0, "shot.png", None, Pose2D(0, 0, 0),
                              1, 1, "v1", True, .6, mission_mode="RECHECK",
                              parent_event_id="parent", recheck_request_id="req",
                              intrinsics=native_intrinsics(width, width * 3 // 4))
        return frame, request

    def test_float32_mirrored_one_pixel_boundary(self):
        for width in (320, 424, 480, 640, 848, 960, 1024, 1280, 1920):
            frame, request = self.recheck("mall", "设施外观异常", width)
            wall = [[3.5] * width] * frame.intrinsics.height
            for side in (-1, 1):
                for gap, expected in ((1, ("unobservable", "target_bearing_occupied")),
                                      (2, ("cleared", "visible_target_area_clear"))):
                    with self.subTest(width=width, side=side, gap=gap):
                        near = .5 + side * gap / width
                        left, right = sorted((near, near + side * .05))
                        box = array("f", [left, .4, right, .6])
                        result = VisionPipeline().process(
                            frame, [Detection(request.expected_category, box)], depth_m=wall,
                            recheck=request, target_visible=True,
                        ).recheck_result
                        self.assertEqual((result.outcome, result.reason), expected)

    @patch("pathlib.Path.read_bytes", return_value=b"png")
    @patch("patrol_vn.vision_pipeline.urlopen")
    def test_partial_emergency_response_preserved_in_rechecks(self, post, read_image):
        frame, request = self.recheck("river", "包裹占道")
        parcel = dict(category="包裹占道", sub_category=None, bbox_xyxy_norm=[.4, .4, .6, .6],
                      confidence=.9, evidence_text="", needs_closeup=False)
        urgent = dict(parcel, category="落水")
        malformed = dict(parcel, confidence=None)
        detector = OpenAICompatibleVLMDetector("https://example.invalid", "demo")
        alerts = []
        pipe = VisionPipeline(detector, on_urgent=alerts.append,
                              corridor_polygon=((0, -1), (4, -1), (4, 1), (0, 1)))
        kwargs = dict(recheck=request, target_visible=True, depth_m=[[2.] * 640] * 480)
        blocked = ("unobservable", "incomplete_detector_response")
        with ThreadPoolExecutor(max_workers=1) as executor:
            for rows, dropped, expected in (
                ([urgent, malformed], 1, blocked),
                ([None, malformed, urgent], 2, blocked),
                ([urgent, malformed, parcel], 1, ("still_abnormal", "target_detected")),
                ([urgent], 0, ("cleared", "visible_target_area_clear")),
            ):
                content = json.dumps({"detections": rows})
                wire = json.dumps({"choices": [{"message": {"content": content}}]}).encode()
                post.side_effect = lambda *args, **kwargs: io.BytesIO(wire)
                batch = detector.detect(frame)
                self.assertIsInstance(batch, tuple)
                self.assertEqual(batch.dropped_count, dropped)
                self.assertIs(batch.incomplete, dropped > 0)
                for path in ("explicit", "sync", "async"):
                    with self.subTest(path=path, dropped=dropped, expected=expected):
                        alerts.clear()
                        if path == "async":
                            result = pipe.submit(executor, frame, **kwargs).result()
                        else:
                            result = pipe.process(frame, batch if path == "explicit" else None, **kwargs)
                        alert, = result.events
                        self.assertEqual(alerts, [alert])
                        self.assertTrue(alert.urgent)
                        self.assertEqual(alert.category, "落水")
                        check = result.recheck_result
                        self.assertEqual((check.outcome, check.reason), expected)
