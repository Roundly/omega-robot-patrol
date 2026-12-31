"""Round-5 counterexamples, including the v7 synthetic acceptance scenes."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import importlib.util
import io
import json
import math
from pathlib import Path
import sys
import threading
import unittest
from unittest.mock import patch

from patrol_vn.contracts import (CaptureBundle, MapSnapshot, MotionState, MotionStatus,
                                 ObservationPose, Pose2D, PoseSample, RecheckRequest)
from patrol_vn.depth_guard import DepthGuard, native_intrinsics
from patrol_vn.geo import SE2
from patrol_vn.map_planner import GridMap, MapPlanner
from patrol_vn.mission_fsm import MissionFSM, RiverFence
from patrol_vn.vision_pipeline import (Detection, OpenAICompatibleVLMDetector,
                                       ReplayDetector, VisionPipeline)

try:
    import numpy as np
except ImportError:
    np = None


GROUND = [(2., y, 0.) for y in (-.4, 0., .4)]
BACKENDS = (False, True) if np is not None else (False,)


class DepthClockV7Tests(unittest.TestCase):
    def test_tracking_time_is_charged_before_publishing_history(self):
        for backend in BACKENDS:
            guard = DepthGuard(use_numpy=backend)
            guard.process_points(GROUND, timestamp_s=1., now_s=1.)
            history = guard._tracks
            associate = guard._lost
            with patch("patrol_vn.depth_guard.time.monotonic", return_value=2.) as clock:
                def slow_tracking(*args):
                    clock.return_value = 2.20
                    return associate(*args)

                with patch.object(guard, "_lost", slow_tracking):
                    d = guard.process_points(GROUND + [(1.5, 0., .30)],
                                             timestamp_s=1.1, now_s=1.2)
            self.assertEqual(d.status, "FAULT_STALE_DEPTH")
            self.assertEqual((guard._last_s, guard._watermark_s), (1., 1.))
            self.assertIs(guard._tracks, history)
            self.assertFalse(guard.process_points(GROUND, timestamp_s=1.25, now_s=1.25).stop)

    def test_commit_charges_entry_age_and_processing_to_the_same_lease(self):
        for backend in BACKENDS:
            for method, data in (("process", [[4.] * 64] * 48), ("process_points", GROUND)):
                with self.subTest(backend=backend, method=method):
                    guard = DepthGuard(use_numpy=backend)
                    ingest = getattr(guard, method)
                    self.assertFalse(ingest(data, timestamp_s=1., now_s=1.).stop)
                    with patch("patrol_vn.depth_guard.time.monotonic", side_effect=(2., 2.10)):
                        fault = ingest(data, timestamp_s=1.1, now_s=1.30)
                    self.assertEqual(fault.status, "FAULT_STALE_DEPTH")
                    self.assertEqual(guard._last_s, 1.)
                    self.assertEqual(guard.watchdog(1.2), fault)
                    with patch("patrol_vn.depth_guard.time.monotonic", side_effect=(2., 2.125)):
                        fresh = ingest(data, timestamp_s=1.25, now_s=1.375)
                    self.assertEqual(fresh.status, "CLEAR")

    @unittest.skipIf(np is None, "NumPy scalar clocks")
    def test_mixed_precision_age_watchdog_and_reset_watermark(self):
        base = np.float32(1_000_000.)
        for backend in BACKENDS:
            for method, data in (("process", [[4.] * 64] * 48), ("process_points", GROUND)):
                with self.subTest(backend=backend, method=method):
                    guard = DepthGuard(use_numpy=backend)
                    ingest = getattr(guard, method)
                    stale = ingest(data, timestamp_s=999999.72, now_s=base)
                    self.assertEqual(stale.status, "FAULT_STALE_DEPTH")
                    self.assertIsNone(guard._last_s)
                    self.assertFalse(ingest(data, timestamp_s=999999.72, now_s=999999.72).stop)
                    self.assertEqual(guard.watchdog(base).status, "FAULT_STALE_DEPTH")
                    guard.reset("manual", now_s=base)
                    self.assertIs(type(guard._reset_after_s), float)
                    self.assertTrue(ingest(data, timestamp_s=base, now_s=base).stop)
                    self.assertFalse(ingest(data, timestamp_s=1000000.01, now_s=1000000.01).stop)
                    self.assertEqual(ingest(data, timestamp_s=np.float32(1000000.0625),
                                            now_s=1000000.05).status, "FAULT_STALE_DEPTH")

    def test_watchdog_ticks_during_startup_and_recovery_do_not_starve_frames(self):
        # Synchronize the reader at the acquisition boundary so each simulated
        # 10 ms tick is guaranteed to occur inside a still-fresh acquisition.
        for backend in BACKENDS:
            guard = DepthGuard(use_numpy=backend)
            with ThreadPoolExecutor(1) as pool:
                for frame in range(30):
                    t = 1. + frame * .4
                    if frame:
                        self.assertEqual(guard.watchdog(t).status, "FAULT_STALE_DEPTH")
                    entered, release = threading.Event(), threading.Event()

                    def read():
                        entered.set()
                        if not release.wait(2):
                            raise TimeoutError
                        yield from GROUND

                    generation = guard._reset_generation
                    pending = pool.submit(guard.process_points, read(), timestamp_s=t, now_s=t)
                    try:
                        self.assertTrue(entered.wait(2))
                        for tick in range(1, 4):
                            self.assertEqual(guard.watchdog(t+tick*.01).status, "FAULT_STALE_DEPTH")
                    finally:
                        release.set()
                    self.assertEqual(pending.result().status, "CLEAR")
                    self.assertEqual(guard._reset_generation, generation)
                    self.assertEqual(guard._last_s, t)

    def test_repeated_expiry_does_not_admit_a_reset_or_blocked_read(self):
        for backend in BACKENDS:
            for reason in ("reset", "blocked", "watchdog"):
                guard = DepthGuard(use_numpy=backend)

                def read():
                    for tick in range(1, 4):
                        guard.watchdog(1.+tick*.01)
                    if reason == "reset":
                        guard.reset("manual")
                    if reason == "watchdog":
                        guard.watchdog(1.27)
                    yield from GROUND

                elapsed = .31 if reason == "blocked" else .03
                with patch("patrol_vn.depth_guard.time.monotonic", side_effect=(0., elapsed)):
                    result = guard.process_points(read(), timestamp_s=1., now_s=1.)
                self.assertEqual(result.status, "FAULT_STALE_DEPTH")
                self.assertIsNone(guard._last_s)
                self.assertEqual(guard._reset_generation, int(reason == "reset"))


class SurfaceV7Tests(unittest.TestCase):
    def test_height_anchor_survives_a_layer_boundary_and_a_shared_voxel(self):
        wall = [(.797, .025*j, .50+.045*k) for k in range(10) for j in range(-10, 11)]
        for backend in BACKENDS:
            for with_pose in (False, True):
                guard = DepthGuard(use_numpy=backend)
                for i in range(7):
                    pose = Pose2D(0., 0., math.radians(i))
                    transform = SE2.from_pose(pose).inverse()
                    # The first three tops share a voxel with the panel.
                    scene = wall + ([(.797, 0., .452-.001*i)] if i < 6 else [])
                    points = GROUND + [(*transform.apply((x, y)), z) for x, y, z in scene]
                    d = guard.process_points(points, timestamp_s=i/30, now_s=i/30,
                                             pose=pose if with_pose else None)
                    self.assertEqual(d.status, "STOP_BLIND_LATCHED" if i == 6 else "STOP_OBSTACLE")
                    if i < 6:
                        plate, = [h for h in guard._near if h.z < .49]
                        self.assertAlmostEqual(guard._tracks.z_anchor[plate], .452)
                        if i >= 4:
                            self.assertIn(plate, guard._tracks.descending)

    def test_merge_and_split_keep_the_moving_parents_history(self):
        for backend in BACKENDS:
            for with_pose in (False, True):
                for side in (-1, 1):
                    with self.subTest(backend=backend, pose=with_pose, side=side):
                        guard = DepthGuard(use_numpy=backend)
                        for i in range(7):
                            t = i/30
                            points = GROUND + [(.96, side*.57, .35)]
                            if i < 6:
                                points.append((.8951, side*(.66163-.02*i), .35))
                            if i == 4:
                                # Bridge the two components for one frame with
                                # actual neighbours inside the v8 link radius.
                                points += [(.905+.01*j, side*.58, .35) for j in range(6)]
                            d = guard.process_points(points, timestamp_s=t, now_s=t, speed_mps=.25,
                                                     pose=Pose2D(0., 0., 0.) if with_pose else None)
                            if i in (4, 5):
                                self.assertEqual(len(guard._tracks.approaches), i-3)
                                for tr in guard._tracks.approaches:
                                    self.assertTrue(tr.approaching)
                                    self.assertAlmostEqual(abs(tr.anchor.y), .66163)
                                    self.assertLessEqual(abs(tr.inner.y), .57)
                                    self.assertGreaterEqual(tr.inward_mps, .12)
                            self.assertEqual(d.status, "STOP_BLIND_LATCHED" if i == 6 else "CLEAR")

    def test_local_wall_support_with_an_unrelated_post(self):
        wall = [(.801, .025*i, .461+.02*j) for i in range(-8, 9) for j in range(20)]
        post = [(.65, .72, .4+.05*j) for j in range(6)]
        # A second fixture within the XY radius is disconnected in Z.
        wall.append((.70, .12, 1.25))
        for backend in BACKENDS:
            for with_pose in (False, True):
                guard = DepthGuard(use_numpy=backend)
                for i in range(2):
                    pose = Pose2D(0., 0., math.radians(i))
                    transform = SE2.from_pose(pose).inverse()
                    scene = wall + (post if i else [(.801, 0., .441)])
                    points = GROUND + [(*transform.apply((x, y)), z) for x, y, z in scene]
                    d = guard.process_points(points, timestamp_s=i/30, now_s=i/30,
                                             pose=pose if with_pose else None)
                    self.assertEqual(d.status, "STOP_OBSTACLE")


class MissionV7Tests(unittest.TestCase):
    stop = ObservationPose("P", "mall", 1., 2., 0., settle_time_s=0.)

    def test_delayed_terminal_failure_revokes_standstill(self):
        for state in ("ABORTED", "CANCELLED"):
            for verified in (False, True):
                for inspecting in (False, True):
                    with self.subTest(state=state, verified=verified, inspecting=inspecting):
                        mission = MissionFSM([self.stop])
                        goal = mission.start(1.).goal_id
                        self.assertTrue(mission.on_status(MotionStatus(goal, "SUCCEEDED", True, 1.)))
                        if inspecting:
                            self.assertTrue(mission.observe_pose(PoseSample(1., 1., 2., 0., 1)))
                        mission.watchdog(1.31, camera_s=1.31, localization_s=1.31, network_s=1.31)
                        failed = MotionStatus(goal, state, verified, 1.34)
                        self.assertFalse(mission.on_status(failed, received_at_s=1.30))
                        self.assertEqual(mission._active_status_watermark_s, 1.34)
                        self.assertEqual(mission._status_s, 1.)  # no heartbeat credit
                        self.assertEqual(mission.active_inhibits["CONTROLLER_FAULT"], state)
                        self.assertIsNone(mission._stopped_s)
                        self.assertIsNone(mission._settled_since)
                        self.assertIsNone(mission._inspection_s)
                        self.assertFalse(mission.complete_observation())
                        stale = MotionStatus(goal, "STOPPED", True, 1.32)
                        self.assertFalse(mission.on_status(stale, received_at_s=1.32))
                        self.assertEqual(mission.cancel_pending_goal_id, goal)
                        self.assertEqual([c.command_type for c in mission.drain_commands()], ["CANCEL"])

    def test_only_trusted_terminal_evidence_can_override_success(self):
        mission = MissionFSM([self.stop])
        goal = mission.start().goal_id
        self.assertTrue(mission.on_status(MotionStatus(goal, "SUCCEEDED", True, .2), received_at_s=.2))
        mission.watchdog(.4, camera_s=.4, localization_s=.4, network_s=.4)
        for invalid in (MotionStatus(goal + 1, "ABORTED", True, .3),
                        MotionStatus(goal, "ABORTED", True, .3, synthetic=False),
                        MotionStatus(goal, "CANCELLED", False, .19),
                        MotionStatus(goal, "CANCELLED", False, .36)):
            self.assertFalse(mission.on_status(invalid, received_at_s=.3))
            self.assertEqual(mission.state, MotionState.SETTLING)
            self.assertFalse(mission.active_inhibits)
        failure = MotionStatus(goal, "ABORTED", True, .2, reason="drive fault")
        self.assertFalse(mission.on_status(failure, received_at_s=.3))
        self.assertEqual(mission.active_inhibits["CONTROLLER_FAULT"], "drive fault")

    @unittest.skipUnless(importlib.util.find_spec("numpy"), "NumPy scalar receipt")
    def test_float32_river_receipt_cannot_advance_pose_past_violation(self):
        import numpy as np
        base = 1_000_000.
        target = ObservationPose("R", "river", 2., 0., 0.)
        mission = MissionFSM([target], river_fence=RiverFence((0., 0.), 0., 1.))
        start = PoseSample(base, 1.5, 0., 0., 1)
        mission.observe_pose(start, received_at_s=np.float32(base))
        self.assertIsNotNone(mission.start(base))
        # A 60 ms lead exceeds the 50 ms skew limit, which rounds to 62.5 ms in float32.
        future = PoseSample(base + .06, 2., 0., 0., 1)
        mission.observe_pose(future, received_at_s=np.float32(base))
        self.assertEqual(mission._latest_pose, start)
        self.assertEqual(mission.blockage_reason, "pose_future_timestamp")
        unsafe = PoseSample(base + .04, .1, 0., 0., 1)
        mission.observe_pose(unsafe, received_at_s=base + .04)
        self.assertIn("RIVER_GEOFENCE", mission.active_inhibits)

    @unittest.skipUnless(importlib.util.find_spec("numpy"), "NumPy scalar receipt")
    def test_float32_cancel_rejects_future_and_queued_standstill(self):
        import numpy as np
        base = 1_000_000.
        for clock, stamp in ((base, base + .06), (base + .01, base)):
            with self.subTest(clock=clock, stamp=stamp):
                mission = MissionFSM([self.stop])
                goal = mission.start(np.float32(base)).goal_id
                mission.replan(mapped=True, now_s=np.float32(base))
                mission.watchdog(clock, camera_s=clock, localization_s=clock, network_s=clock)
                stopped = MotionStatus(goal, "STOPPED", True, stamp)
                self.assertFalse(mission.on_status(stopped, received_at_s=np.float32(base)))
                self.assertEqual(mission.cancel_pending_goal_id, goal)
                self.assertEqual([c.command_type for c in mission.drain_commands()], ["CANCEL"])
                valid = MotionStatus(goal, "STOPPED", True, base + .04)
                self.assertTrue(mission.on_status(valid, received_at_s=base + .04))

    def test_expired_controller_and_independent_inhibits_are_both_latched(self):
        for fault in ("ack_timeout", "status_timeout", "goal_timeout"):
            for veto in ("CAMERA_STALE", "MAP_INVALIDATED"):
                with self.subTest(fault=fault, veto=veto):
                    mission = MissionFSM([self.stop], map_epoch=1, **{fault + "_s": .5})
                    goal = mission.start().goal_id
                    if fault != "ack_timeout":
                        self.assertTrue(mission.on_status(MotionStatus(goal, "ACK", False, 0.)))
                    if veto == "CAMERA_STALE":
                        mission.watchdog(.6, camera_s=0., localization_s=.6, network_s=.6)
                    else:
                        mission.invalidate_map(2, now_s=.6)
                    self.assertEqual(mission.state, MotionState.FAULT)
                    self.assertEqual(mission.active_inhibits["CONTROLLER_FAULT"], fault)
                    self.assertIn(veto, mission.active_inhibits)
                    self.assertFalse(mission.clear_inhibit("CONTROLLER_FAULT"))
                    self.assertEqual([c.command_type for c in mission.drain_commands()], ["CANCEL"])


class VisionV7Tests(unittest.TestCase):
    frame = CaptureBundle("c", 0., "river", "P", 0, "shot.png", None, Pose2D(0, 0, 0),
                          1, 1, "v1", True, .6, intrinsics=native_intrinsics(64, 48))

    @patch("pathlib.Path.read_bytes", return_value=b"png")
    @patch("patrol_vn.vision_pipeline.urlopen")
    def test_partial_vlm_replay_preserves_emergency_and_blocks_clearance(self, post, read_image):
        goal = ObservationPose("P", "river", 0., 0., 0.)
        request = RecheckRequest("req", "parent", "river", 1, goal, (2., 0.), "包裹占道")
        frame = replace(self.frame, mission_mode="RECHECK", parent_event_id="parent",
                        recheck_request_id="req")
        urgent = dict(category="落水", sub_category=None, bbox_xyxy_norm=[.4, .4, .6, .6],
                      confidence=.9, evidence_text="", needs_closeup=False)
        content = json.dumps({"detections": [urgent, None, {"category": "包裹占道"}]})
        wire = json.dumps({"choices": [{"message": {"content": content}}]}).encode()
        post.side_effect = lambda *args, **kwargs: io.BytesIO(wire)
        live = OpenAICompatibleVLMDetector("https://example.invalid", "test")
        replay = ReplayDetector({"c": live.detect(frame)})
        batch = replay.detect(frame)
        self.assertTrue(batch.incomplete)
        self.assertEqual(batch.dropped_count, 2)
        with ThreadPoolExecutor(max_workers=1) as executor:
            for detector in (live, replay):
                for threaded in (False, True):
                    with self.subTest(detector=type(detector).__name__, threaded=threaded):
                        alerts = []
                        pipe = VisionPipeline(detector, on_urgent=alerts.append)
                        kwargs = dict(recheck=request, target_visible=True)
                        if threaded:
                            result = pipe.submit(executor, frame, **kwargs).result()
                        else:
                            result = pipe.process(frame, **kwargs)
                        alert, = result.events
                        self.assertEqual(alerts, [alert])
                        self.assertTrue(alert.urgent)
                        self.assertEqual(alert.category, "落水")
                        check = result.recheck_result
                        self.assertEqual((check.outcome, check.reason),
                                         ("unobservable", "incomplete_detector_response"))

    def test_replay_preserves_incomplete_flag_without_drop_count(self):
        class TruncatedRows(list):
            incomplete = True

        replay = ReplayDetector({"c": TruncatedRows([{"category": "落水"}])})
        batch = replay.detect(self.frame)
        self.assertEqual(batch, (Detection("落水"),))
        self.assertTrue(batch.incomplete)
        self.assertEqual(batch.dropped_count, 0)

    def test_malformed_optional_depth_cannot_suppress_rgb_alert(self):
        def failed_rows():
            yield [2.] * 64
            raise OSError("depth stream disconnected")

        detector = ReplayDetector({"c": [Detection("包裹占道"), Detection("落水")]})
        with ThreadPoolExecutor(max_workers=1) as executor:
            for make_depth in (lambda: [None] * 48, failed_rows):
                for threaded in (False, True):
                    with self.subTest(depth=make_depth.__name__, threaded=threaded):
                        alerts = []
                        pipe = VisionPipeline(detector, on_urgent=alerts.append,
                                              corridor_polygon=((0, -1), (4, -1), (4, 1), (0, 1)))
                        if threaded:
                            pending = pipe.submit(executor, self.frame, depth_m=make_depth())
                            self.assertIsNotNone(pending.depth_m)
                            result = pending.result()
                        else:
                            result = pipe.process(self.frame, depth_m=make_depth())
                        urgent, parcel = result.events
                        self.assertEqual(alerts, [urgent])
                        self.assertTrue(urgent.urgent)
                        self.assertEqual(urgent.category, "落水")
                        self.assertEqual((parcel.category, parcel.loc_status),
                                         ("包裹占道", "pending_review"))
                        self.assertIsNone(parcel.target_xy_m)

    def test_invalid_depth_does_not_enable_nominal_ground_fallback(self):
        frame = replace(self.frame, scene="mall")
        pipe = VisionPipeline(ReplayDetector({"c": [Detection("地面积水", (.4, .55, .6, .75))]}))
        with ThreadPoolExecutor(max_workers=1) as executor:
            event, = pipe.submit(executor, frame, depth_m=[None] * 48).result().events
            self.assertEqual(event.loc_status, "pending_review")
            self.assertEqual(event.review_reason, "unreliable_local_ground_plane")


class PlannerV7Tests(unittest.TestCase):
    def test_large_origin_float32_five_mm_overlap(self):
        # The wall starts at 500002.055. A centre at 500001.5 is 555 mm away.
        # Prematurely rounding the origin to float32 increases that to 562.5 mm.
        meta = MapSnapshot(1, 0., .1, 40, 40, (500000.055, 0., 0.), scene="mall")
        planner = MapPlanner(GridMap(meta, {(20, 20)}), radius_m=.56)
        for scalar in ((float, np.float32) if np is not None else (float,)):
            with self.subTest(scalar=scalar):
                a, b, c = [(scalar(500001.5), scalar(y)) for y in (1., 2.05, 3.)]
                self.assertTrue(planner.swept_clear([a]))
                self.assertTrue(planner.swept_clear([c]))
                self.assertFalse(planner.swept_clear([b]))
                self.assertFalse(planner.swept_clear([a, c]))
                self.assertFalse(planner.swept_clear([c, a]))
                self.assertEqual(planner.plan(a, b).code, "GOAL_BLOCKED")
                self.assertEqual(planner.plan(b, c).code, "START_BLOCKED")
                safe = [(scalar(500001.46875), y) for _, y in (a, c)]
                self.assertTrue(planner.swept_clear(safe))
                if np is not None:
                    self.assertFalse(planner.swept_clear(np.array([a, c], dtype=scalar)))
                    self.assertTrue(planner.swept_clear(np.array(safe, dtype=scalar)))


@unittest.skipUnless(importlib.util.find_spec("mujoco") and importlib.util.find_spec("numpy"),
                     "optional MuJoCo and NumPy")
class V7SimulatorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root = Path(__file__).resolve().parents[1]
        with patch.object(sys, "path", [str(root), *sys.path]):
            from scripts import verify_mujoco_acceptance
        cls.sim = verify_mujoco_acceptance

    def test_acceptance_includes_both_closure_suites(self):
        self.assertTrue({"test_v6_closure", "test_v7_closure"} <= set(self.sim.CLOSURE_MODULES))

    def test_exterior_merge_preserves_inward_motion_until_last_pixel(self):
        # Include a longer merge and a merge lasting through the final pixel.
        for angle, x in ((-45, 1.090), (-52, 1.090), (45, 1.090), (-45, 1.085), (45, 1.088)):
            with self.subTest(angle=angle, exterior_x=x):
                report = self.sim.v7_merged_crossing(angle, x)
                side = -1 if angle < 0 else 1
                self.assertEqual(report["exterior_center_m"], (x, side*.610, .175))
                self.assertEqual(report["last_return"]["pixels"], 1)
                self.assertEqual(report["first_stop_s"], report["disappeared_s"])
                self.assertEqual(report["statuses"], {"with_pose": "STOP_BLIND_LATCHED",
                                                      "without_pose": "STOP_BLIND_LATCHED"})
                self.assertEqual((report["contacts"], report["wheel_contacts"]), (0, 0))
                self.assertGreater(report["unbraked_control_wheel_contacts"], 0)

    def test_slow_descent_latches_before_panel_recedes(self):
        report = self.sim.v7_slow_descent()
        self.assertEqual(report["vz_mps"], -.030)
        self.assertGreater(report["panel_speed_mps"], 0.)
        self.assertEqual(report["disappeared_s"], 6/30)
        tops = report["visible_tops_m"]
        self.assertAlmostEqual(tops[0]-tops[-1], .005, delta=1e-6)
        self.assertEqual(report["statuses"], {
            prefix+mode: "STOP_BLIND_LATCHED"
            for prefix in ("", "scalar_") for mode in ("with_pose", "without_pose")
        })
        self.assertEqual((report["contacts"], report["wheel_contacts"]), (0, 0))
        self.assertGreater(report["unbraked_control_wheel_contacts"], 0)

    def test_static_wall_with_separate_post(self):
        report = self.sim.v7_wall_post()
        self.assertEqual(report["post_center_m"], (.65, .72, .40))
        self.assertEqual((report["height_m"], report["distance_m"]), (1.60, 1.))
        self.assertEqual(report["false_blind_latches"], 0)
        for mode in ("with_pose", "without_pose"):
            statuses = report["statuses"][mode]
            self.assertEqual(sum(statuses.values()), 91)
            self.assertGreater(statuses["STOP_OBSTACLE"], 0)
