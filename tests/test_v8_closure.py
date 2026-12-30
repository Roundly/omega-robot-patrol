"""Round-6 counterexamples and v8 CPU acceptance fixtures."""
from concurrent.futures import ThreadPoolExecutor
from ctypes import c_float
from dataclasses import replace
from fractions import Fraction
import importlib.util
import math
from pathlib import Path
import sys
import tempfile
import threading
import unittest
from unittest.mock import Mock, patch

from patrol_vn.contracts import (CaptureBundle, MapSnapshot, MotionState, MotionStatus,
                                 ObservationPose, PatrolEvent, Pose2D, PoseSample, RecheckRequest)
from patrol_vn.depth_guard import DepthGuard, native_intrinsics
from patrol_vn.event_store import Conflict, EventStore
from patrol_vn.geo import SE2
from patrol_vn.map_planner import GridMap, MapPlanner
from patrol_vn.mission_fsm import MissionFSM
from patrol_vn.vision_pipeline import Detection, ReplayDetector, VisionPipeline

try:
    import numpy as np
except ImportError:
    np = None


GROUND = [(2., y, 0.) for y in (-.4, 0., .4)]
BACKENDS = (False, True) if np is not None else (False,)


class GuardClockV8Tests(unittest.TestCase):
    def test_untimed_reset_absorbs_live_and_stale_watchdog_times(self):
        for backend in BACKENDS:
            for tick in (1.20, 1.30):
                guard = DepthGuard(use_numpy=backend)
                guard.process_points(GROUND, timestamp_s=1., now_s=1.)
                guard.watchdog(tick)
                guard.reset("manual")
                guard.reset("manual", now_s=1.05)
                self.assertEqual(guard._reset_after_s, tick)
                for stamp in (tick - .01, tick):
                    result = guard.process_points(GROUND, timestamp_s=stamp, now_s=tick)
                    self.assertEqual(result.status, "FAULT_STALE_DEPTH")
                    self.assertIsNone(guard._last_s)
                self.assertFalse(guard.process_points(
                    GROUND, timestamp_s=tick+.01, now_s=tick+.01).stop)

    def test_association_is_unlocked_and_cannot_publish_against_replaced_history(self):
        for backend in BACKENDS:
            for action in ("watchdog", "reset", "commit"):
                with self.subTest(backend=backend, action=action), ThreadPoolExecutor(2) as pool:
                    guard = DepthGuard(use_numpy=backend)
                    guard.process_points(GROUND, timestamp_s=1., now_s=1.)
                    entered, release = threading.Event(), threading.Event()
                    associate = guard._lost

                    def stalled(*args):
                        entered.set()
                        if not release.wait(2):
                            raise TimeoutError
                        return associate(*args)

                    with patch.object(guard, "_lost", stalled):
                        pending = pool.submit(guard.process_points, GROUND, timestamp_s=1.2, now_s=1.2)
                        self.assertTrue(entered.wait(2))
                    try:
                        if action == "watchdog":
                            result = pool.submit(guard.watchdog, 1.26).result(timeout=.5)
                            self.assertEqual(result.status, "FAULT_STALE_DEPTH")
                        elif action == "reset":
                            pool.submit(guard.reset, "manual").result(timeout=.5)
                        else:
                            # An intervening *earlier* frame added a near obstacle.
                            # The waiting frame never associated against that track.
                            frame = GROUND + [(1.5, 0., .3)]
                            result = pool.submit(guard.process_points, frame, timestamp_s=1.1,
                                                 now_s=1.1).result(timeout=.5)
                            self.assertFalse(result.stop)
                            self.assertTrue(guard._near)
                        before = guard._tracks, guard._last, guard._last_s
                    finally:
                        release.set()
                    if action == "commit":
                        # The newer frame must be re-associated against the
                        # intervening obstacle and latch its disappearance.
                        self.assertEqual(pending.result().status, "STOP_BLIND_LATCHED")
                        self.assertEqual(guard._last_s, 1.2)
                        self.assertTrue(guard.process_points(
                            GROUND, timestamp_s=1.21, now_s=1.21).latched)
                    else:
                        self.assertEqual(pending.result().status, "FAULT_STALE_DEPTH")
                        self.assertIs(guard._tracks, before[0])
                        self.assertEqual((guard._last, guard._last_s), before[1:])


class GuardGeometryV8Tests(unittest.TestCase):
    def test_diagonal_crossing_keeps_two_steps_before_loss(self):
        for backend in BACKENDS:
            for odometry in (False, True):
                guard = DepthGuard(use_numpy=backend)
                for i in range(4):
                    point = (1.14-.055*i, .659-.025*i, .35)
                    cloud = GROUND + ([point] if i < 3 else [])
                    pose = Pose2D(.25*i/30, 0., 0.) if odometry else None
                    d = guard.process_points(cloud, timestamp_s=i/30, now_s=i/30,
                                             pose=pose, speed_mps=.25)
                    self.assertEqual(d.latched, i == 3)

    def test_metric_links_and_zero_step_merge_provenance(self):
        for backend in BACKENDS:
            for side in (-1, 1):
                for gap in (.015, .0151, .020, .0226):
                    guard = DepthGuard(use_numpy=backend)
                    points = [(.90, side*.6, .35), (.90+gap, side*.6, .35)]
                    guard.process_points(GROUND+points, timestamp_s=0., now_s=0.)
                    self.assertEqual(len(guard._tracks.approaches), 1 if gap <= .015 else 2)
                guard = DepthGuard(use_numpy=backend)
                ends = [(.90, side*.63, .35), (.94, side*.57, .35)]
                bridge = [(.90+.008*i, side*(.63-.012*i), .35) for i in range(1, 5)]
                for i, points in enumerate((ends, ends+bridge, ends+bridge, ends)):
                    t = i/30
                    guard.process_points(GROUND+points, timestamp_s=t, now_s=t, pose=Pose2D(0, 0, 0))
                    tracks = guard._tracks.approaches
                    self.assertEqual(len(tracks), 1 if i in (1, 2) else 2)
                    for tr in tracks:
                        self.assertEqual(tr.inward_steps, 0)
                        if i:
                            self.assertAlmostEqual(abs(tr.anchor.y), .63)
                            self.assertAlmostEqual(abs(tr.inner.y), .57)

    def test_pure_rotation_does_not_create_inward_steps_but_translation_does(self):
        for backend in BACKENDS:
            for odometry in (False, True):
                for moving in (False, True):
                    guard = DepthGuard(use_numpy=backend)
                    for i in range(6):
                        pose = Pose2D(0., 0., 0. if moving else math.radians(i))
                        point = SE2.from_pose(pose).inverse().apply((.92, .65 - (.02*i if moving else 0.)))
                        points = GROUND + ([(*point, .35)] if i < 5 else [])
                        d = guard.process_points(points, timestamp_s=i/30, now_s=i/30,
                                                 pose=pose if odometry else None)
                        self.assertEqual(d.latched, moving and i == 5)
                        if not moving and i < 5:
                            self.assertEqual(guard._tracks.approaches[0].inward_steps, 0)

    def test_connected_wall_requires_every_vertical_gap_to_be_at_most_25mm(self):
        for backend in BACKENDS:
            for odometry in (False, True):
                for gap, spacing in ((.025, .025), (.0251, .02), (.059, .02), (.04, .05), (.02, .03)):
                    with self.subTest(gap=gap, spacing=spacing, backend=backend, pose=odometry):
                        guard = DepthGuard(use_numpy=backend)
                        panel = [(.801, j*.025, .441+gap+k*spacing)
                                 for j in range(-8, 9) for k in range(16)]
                        for i in range(2):
                            pose = Pose2D(0., 0., math.radians(i))
                            tr = SE2.from_pose(pose).inverse()
                            scene = panel + ([] if i else [(.801, 0., .441)])
                            cloud = GROUND + [(*tr.apply((x, y)), z) for x, y, z in scene]
                            d = guard.process_points(cloud, timestamp_s=i/30, now_s=i/30,
                                                     pose=pose if odometry else None)
                            self.assertEqual(d.latched, bool(i and max(gap, spacing) > .025))

    def test_cumulative_descent_needs_three_frames_and_restarts_on_rise(self):
        for backend in BACKENDS:
            for heights, expected in (((.5, .497), False), ((.5, .499, .4976), False),
                                      ((.5, .499, .4975), True),
                                      ((.5, .499, .4995, .497), False)):
                guard = DepthGuard(use_numpy=backend)
                for i, z in enumerate(heights):
                    guard.process_points(GROUND+[(.801, 0., z)], timestamp_s=i/30, now_s=i/30)
                self.assertEqual(bool(guard._tracks.descending), expected)


class MissionV8Tests(unittest.TestCase):
    base = 1_000_000.
    stop = ObservationPose("P", "mall", 1., 2., 0., settle_time_s=0.)

    def setUp(self):
        # Adjacent controller samples 20 ms apart share a binary32 timestamp.
        self.tie = c_float(self.base + .020).value
        self.assertEqual(self.tie, self.base)

    def settled(self, inspecting):
        mission = MissionFSM([self.stop])
        goal = mission.start(self.base).goal_id
        self.assertTrue(mission.on_status(MotionStatus(goal, "SUCCEEDED", True, self.base)))
        if inspecting:
            self.assertTrue(mission.observe_pose(PoseSample(self.base, 1., 2., 0., 1)))
        return mission

    def test_delayed_tied_status_revokes_settlement_without_heartbeat(self):
        for state, verified in (("MOVING", False), ("MOVING", True), ("ACK", False),
                                ("STOPPED", False), ("SUCCEEDED", False),
                                ("ABORTED", True), ("CANCELLED", True)):
            for inspecting in (False, True):
                with self.subTest(state=state, verified=verified, inspecting=inspecting):
                    mission = self.settled(inspecting)
                    now = self.base + .030
                    self.assertTrue(mission.watchdog(now, camera_s=now, localization_s=now, network_s=now))
                    status = MotionStatus(mission.active_goal_id, state, verified, self.tie)
                    self.assertFalse(mission.on_status(status, received_at_s=self.tie))
                    if state in ("ABORTED", "CANCELLED"):
                        self.assertEqual(mission.active_inhibits["CONTROLLER_FAULT"], state)
                    else:
                        self.assertEqual(mission.state, MotionState.MOVING)
                    self.assertEqual(mission._status_s, self.base)
                    self.assertIsNone(mission._stopped_s)
                    self.assertIsNone(mission._settled_since)
                    self.assertIsNone(mission._inspection_s)
                    self.assertFalse(mission.complete_observation())

    def test_cancel_requires_newer_than_all_pre_cancel_statuses(self):
        for terminal in ("STOPPED", "CANCELLED", "ABORTED"):
            with self.subTest(terminal=terminal):
                mission = MissionFSM([self.stop])
                goal = mission.start(self.base).goal_id
                stopped = MotionStatus(goal, "STOPPED", True, self.base)
                self.assertTrue(mission.on_status(stopped))
                self.assertTrue(mission.on_status(MotionStatus(goal, "MOVING", False, self.tie)))
                mission.replan(mapped=True, now_s=self.tie)
                replay = MotionStatus(goal, terminal, True, self.tie)
                self.assertFalse(mission.on_status(replay, received_at_s=self.base + .030))
                self.assertEqual(mission.cancel_pending_goal_id, goal)
                self.assertEqual([c.command_type for c in mission.drain_commands()], ["CANCEL"])
                fresh = c_float(self.base + .125).value  # Disjoint binary32 intervals.
                self.assertTrue(mission.on_status(MotionStatus(goal, terminal, True, fresh),
                                                  received_at_s=fresh))
                self.assertEqual([c.goal_id for c in mission.drain_commands()], [goal + 1])

    def test_queued_stop_already_seen_before_cancel_cannot_be_replayed(self):
        mission = MissionFSM([self.stop])
        goal = mission.start(self.base).goal_id
        tick = self.base + .040
        self.assertTrue(mission.watchdog(tick, camera_s=tick, localization_s=tick, network_s=tick))
        stamp = c_float(self.base + .060).value
        queued = MotionStatus(goal, "STOPPED", True, stamp)
        self.assertFalse(mission.on_status(queued, received_at_s=self.base + .030))
        mission.replan(mapped=True, now_s=tick)
        self.assertFalse(mission.on_status(queued, received_at_s=stamp))
        self.assertEqual(mission.cancel_pending_goal_id, goal)
        self.assertIsNone(mission.active_goal_id)

    def test_future_stop_replay_inside_skew_cannot_acknowledge_cancel(self):
        mission = MissionFSM([self.stop])
        goal = mission.start(self.base).goal_id
        early = MotionStatus(goal, "STOPPED", True, self.base+.0625)
        self.assertFalse(mission.on_status(early, received_at_s=self.base))
        self.assertTrue(mission.on_status(MotionStatus(goal, "MOVING", False, self.base)))
        mission.replan(mapped=True, now_s=self.base+.010)
        self.assertFalse(mission.on_status(early, received_at_s=self.base+.030))
        self.assertEqual(mission.cancel_pending_goal_id, goal)
        fresh = replace(early, timestamp_s=self.base+.1875)
        self.assertTrue(mission.on_status(fresh, received_at_s=fresh.timestamp_s))

    def test_replaying_revoked_success_at_same_tick_cannot_reestablish_standstill(self):
        mission = self.settled(True)
        now = self.base+.030
        mission.watchdog(now, camera_s=now, localization_s=now, network_s=now)
        goal = mission.active_goal_id
        motion = MotionStatus(goal, "MOVING", False, self.tie)
        self.assertFalse(mission.on_status(motion, received_at_s=self.tie))
        success = MotionStatus(goal, "SUCCEEDED", True, self.base)
        self.assertFalse(mission.on_status(success, received_at_s=now))
        self.assertEqual(mission.state, MotionState.MOVING)
        self.assertFalse(mission.complete_observation())

    def test_tied_pose_can_revoke_but_cannot_reestablish_inspection(self):
        for x, y, yaw in ((1.5, 2., 0.), (1., 2.5, 0.), (1., 2., .5)):
            with self.subTest(x=x, y=y, yaw=yaw):
                mission = self.settled(True)
                duplicate = PoseSample(self.tie, 1., 2., 0., 1)
                self.assertFalse(mission.observe_pose(duplicate))
                self.assertEqual(mission.state, MotionState.INSPECTING)
                self.assertFalse(mission.observe_pose(PoseSample(self.tie, x, y, yaw, 1)))
                self.assertEqual(mission.state, MotionState.SETTLING)
                self.assertIsNone(mission._settled_since)
                self.assertIsNone(mission._inspection_s)
                self.assertFalse(mission.observe_pose(duplicate))
                self.assertFalse(mission.complete_observation())
                fresh = c_float(self.base + .060).value
                self.assertTrue(mission.observe_pose(PoseSample(fresh, 1., 2., 0., 1),
                                                     received_at_s=fresh))


class VisionV8Tests(unittest.TestCase):
    frame = CaptureBundle("c", 1., "river", "P", 0, "shot.png", None, Pose2D(0, 0, 0),
                          1, 1, "v1", True, .6, intrinsics=native_intrinsics(64, 48))

    def test_lazy_decoder_reports_truncated_tail_only_after_iteration(self):
        class LazyRows:
            incomplete = False
            dropped_count = 0

            def __init__(self, row, flag, count):
                self.row, self.flag, self.count = row, flag, count

            def __iter__(self):
                yield self.row
                # A malformed sibling is skipped while decoding the final row.
                self.incomplete, self.dropped_count = self.flag, self.count

        frame = replace(self.frame, mission_mode="RECHECK", parent_event_id="parent",
                        recheck_request_id="req")
        goal = ObservationPose("P", "river", 0., 0., 0.)
        request = RecheckRequest("req", "parent", "river", 1, goal, (2., 0.), "包裹占道")
        kwargs = dict(recheck=request, target_visible=True)
        with ThreadPoolExecutor(max_workers=1) as executor:
            for flag, count in ((True, 0), (False, 1), (True, 2)):
                for path in ("explicit", "sync", "async", "replay", "async_replay"):
                    with self.subTest(path=path, flag=flag, count=count):
                        alerts = []
                        if "replay" in path:
                            rows = LazyRows({"category": "落水"}, flag, count)
                            detector = ReplayDetector({"c": rows})
                            batch = detector.detect(frame)
                            self.assertTrue(batch.incomplete)
                            self.assertEqual(batch.dropped_count, count)
                        else:
                            rows = LazyRows(Detection("落水"), flag, count)
                            detector = Mock()
                            detector.detect.return_value = rows
                        pipe = VisionPipeline(detector, on_urgent=alerts.append)
                        if path.startswith("async"):
                            result = pipe.submit(executor, frame, **kwargs).result()
                        else:
                            result = pipe.process(frame, rows if path == "explicit" else None, **kwargs)
                        alert, = result.events
                        self.assertTrue(alert.urgent)
                        self.assertEqual(alerts, [alert])
                        check = result.recheck_result
                        self.assertEqual((check.outcome, check.reason),
                                         ("unobservable", "incomplete_detector_response"))

    def test_all_urgent_callbacks_precede_failed_history_and_partial_history_is_discarded(self):
        parcel = Detection("包裹占道")
        rows = [parcel, Detection("落水", (.1, .2, .3, .4)), Detection("落水", (.7, .2, .9, .4))]
        depth = [[2.] * 64] * 48
        lane = ((0, -1), (4, -1), (4, 1), (0, 1))
        old, = VisionPipeline(corridor_polygon=lane).process(
            replace(self.frame, capture_id="old", timestamp_s=0.), [parcel], depth_m=depth).events
        self.assertEqual(old.loc_status, "verified")
        with ThreadPoolExecutor(max_workers=1) as executor:
            for threaded in (False, True):
                with self.subTest(threaded=threaded):
                    order = []

                    def failing_history():
                        order.append("read")
                        yield old
                        raise OSError("event history disconnected")

                    pipe = VisionPipeline(ReplayDetector({"c": rows}), on_urgent=order.append,
                                          corridor_polygon=lane)
                    if threaded:
                        pending = pipe.submit(executor, self.frame, depth_m=depth)
                        result = pending.result(existing_events=failing_history())
                    else:
                        result = pipe.process(self.frame, depth_m=depth, existing_events=failing_history())
                    first, second, local = result.events
                    self.assertTrue(first.urgent and second.urgent)
                    self.assertEqual(order, [first, second, "read"])
                    self.assertEqual(local.category, parcel.category)
                    self.assertEqual(result.merged_event_ids, ())

    def test_failed_history_preserves_alert_and_cannot_certify_clearance(self):
        def disconnected():
            raise OSError("ledger unavailable")
            yield

        frame = replace(self.frame, mission_mode="RECHECK", parent_event_id="parent",
                        recheck_request_id="req")
        goal = ObservationPose("P", "river", 0., 0., 0.)
        request = RecheckRequest("req", "parent", "river", 1, goal, (2., 0.), "包裹占道")
        alerts = []
        r = VisionPipeline(on_urgent=alerts.append).process(
            frame, [Detection("落水")], existing_events=disconnected(), recheck=request,
            target_visible=True)
        self.assertEqual(alerts, list(r.events))
        self.assertEqual(len(alerts), 1)
        self.assertEqual(r.recheck_result.outcome, "unobservable")


def _wire_f32(value):
    if np is not None:
        return np.float32(value)
    return c_float(value).value


class MapGeometryV8Tests(unittest.TestCase):
    def test_full_extent_scale_drift_would_hide_a_five_mm_overlap(self):
        base = MapSnapshot(1, 0., .05, 6400, 80, (0., 0., 0.), "mall")
        planner = MapPlanner(GridMap(base, set()), divisions=1)
        live = replace(base, timestamp_s=1., revision=1, resolution_m=.04999901)
        obstacle = (6100, 40)
        point = (6100 * .05 - planner.radius_m - .001, 2.025)
        self.assertTrue(planner.swept_clear([point]))
        self.assertGreater(point[0] + planner.radius_m - 6100 * live.resolution_m, .005)
        result = planner.update_snapshot(GridMap(live, {obstacle}))
        self.assertEqual(result.code, "MAP_INCOMPATIBLE")
        self.assertEqual(planner.plan(point, point).code, "MAP_INCOMPATIBLE")
        self.assertFalse(planner.swept_clear([point]))

    def test_live_height_limits_scale_and_yaw_even_for_partial_overlap(self):
        base = MapSnapshot(1, 0., .05, 80, 80, (0., 0., 0.), "mall")
        planner = MapPlanner(GridMap(base, set()), divisions=1)
        good = replace(base, revision=1, timestamp_s=1.)
        self.assertTrue(planner.update_snapshot(GridMap(good, {(30, 30)})).ok)
        live = replace(good, height=6400, revision=2, timestamp_s=2.)
        for bad in (replace(live, resolution_m=.0500002),
                    replace(live, origin=(0., 0., -5e-6))):
            with self.subTest(snapshot=bad):
                self.assertEqual(planner.update_snapshot(GridMap(bad, set())).code,
                                 "MAP_INCOMPATIBLE")
                self.assertEqual(planner.dynamic_cells, {(30, 30)})
        aligned = replace(live, origin=(0., 0., 3e-6))
        self.assertTrue(planner.update_snapshot(GridMap(aligned, set())).ok)
        self.assertFalse(planner.dynamic_cells)

    def test_float32_full_map_and_wrapped_heading_still_align(self):
        for yaw, live_yaw in ((math.radians(170), _wire_f32(math.radians(170))),
                              (math.pi, -math.pi)):
            base = MapSnapshot(1, 0., .075, 720, 720, (0., 0., yaw), "mall")
            planner = MapPlanner(GridMap(base, set()), divisions=1)
            live = replace(base, timestamp_s=1., revision=1, resolution_m=_wire_f32(.075),
                           origin=(0., 0., live_yaw))
            self.assertTrue(planner.update_snapshot(GridMap(live, {(719, 719)})).ok)
            self.assertEqual(planner.dynamic_cells, {(719, 719)})

    def test_sweeps_require_real_coordinates_at_every_vertex(self):
        base = MapSnapshot(1, 0., 1., 8, 8, (-3., -3., 0.), "mall")
        planner = MapPlanner(GridMap(base, set()), divisions=1)
        point = (1, Fraction(3, 2))
        self.assertTrue(planner.swept_clear([point, (_wire_f32(0), 1.)]))
        for bad in (True, False, "1", "1.0", math.nan, math.inf):
            for vertex in ((bad, 1), (1, bad)):
                with self.subTest(vertex=vertex):
                    self.assertFalse(planner.swept_clear([vertex]))
                    self.assertFalse(planner.swept_clear([point, vertex, point]))
                    self.assertFalse(planner.swept_clear([point, vertex]))


class EventClockV8Tests(unittest.TestCase):
    def test_float32_review_and_river_action_cannot_move_history_back_20ms(self):
        base = 1_000_000.
        cap = CaptureBundle("c", base + .020, "river", "P1", 0, "c.jpg", None,
                            Pose2D(0., 0., 0.), 1, 1, "v1", True, .6)
        with tempfile.TemporaryDirectory() as folder:
            store = EventStore(Path(folder) / "ledger.json")
            event = store.add(PatrolEvent("e", cap, "滞留人员"))
            before = store.path.read_bytes()
            with self.assertRaisesRegex(ValueError, "predates capture"):
                store.review("river", "e", "确认", time_s=_wire_f32(base))
            with self.assertRaises(Conflict):
                store.river_step("e", "通知", _wire_f32(base))
            self.assertEqual(store.get("river", "e"), event)
            self.assertEqual(store.path.read_bytes(), before)
            later = _wire_f32(base + .0625)
            reviewed = store.review("river", "e", "确认", time_s=later)
            advanced = store.river_step("e", "通知", later)
            self.assertIs(type(reviewed.review.time_s), float)
            self.assertIs(type(advanced.steps[-1].time_s), float)


@unittest.skipUnless(np is not None and importlib.util.find_spec("mujoco"), "optional MuJoCo and NumPy")
class V8SimulatorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root = Path(__file__).resolve().parents[1]
        with patch.object(sys, "path", [str(root), *sys.path]):
            from scripts import verify_mujoco_acceptance
        cls.sim = verify_mujoco_acceptance

    def test_scattered_exterior_watchdog(self):
        self.assertIn("test_v8_closure", self.sim.CLOSURE_MODULES)
        report = self.sim.v8_watchdog()
        self.assertEqual(report["exterior_returns"], 4072)
        self.assertLess(report["max_call_ms"], 2.)
        self.assertLess(report["max_delay_ms"], 20.)
        self.assertLess(report["stale_delay_ms"], 20.)

    def test_last_pixel_crossings(self):
        for x in (1.083, 1.085, 1.088, 1.090, 1.105):
            with self.subTest(exterior_x=x):
                runs = self.sim.v8_crossing(x)["runs"]
                self.assertCountEqual([r["degrees"] for r in runs], [-52, -45, 45])
                for r in runs:
                    self.assertEqual(r["exterior_center_m"][0], x)
                    self.assertEqual(r["first_stop_s"], r["disappeared_s"])
                    self.assertEqual(r["last_return"]["pixels"], 1)
                    self.assertEqual(r["statuses"], {"with_pose": "STOP_BLIND_LATCHED",
                                                     "without_pose": "STOP_BLIND_LATCHED"})
                    self.assertEqual(r["wheel_contacts"], 0)
                    self.assertGreater(r["unbraked_control_wheel_contacts"], 0)

    def test_short_sampled_descent_and_thick_plate(self):
        for thickness, top, loss in ((.0005, .445, 5), (.010, .445, 5),
                                     (.010, .447, 6), (.010, .44975, 8)):
            with self.subTest(thickness=thickness, top=top):
                r = self.sim.v8_descent(thickness, top, loss)
                self.assertAlmostEqual(r["start_m"][2], top-thickness/2)
                if top == .445:
                    self.assertAlmostEqual(r["sampled_drop_m"], .003919, delta=1e-6)
                self.assertEqual(r["disappeared_s"], loss/30)
                self.assertEqual(r["statuses"], {
                    backend+mode: "STOP_BLIND_LATCHED"
                    for backend in ("", "scalar_") for mode in ("with_pose", "without_pose")
                })
                self.assertEqual(r["wheel_contacts"], 0)
                self.assertGreater(r["unbraked_control_wheel_contacts"], 0)

    def test_wall_post_sweeps(self):
        for x, y in ((.65, .72), (.65, .71), (.65, .70), (.72, .72)):
            with self.subTest(post=(x, y)):
                r = self.sim.v8_wall_post(x, y)
                self.assertEqual(r["false_blind_latches"], 0)
                for step in (1, 3, 5):
                    for mode in ("with_pose", "without_pose"):
                        counts = r["statuses"][f"{step}deg_{mode}"]
                        self.assertEqual(sum(counts.values()), 90//step + 1)
                        self.assertGreater(counts["STOP_OBSTACLE"], 0)
