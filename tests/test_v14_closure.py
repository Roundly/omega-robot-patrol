"""Round-12 regressions for clipped surfaces, commit deadlines and arrival order."""
from concurrent.futures import ThreadPoolExecutor
from ctypes import c_float
from dataclasses import asdict, replace
import http.client
import importlib.util
from itertools import permutations, product
import json
import math
from pathlib import Path
import socket
import sys
import tempfile
from threading import Event
import time
import unittest
from unittest.mock import Mock, patch

from patrol_vn.console import ConsoleHandler, make_server
from patrol_vn.contracts import (CaptureBundle, Intrinsics, MotionState, MotionStatus, ObservationPose,
                                 PatrolEvent, Pose2D, PoseSample, RecheckRequest, RecheckResult)
from patrol_vn.depth_guard import DepthGuard, _Hit, _Tracks, native_intrinsics
from patrol_vn.event_store import Conflict, EventStore
from patrol_vn.geo import chest_d435
from patrol_vn.map_planner import MapPlanner, load_map
from patrol_vn.mission_fsm import MissionFSM

HAS_NUMPY = importlib.util.find_spec("numpy") is not None
BACKENDS = (False, True) if HAS_NUMPY else (False,)
GROUND = [(2., y, 0.) for y in (-.4, 0., .4)]


class MissionV14Tests(unittest.TestCase):
    target = ObservationPose("P", "mall", 1., 2., 0.)

    def command(self, source, kind, goal):
        commands = source.drain_commands()
        self.assertEqual([(c.command_type, c.goal_id) for c in commands], [(kind, goal)])
        return commands[0]

    def test_cpu_replay_uses_only_the_simulated_mission_clock(self):
        with patch.object(sys, "path", [str(Path(__file__).resolve().parents[1]), *sys.path]):
            from scripts.hpc4.run_cpu_regression import replay
        with patch("patrol_vn.mission_fsm.time") as host:
            host.monotonic.side_effect = AssertionError("replay read the host clock")
            self.assertEqual(replay(4217), replay(4217))

    def test_replan_commits_after_lazy_path_validation(self):
        for synthetic, explicit in product((False, True), repeat=2):
            with self.subTest(synthetic=synthetic, explicit=explicit):
                live = Mock(return_value=10.)
                target = replace(self.target, synthetic=synthetic)
                mission = MissionFSM([target], synthetic=synthetic, clock=live)
                mission.start()
                self.command(mission, "GOTO", 1)
                live.return_value = 10.020

                def path():
                    yield (0., 0.)
                    live.return_value = 10.045
                    yield (1., 2.)

                mission.replan(path(), mapped=True, now_s=live() if explicit else None)
                self.assertEqual(self.command(mission, "CANCEL", 1).issued_at_s, 10.045)
                live.return_value = 10.060
                old = MotionStatus(1, "STOPPED", True, 10.035, synthetic=synthetic)
                self.assertFalse(mission.on_status(old))
                self.assertEqual(mission.state, MotionState.CANCEL_PENDING)
                self.assertFalse(mission.drain_commands())
                self.assertTrue(mission.on_status(replace(old, timestamp_s=10.055)))
                self.assertEqual(self.command(mission, "GOTO", 2).path_xy, ((0., 0.), (1., 2.)))

    def test_replan_failed_validation_and_deadline_during_planning(self):
        live = Mock(return_value=10.)
        mission = MissionFSM([self.target], clock=live)
        mission.start()
        self.command(mission, "GOTO", 1)
        with self.assertRaises(ValueError):
            mission.replan([(0., 0.), (1., float("nan"))])
        self.assertEqual(mission.active_goal_id, 1)
        self.assertFalse(mission.drain_commands())

        def slow_plan():
            live.return_value = 11.005
            yield (1., 2.)

        live.return_value = 10.990
        self.assertIsNone(mission.replan(slow_plan(), mapped=True, now_s=live()))
        self.assertEqual(mission.state, MotionState.FAULT)
        self.assertEqual(mission.active_inhibits["CONTROLLER_FAULT"], "ack_timeout")
        self.assertEqual(self.command(mission, "CANCEL", 1).issued_at_s, 11.005)
        self.assertTrue(mission.on_status(MotionStatus(1, "STOPPED", True, 11.020),
                                          received_at_s=11.020))
        self.assertFalse(mission.drain_commands())

    def test_live_mall_replan_with_independent_controller_sample(self):
        mall = Path(__file__).resolve().parents[1] / "examples" / "mall"
        planner = MapPlanner(load_map(mall / "map.yaml"))
        stops = json.loads((mall / "waypoints.json").read_text())["waypoints"]
        points = {p["id"]: (p["x"], p["y"]) for p in stops}
        for synthetic in (False, True):
            with self.subTest(synthetic=synthetic), ThreadPoolExecutor(1) as controller:
                target = ObservationPose("F", "mall", *points["F"], 0., synthetic=synthetic)
                mission = MissionFSM([target], synthetic=synthetic, ack_timeout_s=10.)
                mission.start(time.monotonic())
                self.command(mission, "GOTO", 1)

                def sample():
                    return MotionStatus(1, "STOPPED", True, time.monotonic(), synthetic=synthetic)

                queued = None

                def plan():
                    nonlocal queued
                    pending = controller.submit(sample)
                    leg = planner.plan(points["P4"], points["F"])
                    self.assertTrue(leg.ok, leg.code)
                    queued = pending.result(timeout=5.)
                    yield from leg.path_xy

                mission.replan(plan(), mapped=True, now_s=time.monotonic())
                issued = self.command(mission, "CANCEL", 1).issued_at_s
                self.assertLess(queued.timestamp_s, issued)
                self.assertFalse(mission.on_status(queued))
                self.assertFalse(mission.drain_commands())
                self.assertTrue(mission.on_status(controller.submit(sample).result(timeout=5.)))
                leg = self.command(mission, "GOTO", 2).path_xy
                self.assertEqual((leg[0], leg[-1]), (points["P4"], points["F"]))

    def inspecting(self, tmp, synthetic, *, mission_clock=None, store_clock=None):
        pose = replace(self.target, synthetic=synthetic, settle_time_s=0.)
        mission = MissionFSM([pose], synthetic=synthetic, map_epoch=1, clock=mission_clock)
        store = EventStore(Path(tmp) / "ledger.json", mission=mission, clock=store_clock)
        capture = CaptureBundle("before", 1., "mall", "P", 0, "before.jpg", None,
                                Pose2D(1., 2., 0.), 1, 1, "v1", True, .6, synthetic=synthetic)
        store.add(PatrolEvent("M02", capture, "通道占用", target_xy_m=(2., 2.),
                              loc_status="verified", recheck_pose=pose, synthetic=synthetic))
        event = store.review("mall", "M02", "确认")
        request = RecheckRequest("r", "M02", "mall", 1, pose, event.target_xy_m,
                                 event.category, synthetic=synthetic, map_epoch=1)
        self.assertEqual(store.request_recheck(request, now_s=1000.), "active")
        self.command(store, "GOTO", 1)
        success = MotionStatus(1, "SUCCEEDED", True, 1000., synthetic=synthetic)
        self.assertTrue(mission.on_status(success, received_at_s=1000.))
        sample = PoseSample(1000., 1., 2., 0., 1, synthetic=synthetic)
        self.assertTrue(mission.observe_pose(sample, received_at_s=1000.))
        return store, RecheckResult("r", "M02", 1, "after", "after.jpg", "cleared",
                                    "verified", 1001.990, synthetic=synthetic)

    def contended(self, store, lock_name, live, operation):
        # Synchronize on attempted lock acquisition, after the HTTP lookup
        # but before any ledger or mission code protected by that lock.
        lock = getattr(store, lock_name)
        waiting = Event()

        class ObservedLock:
            def __enter__(self):
                waiting.set()
                lock.acquire()

            def __exit__(self, *exc):
                lock.release()

        def submit(*args, **kwargs):
            with patch.object(store, lock_name, ObservedLock()), ThreadPoolExecutor(1) as pool:
                with lock:
                    pending = pool.submit(operation, *args, **kwargs)
                    self.assertTrue(waiting.wait(5.))
                    live.return_value = 1002.005
                return pending.result(timeout=5.)

        return submit

    def post_result(self, store, result, clock):
        with make_server(store, bind_and_activate=False, clock=clock) as server:
            client, peer = socket.socketpair()
            with client, peer, patch.object(ConsoleHandler, "log_request"):
                conn = http.client.HTTPConnection("localhost")
                conn.sock = client
                conn.request("POST", "/api/rechecks/r/result", json.dumps(asdict(result)).encode(),
                             {"Content-Type": "application/json"})
                server.finish_request(peer, ("127.0.0.1", 0))
                with conn.getresponse() as response:
                    self.assertEqual(response.status, 409, response.read())

    def test_recheck_deadline_uses_clock_at_commit(self):
        for synthetic, layer in product((False, True), ("mission", "aligned", "store", "caller", "http")):
            with self.subTest(synthetic=synthetic, layer=layer), tempfile.TemporaryDirectory() as tmp, \
                    patch("time.monotonic", return_value=1000. if layer == "aligned" else 5.) as wall:
                live = wall if layer == "aligned" else Mock(return_value=1000.)
                store, result = self.inspecting(tmp, synthetic,
                                                mission_clock=live if layer == "mission" else None,
                                                store_clock=live if layer == "store" else None)
                mission = store.mission
                live.return_value = 1001.990
                self.assertTrue(mission.can_finish_recheck(result, now_s=live()))
                if layer in ("mission", "aligned"):
                    tick = live()
                    live.return_value = 1002.005
                    self.assertFalse(mission.finish_recheck(result, now_s=tick))
                else:
                    finish = self.contended(store, "_io_lock", live, store.finish_recheck)
                    if layer == "http":
                        with patch.object(store, "finish_recheck", finish):
                            self.post_result(store, result, live)
                    else:
                        with self.assertRaises(Conflict):
                            finish(result, now_s=live(), clock=live if layer == "caller" else None)
                self.assertEqual(mission.state, MotionState.FAULT)
                self.assertEqual(mission.active_inhibits["CONTROLLER_FAULT"], "status_timeout")
                self.assertEqual(self.command(store, "CANCEL", 1).issued_at_s, 1002.005)
                self.assertIsNone(mission.get_recheck_result("r"))
                self.assertIsNone(store.recheck("r")["result"])

    def test_ledger_clock_validation_and_map_invalidation(self):
        with tempfile.TemporaryDirectory() as tmp, patch("time.monotonic", return_value=5.):
            store, result = self.inspecting(tmp, True)
            for invalid in (dict(clock=42), dict(now_s=-1.), dict(clock=lambda: float("nan"))):
                with self.assertRaises(ValueError):
                    store.finish_recheck(result, **invalid)
                with self.assertRaises(ValueError):
                    store.invalidate_map("mall", 2, **invalid)
            self.assertFalse(store.drain_commands())
            live = Mock(return_value=1001.990)
            invalidate = self.contended(store, "mission_lock", live, store.invalidate_map)
            invalidate("mall", 2, now_s=live(), clock=live)
            self.assertEqual(self.command(store, "CANCEL", 1).issued_at_s, 1002.005)
            self.assertEqual(store.mission.active_inhibits["CONTROLLER_FAULT"], "status_timeout")

    def test_live_clock_never_backdates_a_later_caller_tick(self):
        with tempfile.TemporaryDirectory() as tmp, patch("time.monotonic", return_value=5.):
            live = Mock(return_value=1000.)
            store, result = self.inspecting(tmp, True, mission_clock=live, store_clock=live)
            live.return_value = 1001.990
            with self.assertRaises(Conflict):
                store.finish_recheck(result, now_s=1002.005)
            self.assertEqual(self.command(store, "CANCEL", 1).issued_at_s, 1002.005)
            self.assertEqual(store.mission.active_inhibits["CONTROLLER_FAULT"], "status_timeout")

    def test_terminal_failure_all_pose_orders(self):
        encoders = [float, lambda t: c_float(t).value]
        if HAS_NUMPY:
            import numpy as np
            encoders.append(np.float32)
        for synthetic, encode, state, verified in product(
                (False, True), encoders, ("ABORTED", "CANCELLED"), (False, True)):
            target = replace(self.target, synthetic=synthetic)
            receipt = encode(.210)
            samples = (MotionStatus(1, "SUCCEEDED", True, encode(.250), synthetic=synthetic),
                       MotionStatus(1, state, verified, encode(.220), synthetic=synthetic),
                       PoseSample(receipt, 1., 2., 0., 1, synthetic=synthetic),
                       PoseSample(encode(.230), 1., 2., 0., 1, synthetic=synthetic))
            # A single receipt tick makes every delivery order possible
            # within the permitted 50 ms of controller/pose clock skew.
            for order in permutations(samples):
                with self.subTest(encode=encode, order=order):
                    mission = MissionFSM([target, replace(target, waypoint_id="Q")],
                                         synthetic=synthetic, clock=lambda: 0.)
                    mission.start(0.)
                    self.command(mission, "GOTO", 1)
                    for sample in order:
                        callback = mission.observe_pose if isinstance(sample, PoseSample) else mission.on_status
                        callback(sample, received_at_s=receipt)
                    self.assertEqual(mission.state, MotionState.BLOCKED_HOLD)
                    self.assertEqual(mission.active_inhibits["CONTROLLER_FAULT"], state)
                    self.assertFalse(mission.complete_observation(.75))
                    self.command(mission, "CANCEL", 1)

    def test_out_of_order_pose_only_extends_failure_window(self):
        for state in ("ABORTED", "CANCELLED"):
            mission = MissionFSM([self.target], clock=lambda: 0.)
            mission.start(0.)
            self.command(mission, "GOTO", 1)
            success = MotionStatus(1, "SUCCEEDED", True, .250)
            self.assertTrue(mission.on_status(success, received_at_s=.210))
            latest = PoseSample(.230, 1., 2., 0., 1)
            mission.observe_pose(latest, received_at_s=.230)
            stale = replace(latest, timestamp_s=.200, quality_ok=False)
            self.assertFalse(mission.observe_pose(stale, received_at_s=.240))
            early = MotionStatus(1, state, False, .205)
            self.assertFalse(mission.on_status(early, received_at_s=.240))
            self.assertFalse(mission.observe_pose(replace(latest, timestamp_s=.210), received_at_s=.240))
            self.assertEqual((mission._latest_pose, mission._pose_s, mission._settled_since),
                             (latest, .230, .230))
            self.assertFalse(mission.safety_latched)
            self.assertFalse(mission.drain_commands())
            self.assertFalse(mission.on_status(replace(early, timestamp_s=.220), received_at_s=.240))
            self.assertEqual(mission.state, MotionState.BLOCKED_HOLD)
            self.command(mission, "CANCEL", 1)


class DepthV14Tests(unittest.TestCase):
    # At 866 mm optical Z one column subtends 1.332 mm. The last ray
    # matches the native camera pitch and the preceding rows see free space.
    strip = Intrinsics(650., 12., 512., 8.86215, 1024, 16)

    def crossing(self, backend, side, speed, offsets):
        guard = DepthGuard(intrinsics=self.strip, use_numpy=backend, bottom_edge_rows=2)
        initial = int(self.strip.cx-self.strip.fx*(side*.615+.017)/.866)
        for i, offset in enumerate(offsets):
            depth = [[2.]*self.strip.width for _ in range(self.strip.height)]
            if offset is not None:
                depth[-1][initial+side*offset] = .866
            t = i/30
            decision = guard.process(depth, timestamp_s=t, now_s=t, speed_mps=speed,
                                     pose=Pose2D(t*speed, 0., 0.))
            yield decision, guard._tracks.approaches

    def test_guard_survives_plateau_until_loss_or_outward_reversal(self):
        for backend, side, reverse in product(BACKENDS, (-1, 1), (False, True)):
            with self.subTest(backend=backend, side=side, reverse=reverse):
                offsets = [0, 1, 1, 1, -8 if reverse else 1, None]
                for i, (d, tracks) in enumerate(self.crossing(backend, side, .25, offsets)):
                    lost = i == 5 and not reverse
                    self.assertEqual(d.status, "STOP_BLIND_LATCHED" if lost else "CLEAR")
                    if i < 5:
                        tr, = tracks
                        self.assertEqual(tr.guard_loss, i > 0 and not (i == 4 and reverse))
                        # The same pixel despite forward travel crosses
                        # fresh free space. A second such step confirms it.
                        self.assertEqual(tr.approaching, i >= 2 and not (i == 4 and reverse))
                        self.assertFalse(tr.provisional)

    def test_urgent_free_space_proof_below_both_rate_thresholds(self):
        for backend, side, pixels in product(BACKENDS, (-1, 1), (1, 2, 3)):
            with self.subTest(backend=backend, side=side, pixels=pixels):
                offsets = (0, pixels, pixels*2, None)
                statuses = ("CLEAR", "STOP_OBSTACLE", "STOP_BLIND_APPROACH", "STOP_BLIND_LATCHED")
                for i, (d, tracks) in enumerate(self.crossing(backend, side, .50, offsets)):
                    self.assertEqual(d.status, statuses[i])
                    if i == 1:
                        tr, = tracks
                        self.assertAlmostEqual(tr.inward_mps, pixels*.866*30/self.strip.fx)
                        self.assertLess(tr.inward_mps, .12)
                        self.assertTrue(tr.provisional and tr.guard_loss)
                        self.assertFalse(tr.approaching)
                    if i == 2:
                        self.assertTrue(tracks[0].approaching)

    def test_merge_speed_and_plateau_belong_to_the_moving_edge(self):
        for backend in BACKENDS:
            guard = DepthGuard(use_numpy=backend)
            for i, y in enumerate((.620, .615, .615, .615, None)):
                x = .925 if not i else .906
                points = GROUND + [(x, .57+j*.008, .35) for j in range(11)]
                if y is not None:
                    points.append((.895, y, .35))
                d = guard.process_points(points, timestamp_s=i/30, now_s=i/30,
                                         speed_mps=.50, pose=Pose2D(0., 0., 0.))
                if 0 < i < 4:
                    tr, = guard._tracks.approaches
                    self.assertEqual(tr.inward_steps, 1)
                    self.assertEqual(tr.moving_edge.y, .615)
                    self.assertAlmostEqual(tr.inward_mps, .005*30/i)
                    self.assertTrue(tr.guard_loss and tr.provisional)
                    self.assertEqual(d.status, "STOP_OBSTACLE")
            self.assertEqual(d.status, "STOP_BLIND_LATCHED")

    def test_held_edge_preserves_provisional_stop_until_reacquisition(self):
        # The tip moves up from the last row before a neighbour temporarily
        # obscures it. That view can neither add a step nor clear the brake.
        tips = ((.895, .620), (.895, .615), (.906, .615), (.940, .590), (.895, .615), None)
        for backend in BACKENDS:
            guard = DepthGuard(use_numpy=backend, visibility_margin_m=.002, d_min=.9,
                               bottom_edge_rows=1)
            for i, tip in enumerate(tips):
                points = GROUND + ([(*tip, .35)] if tip else [])
                d = guard.process_points(points, timestamp_s=i/30, now_s=i/30,
                                         speed_mps=.50, pose=Pose2D(0., 0., 0.))
                if 0 < i < 5:
                    tr, = guard._tracks.approaches
                    self.assertEqual(tr.missing_since_s, 2/30 if i == 3 else None)
                    self.assertEqual(tr.inward_steps, 1)
                    self.assertTrue(tr.provisional and tr.guard_loss)
                    self.assertEqual(d.status, "STOP_OBSTACLE")
            self.assertEqual(d.status, "STOP_BLIND_LATCHED")

    def test_stationary_and_fully_visible_drift_controls(self):
        # 240 drifting histories per backend plus stationary controls.
        speeds = (.25, .35, .45, .48, .50)
        drifts = (0., .03, .04, .0499, .05, .075, .1199)
        for backend, posed, synthetic, side, speed, drift in product(
                BACKENDS, (False, True), (False, True), (-1, 1), speeds, drifts):
            with self.subTest(backend=backend, posed=posed, synthetic=synthetic,
                              side=side, speed=speed, drift=drift):
                guard = DepthGuard(use_numpy=backend, require_vectorized=backend,
                                   synthetic=synthetic, camera=replace(chest_d435(), calibrated=True))
                for i in range(12):
                    t = i/10
                    # At .910 m the drifting edge clears the bottom ray.
                    # Put the stationary controls right on that ray instead.
                    p = (.910 if drift else .895, side*(.58+drift*(1-t)), .35)
                    pose = Pose2D(speed*t, 0., 0.) if posed else None
                    d = guard.process_points(GROUND+([p] if i < 11 else []),
                                             timestamp_s=t, now_s=t, speed_mps=speed, pose=pose)
                    self.assertEqual(d.status, "CLEAR")
                    self.assertFalse(d.latched)

    def test_detached_top_across_air_gap_in_same_voxel(self):
        # Upper panel ends at 449.89 mm and the plate bottom stays clipped
        # at 440.73 mm. Only the raw pixels expose the moving top. Rows
        # 477 and 476 at 750 and 752 mm give a 0.10 mm upward jitter.
        intr = native_intrinsics(32, 480)
        dropping = ((476, .749), (477, .750), (476, .752), (477, .751))
        stationary = ((477, .750), (476, .752))*4
        for backend, falling in product(BACKENDS, (False, True)):
            guard = DepthGuard(intrinsics=intr, use_numpy=backend)
            measure = guard._vector_hits if backend else guard._scalar_hits
            prior = _Tracks()
            for i, (row, depth) in enumerate(dropping if falling else stationary):
                data = [[0.]*intr.width for _ in range(intr.height)]
                for v in range(454, 475):
                    data[v][16] = .750
                for v in range(row, intr.height):
                    data[v][16] = depth if v == row else .751
                frame = measure(data, .65, intr)
                tracks = _Tracks(near=[*frame.hits.values(), *frame.lower_edges], faces=frame.faces)
                plate = min(tracks.near, key=lambda p: p.z)
                panel = frame.hits[guard._cell(plate.x, plate.y, plate.z)]
                self.assertIn(panel, frame.faces)
                self.assertNotIn(plate, frame.faces)
                guard._falling_points(None, intr, frame, tracks, prior)
                top = guard.camera.apply((0., depth*(row+.5-intr.cy)/intr.fy, depth))[2]
                self.assertAlmostEqual(tracks.z_top[plate], top)
                self.assertEqual(tracks.z_frames[plate], i+1)
                self.assertNotIn(panel, tracks.z_anchor)
                self.assertEqual(plate in tracks.descending, falling and i == 3)
                prior = tracks

    def test_raw_pause_verification_with_and_without_hidden_corner(self):
        # The two bottom returns cross the 40 mm floor cutoff when their
        # optical depth rounds up by 1 mm. The wall itself has not moved.
        intr = native_intrinsics(160, 120)
        for backend in BACKENDS:
            sensor = DepthGuard(intrinsics=intr, use_numpy=backend)
            measure = sensor._vector_hits if backend else sensor._scalar_hits
            data = [[2.]*intr.width for _ in range(intr.height)]
            for v in range(60, 119):
                dx = sensor.camera.rotate((0., (v+.5-intr.cy)/intr.fy, 1.))[0]
                data[v][50:110] = [(1.221-sensor.camera.translation[0])/dx]*60
            readings = {}
            for label, depth in (("start", 1.261), ("flip", 1.262), ("missing", 2.)):
                data[-1][80:82] = [depth]*2
                readings[label] = measure([row[:] for row in data], .65, intr)

            for hidden, posed, cause in product((False, True), (False, True),
                                                 ("flip", "missing", "shift", "descending")):
                with self.subTest(backend=backend, hidden=hidden, posed=posed, cause=cause):
                    guard = DepthGuard(intrinsics=intr, use_numpy=backend)
                    pose = Pose2D(0., 0., 0.) if posed else None
                    d = guard._update(0., 0., 0., None, False, pose, lambda _: (readings["start"], intr))
                    self.assertEqual(d.status, "STOP_OBSTACLE")
                    if hidden:
                        h = _Hit(.70, -.25, .5, 120., 125.)
                        guard._tracks.occluded[guard._cell(h.x, h.y, h.z)] = h
                    if cause == "descending":
                        guard._tracks.descending.add(min(guard._near, key=lambda h: h.z))
                    shift = .001 if cause == "shift" else 0.
                    pose = Pose2D(shift, 0., math.radians(.005)) if posed else None
                    reading = readings["missing" if cause == "missing" else "flip"]
                    d = guard._update(.1, .1, 0. if posed else shift/.1, None, False, pose,
                                      lambda _: (reading, intr))
                    self.assertEqual(d.status, "STOP_OBSTACLE" if cause == "flip"
                                     else "STOP_BLIND_LATCHED")
                    if cause == "flip":
                        self.assertEqual(bool(guard._tracks.occluded), hidden)


@unittest.skipUnless(HAS_NUMPY and importlib.util.find_spec("mujoco"), "optional MuJoCo and NumPy")
class SimulatorV14Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with patch.object(sys, "path", [str(Path(__file__).resolve().parents[1]), *sys.path]):
            from scripts import verify_mujoco_acceptance
        cls.sim = verify_mujoco_acceptance

    def test_merged_plateau_and_urgent_crossing_at_300_hz(self):
        self.assertIn("test_v14_closure", self.sim.CLOSURE_MODULES)
        for speed, lateral, y0 in ((.25, .29, .600), (.25, .28, .585), (.50, .67, .6118)):
            with self.subTest(speed=speed, lateral=lateral, y0=y0):
                run = self.sim._neighbor_run(3, 1, lateral, angled_y=y0, ego_speed=speed,
                                             loss_frame=16 if speed == .25 else 8,
                                             contact_hz=300, share_reading=True)
                self.assertEqual(run["wheel_contacts"], 0)
                self.assertGreater(run["unbraked_control_contact_frames"], 0)
                self.assertEqual(run["latest_stop_frame"], 16 if speed == .25 else 6)
                self.assertEqual(run["stop_counts"]["loss" if speed == .25 else "provisional"], 8)

    def test_plate_disappears_during_yaw(self):
        run = self.sim._plate_yaw_case(False, True)
        self.assertEqual((run["histories"], run["latch_frame"], run["wheel_contacts"]), (8, 4, 0))
        self.assertGreaterEqual(run["last_frame"], 30)
        self.assertGreater(run["unbraked_control_wheel_contacts"], 0)
