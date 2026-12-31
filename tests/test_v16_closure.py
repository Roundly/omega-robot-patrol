"""Round-14 regressions for disappearing surfaces, feedback and evidence timing."""
from ctypes import c_float
from dataclasses import asdict, replace
import http.client
import importlib.util
from itertools import product
import json
from pathlib import Path
import socket
import tempfile
from threading import Lock
import unittest
from unittest.mock import Mock, patch

from patrol_vn.console import ConsoleHandler, make_server
from patrol_vn.contracts import (CaptureBundle, Intrinsics, MotionState, MotionStatus,
                                 ObservationPose, PatrolEvent, Pose2D, PoseSample, RIVER_STEPS,
                                 RecheckRequest, RecheckResult, _earliest_result_time_s)
from patrol_vn.depth_guard import (DepthGuard, _Approach, _Cluster, _Hit, _Measurement,
                                   _Tracks, _Wall, native_intrinsics)
from patrol_vn.event_store import Conflict, EventStore, event_to_dict
from patrol_vn.geo import SE2, chest_d435
from patrol_vn.mission_fsm import MissionFSM, RiverFence
from patrol_vn.vision_pipeline import VisionPipeline


BACKENDS = (False, True) if importlib.util.find_spec("numpy") else (False,)
MODES = (False, True)
BASE = 1_000_000.


class DepthV16Tests(unittest.TestCase):
    strip = Intrinsics(650., 12., 512., 8.86215, 1024, 16)

    def raster(self, *columns):
        depth = [[2.]*self.strip.width for _ in range(self.strip.height)]
        for col in columns:
            depth[-1][col] = .866
        return depth

    def test_outward_clipping_intersection_and_new_component(self):
        # Three and eleven columns are 4 and 14.7 mm, both smaller than
        # the 16.7 mm ego translation. No inward pixel step is available.
        for backend, posed, side, pixels in product(BACKENDS, MODES, (-1, 1), (3, 11)):
            guard = DepthGuard(intrinsics=self.strip, use_numpy=backend, bottom_edge_rows=2)
            col = int(self.strip.cx-self.strip.fx*(side*.615+.017)/.866)
            for i, status in enumerate(("CLEAR", "STOP_OBSTACLE", "STOP_BLIND_APPROACH",
                                        "STOP_BLIND_LATCHED")):
                t = i/30
                image = self.raster(col-side*pixels*i) if i < 3 else self.raster()
                d = guard.process(image, timestamp_s=t, now_s=t, speed_mps=.5,
                                  pose=Pose2D(.5*t, 0., 0.) if posed else None)
                self.assertEqual(d.status, status)
                if i in (1, 2):
                    track, = guard._tracks.approaches
                    self.assertTrue(track.free_space and track.provisional)
                    self.assertEqual(track.inward_steps, i)
                    self.assertLess(track.inward_mps, 0.)

        # The first return on the other side has no associated parent.
        for rows, col in product((0, 2), (961, 1023)):
            guard = DepthGuard(intrinsics=self.strip, use_numpy=False, bottom_edge_rows=rows)
            guard.process(self.raster(38), timestamp_s=0., now_s=0., speed_mps=.5)
            d = guard.process(self.raster(col), timestamp_s=1/30, now_s=1/30, speed_mps=.5)
            track, = guard._tracks.approaches
            self.assertTrue(track.free_space and track.provisional)
            self.assertEqual(d.status, "STOP_OBSTACLE")

    def test_stationary_background_cannot_inherit_edge_or_plateau(self):
        intr = native_intrinsics(640, 480)
        guard = DepthGuard(intrinsics=intr, use_numpy=False)
        old = _Hit(.8951, .5956, .35, 13.5, 479.5)
        cluster = _Cluster((old.x, old.y, old.z), old, (old,))
        # A 13.5 mm step puts the neighbour at prior row 471.3, above
        # the original eight-row strip. The raster belongs to the caller.
        data = [[2.]*640 for _ in range(480)]
        data[471][25] = .88578
        frame = _Measurement(True, {}, lateral=(cluster,), solid=False, depth_m=data)
        prior, _ = guard._associate(frame, intr, _Tracks(), None, 0., .72, .405)
        self.assertEqual(len(prior.lower_depth), 24)
        data[471][25] = 2.
        self.assertEqual(prior.lower_depth[-9][25], .88578)
        prior.approaches = [_Approach(old, -.1, cluster, old, 2, True, .05,
                                      moving_edge=old, free_space=True)]
        for surface in (.88578, 0.):  # proven stationary, then unresolved
            data[471][25] = surface
            prior.lower_depth = tuple(map(tuple, data[-24:]))
            p = _Hit(.9027, .5847, .35, 21.5, 476.5)
            other = _Cluster((p.x, p.y, p.z), p, (p,))
            self.assertTrue(guard._lateral_loss((other,), (), None, intr, 1/30, .405,
                                                .72, _Tracks(), prior))
        # The ego-compensated old world point is not a plateau on the
        # clipping intersection. Give it a matching ray and no other support.
        p = replace(old, x=old.x-.00185, y=old.y-.003, z=.3518)
        prior.lower_depth = ((.866,)*640,)*24
        other = _Cluster((p.x, p.y, p.z), p, (p,))
        self.assertTrue(guard._lateral_loss((other,), (), None, intr, 1/30, .0555,
                                            .72, _Tracks(), prior))
        # An exact repeat is ambiguous once the ego displacement is
        # large enough for a stationary neighbour to fill the same ray.
        for speed, lost in ((.0555, False), (.25, True)):
            depth = guard._optical.apply((old.x+speed/30, old.y, old.z))[2]
            prior.lower_depth = ((depth,)*640,)*24
            self.assertEqual(guard._lateral_loss((cluster,), (), None, intr, 1/30, speed,
                                                 .72, _Tracks(), prior), lost)

    def test_one_detached_view_prevents_wall_from_excusing_loss(self):
        guard = DepthGuard(use_numpy=False)
        intr = native_intrinsics(640, 480)
        old = _Hit(.8024, 0., .444, 310.5, 479.5)
        # The panel is coplanar and provides a full, connected 22 cm column.
        wall = _Wall(0., old.x, .447, .667, 350., 100., 540., .8, .9, 0.)
        upper = tuple(replace(old, z=.447+i*.02, v=475.-10*i) for i in range(12))
        self.assertTrue(guard._wall_support(old.x, 0., old.z, {0: upper}, wall))
        turn = True, SE2(0., 0., .001), lambda *args: wall, False
        with patch.object(guard, "_wall_turn", return_value=turn):
            for continuous in MODES:
                prior = _Tracks(near=[old], solid=False, timestamp_s=0.,
                                faces=frozenset([old]) if continuous else frozenset())
                frame = _Measurement(True, {}, solid=False, wall_points=upper)
                lost = guard._lost(upper, None, intr, 1/30, .65, 0., frame, _Tracks(), prior)
                self.assertEqual(lost, not continuous)

    def test_late_frame_uses_chronological_predecessor_without_rewinding(self):
        intr = self.strip
        for obstacle, evict in product(MODES, repeat=2):
            guard = DepthGuard(intrinsics=intr, use_numpy=False, bottom_edge_rows=2)
            guard._lock = Lock()
            clear = _Measurement(True, {})
            clipped = guard._scalar_hits(self.raster(38), .8, intr)
            predecessors = []
            associate = guard._associate

            def record(frame, intr, prior, pose, t, required, speed):
                if t == .02:
                    predecessors.append((prior.timestamp_s, guard._lock.locked()))
                return associate(frame, intr, prior, pose, t, required, speed)

            def publish(t, frame):
                return guard._update(t, t, .5, None, False, None, lambda _: (frame, intr))

            def delayed(_):
                self.assertFalse(publish(.01, clipped if obstacle else clear).stop)
                for tick in range(3, 12 if evict else 4):
                    self.assertFalse(publish(tick/100, clear).stop)
                return (clipped if obstacle else clear), intr

            publish(0., clear)
            with patch.object(guard, "_associate", record):
                d = guard._update(.02, .02, .5, None, False, None, delayed)
            self.assertEqual(d.status, "STOP_BLIND_LATCHED" if obstacle else "FAULT_STALE_DEPTH")
            self.assertEqual(guard.watchdog(.12).status, "STOP_BLIND_LATCHED" if obstacle else "CLEAR")
            self.assertEqual(guard._last_s, .11 if evict else .03)
            self.assertEqual(len(guard._history), 8 if evict else 3)
            if not evict:
                self.assertEqual(predecessors[-1], (.01, False))
            guard.reset("manual")
            self.assertFalse(guard._history)

    def test_missing_clipped_cluster_without_confirmed_motion(self):
        guard = DepthGuard(use_numpy=False)
        intr = native_intrinsics(640, 480)
        hit = _Hit(.8951, .605, .35, 8.5, 479.5)
        cluster = _Cluster((hit.x, hit.y, hit.z), hit, (hit,))
        clear = _Measurement(True, {})
        guard._update(.01, .01, 0., None, False, None, lambda _: (clear, intr))

        def overlap(_):
            guard._update(.03, .03, 0., None, False, None, lambda _: (clear, intr))
            return _Measurement(True, {}, lateral=(cluster,), solid=False), intr

        d = guard._update(.02, .02, 0., None, False, None, overlap)
        self.assertEqual(d.status, "STOP_BLIND_LATCHED")

    def test_floor_flank_needs_unchanged_foreground_and_background(self):
        guard = DepthGuard(use_numpy=False)
        intr = native_intrinsics(640, 480)
        old = _Hit(1.02243, -.08849, .80, 355.5, 245.5)
        for dc in (-1, 0, 1):
            data = [[2.]*640 for _ in range(480)]
            data[245][355] = data[246][355+dc] = .872
            data[244][355-dc] = 3.8547
            prior = _Tracks(near=[old])
            guard._remember_silhouettes(data, intr, prior)

            def matches():
                return guard._pause_depth_matches(data, old.u, old.v, .872, intr, old, prior)

            data[245][355] = 3.8230
            self.assertTrue(matches())
            data[245][355] = 3.79
            self.assertFalse(matches())
            data[245][355] = 3.8230
            data[244][355-dc] = 3.9
            self.assertFalse(matches())
            data[244][355-dc] = 3.8547
            data[246][355+dc] = 3.8
            self.assertFalse(matches())

    def test_unresolved_sliver_cannot_override_stationary_face_in_either_order(self):
        guard = DepthGuard(use_numpy=False)
        intr = native_intrinsics(640, 480)
        face = _Wall(.3, 1., .2, 1.6, 50., 10., 410., 1., 1.5, 0.)
        sliver = replace(face, normal=None, distance=None, left=411., right=412.)
        hits = [_Hit(1., y, .8, 320., 240.) for y in (-.1, 0., .1)]
        for sliver_first in MODES:
            def current(x, y, z):
                return sliver if (y == 0.) == sliver_first else face

            def previous(x, y, z):
                if current(x, y, z) == face:
                    return replace(face, normal=.300087)
                return replace(sliver, left=410.)

            prior = _Tracks(wall_strips={0: hits}, turning=True)
            tracks = _Tracks()
            with patch.object(guard, "_wall_view", side_effect=(current, previous)):
                turning, _, _, stationary = guard._wall_turn(hits, {0: hits}, intr, None, 0.,
                                                              tracks, prior)
            self.assertFalse(turning)
            self.assertTrue(stationary)
            self.assertEqual(tracks.wall, face)


class MissionV16Tests(unittest.TestCase):
    goal = ObservationPose("P", "mall", 1., 2., 0.)

    def test_motion_and_stop_intervals_must_be_strictly_disjoint(self):
        coarse = c_float(BASE+.040).value
        self.assertEqual(coarse, BASE+.0625)
        pairs = ((coarse, BASE+.060), (BASE+.080, coarse),
                 (BASE+.125, coarse))  # Adjacent binary32 intervals touch.
        for synthetic, motion_first, (stop, moving) in product(MODES, MODES, pairs):
            target = replace(self.goal, synthetic=synthetic, settle_time_s=0.)
            motion = MotionStatus(1, "MOVING", False, moving, synthetic=synthetic)
            stopped = MotionStatus(1, "STOPPED", True, stop, synthetic=synthetic)
            for cancel in MODES:
                mission = MissionFSM([target], synthetic=synthetic, clock=lambda: BASE)
                mission.start()
                mission.drain_commands()
                if cancel:
                    mission.replan(mapped=True, now_s=BASE+.010)
                    self.assertEqual(mission.drain_commands()[0].command_type, "CANCEL")
                stop_report = stopped if cancel else replace(stopped, state="SUCCEEDED")
                for sample in ((motion, stop_report) if motion_first else (stop_report, motion)):
                    mission.on_status(sample, received_at_s=BASE+.150)
                if cancel:
                    self.assertTrue(mission.cancel_pending_goal_id == 1 or
                                    "ESTOP_ESCALATION" in mission.active_inhibits)
                else:
                    self.assertEqual(mission.state, MotionState.MOVING)
                    mission.observe_pose(PoseSample(BASE+.15, 1., 2., 0., 1, synthetic=synthetic))
                    self.assertFalse(mission.complete_observation())
                self.assertFalse(any(c.command_type == "GOTO" for c in mission.drain_commands()))

    def test_pre_cancel_and_completed_goal_use_opposite_interval_ends(self):
        mission = MissionFSM([self.goal], clock=lambda: BASE)
        mission.start()
        moving = MotionStatus(1, "MOVING", False, BASE+.0625)
        mission.on_status(moving, received_at_s=BASE+.0625)
        mission.replan(mapped=True, now_s=BASE+.07)
        stopped = MotionStatus(1, "STOPPED", True, BASE+.08)
        self.assertFalse(mission.on_status(stopped, received_at_s=BASE+.08))
        self.assertTrue(mission.on_status(replace(stopped, timestamp_s=BASE+.10),
                                          received_at_s=BASE+.10))
        self.assertEqual(mission.active_goal_id, 2)

        goal = replace(self.goal, settle_time_s=0.)
        mission = MissionFSM([goal, goal], clock=lambda: BASE)
        mission.start()
        success = MotionStatus(1, "SUCCEEDED", True, BASE+.0625)
        self.assertTrue(mission.on_status(success, received_at_s=BASE+.0625))
        self.assertTrue(mission.observe_pose(PoseSample(BASE+.0625, 1., 2., 0., 1),
                                             received_at_s=BASE+.0625))
        self.assertTrue(mission.complete_observation())
        self.assertFalse(mission.on_status(replace(moving, timestamp_s=BASE+.060),
                                           received_at_s=BASE+.08))
        self.assertIn("ESTOP_ESCALATION", mission.active_inhibits)
        self.assertEqual([(c.command_type, c.goal_id) for c in mission.drain_commands()],
                         [("CANCEL", 2)])

    def test_lock_wait_does_not_reject_fresh_feedback_or_extend_heartbeat(self):
        for synthetic, wait in product(MODES, (.000001, .005)):
            clock = Mock(return_value=1000.)
            target = replace(self.goal, synthetic=synthetic)
            mission = MissionFSM([target], clock=clock, synthetic=synthetic)
            mission.start()
            for i in range(1, 11):
                receipt = 1000.+i/10
                clock.return_value = receipt + wait
                status = MotionStatus(1, "ACK" if i % 2 else "MOVING", False, receipt,
                                      synthetic=synthetic)
                self.assertTrue(mission.on_status(status, received_at_s=receipt))
                self.assertEqual(mission._status_s, receipt)
            mission.replan(mapped=True)
            clock.return_value = 1001.1 + wait
            self.assertTrue(mission.on_status(MotionStatus(1, "STOPPED", True, 1001.1,
                                                          synthetic=synthetic), received_at_s=1001.1))
            self.assertEqual(mission.active_goal_id, 2)
            self.assertFalse(mission.safety_latched)

    def test_adversarial_recheck_uptime_and_explicit_replay_divergence(self):
        req = RecheckRequest("r", "M02", "mall", 1, self.goal, (2., 2.), "通道占用")
        for uptime in (.09, .11, .14, .16):
            with patch("patrol_vn.mission_fsm.time.monotonic", return_value=uptime):
                mission = MissionFSM([self.goal])
                mission.request_recheck(req)
                mission.inhibit("pedestrian")
                self.assertTrue(mission.on_status(MotionStatus(1, "STOPPED", True, .1),
                                                  received_at_s=.1))
                mission.clear_inhibit("EXTERNAL")
                self.assertEqual(mission.resume().goal_id, 2)
                self.assertEqual(mission.active_recheck, req)
                aligned = MissionFSM([self.goal])
                aligned.start(uptime)
                self.assertTrue(aligned._monotonic_aligned)
                aligned.on_status(MotionStatus(1, "ACK", False, 0.), received_at_s=0.)
                self.assertTrue(aligned._monotonic_aligned)
                self.assertTrue(aligned.on_status(MotionStatus(1, "MOVING", False, .5),
                                                  received_at_s=.5))
                self.assertFalse(aligned._monotonic_aligned)
                self.assertTrue(aligned._explicit_clock_diverged)

    def test_unverified_ack_restarts_dwell_in_both_orders(self):
        for synthetic, ack_first in product(MODES, repeat=2):
            target = replace(self.goal, synthetic=synthetic)
            mission = MissionFSM([target, target], synthetic=synthetic, clock=lambda: 0.)
            mission.start()
            mission.drain_commands()
            success = MotionStatus(1, "SUCCEEDED", True, 0., synthetic=synthetic)
            mission.on_status(success)
            pose = PoseSample(0., 1., 2., 0., 1, synthetic=synthetic)
            for t in (0., .125, .25, .375):
                mission.observe_pose(replace(pose, timestamp_s=t), received_at_s=t)
            ack = MotionStatus(1, "ACK", False, .4375, synthetic=synthetic)
            success = replace(success, timestamp_s=.5)
            for report in ((ack, success) if ack_first else (success, ack)):
                mission.on_status(report, received_at_s=.5)
            for t in (.510, .710, .910, 1.009):
                self.assertFalse(mission.observe_pose(replace(pose, timestamp_s=t), received_at_s=t))
                self.assertEqual(mission.state, MotionState.SETTLING)
                self.assertFalse(mission.complete_observation())
                self.assertFalse(mission.drain_commands())
            self.assertTrue(mission.observe_pose(replace(pose, timestamp_s=1.011), received_at_s=1.011))

    def test_queued_command_deadline_is_checked_at_delivery(self):
        for explicit in MODES:
            clock = Mock(return_value=1000.)
            mission = MissionFSM([self.goal], clock=None if explicit else clock)
            mission.start(1000.)
            clock.return_value = 1001.001
            cancel, = mission.drain_commands(now_s=clock() if explicit else None)
            self.assertEqual((cancel.command_type, cancel.issued_at_s), ("CANCEL", clock()))
            self.assertEqual(mission.blockage_reason, "ack_timeout")


class StoreV16Tests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def http(self, store, path, expected, body=None, **options):
        # Exercise the real request codec without a port or a scheduling delay.
        with make_server(store, bind_and_activate=False, **options) as server:
            client, peer = socket.socketpair()
            with client, peer, patch.object(ConsoleHandler, "log_request"):
                conn = http.client.HTTPConnection("localhost")
                conn.sock = client
                if body is None:
                    conn.request("GET", "/api/" + path)
                else:
                    conn.request("POST", "/api/" + path, json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
                server.finish_request(peer, ("127.0.0.1", 0))
                with conn.getresponse() as response:
                    data = response.read()
                    self.assertEqual(response.status, expected, data)
                    return data

    def event(self, synthetic=True, scene="mall"):
        target = ObservationPose("P", scene, 1., 2., 0., settle_time_s=0., synthetic=synthetic)
        cap = CaptureBundle("before", 1., scene, "P", 0, "orig.png", None,
                            Pose2D(1., 2., 0.), 1, 1, "v1", True, .6, synthetic=synthetic,
                            intrinsics=native_intrinsics(64, 48))
        return PatrolEvent("M02", cap, "包裹占道" if scene == "river" else "通道占用",
                           target_xy_m=(2., 2.), loc_status="verified",
                           recheck_pose=target, synthetic=synthetic)

    def prepare(self, store, event):
        store.add(event)
        store.review(event.scene, event.event_id, "确认")
        if event.scene == "river":
            for step in RIVER_STEPS[1:]:
                store.river_step(event.event_id, step, 2.)
        return RecheckRequest("r", "M02", event.scene, 1, event.recheck_pose, event.target_xy_m,
                              event.category, synthetic=event.synthetic, map_epoch=1)

    def result(self, req, timestamp, image="after.png"):
        return RecheckResult(req.request_id, req.event_id, req.attempt_no, req.request_id,
                             image, "cleared", "visible", timestamp, synthetic=req.synthetic)

    def inspect(self, store, event, t):
        req = self.prepare(store, event)
        mission = store.mission
        pose = PoseSample(t, 1., 2., 0., 1, synthetic=req.synthetic)
        if req.scene == "river":
            mission.observe_pose(pose, received_at_s=t)
        self.assertEqual(store.request_recheck(req, now_s=t), "active")
        goto, = store.drain_commands()
        self.assertEqual(goto.goal_id, 1)
        success = MotionStatus(1, "SUCCEEDED", True, t, synthetic=req.synthetic)
        self.assertTrue(mission.on_status(success, received_at_s=t))
        self.assertTrue(mission.observe_pose(pose, received_at_s=t))
        return req

    def test_http_only_clock_reaches_every_persistence_failure(self):
        for synthetic, route in product(MODES, ("events", "review", "steps", "rechecks", "result")):
            with self.subTest(synthetic=synthetic, route=route):
                event = self.event(synthetic, "river" if route == "steps" else "mall")
                clock = Mock(return_value=1000.020)
                mission = MissionFSM([self.event(synthetic).recheck_pose], synthetic=synthetic)
                store = EventStore(self.root / f"{route}-{synthetic}.json", mission=mission)
                if route == "result":
                    req = self.inspect(store, event, 1000.)
                    path, body = "rechecks/r/result", asdict(self.result(req, 1000.01))
                else:
                    mission.start(1000.)
                    store.drain_commands()
                    if route == "events":
                        path, body = "events", event_to_dict(event)
                    elif route == "rechecks":
                        path, body = route, asdict(self.prepare(store, event))
                    else:
                        store.add(event)
                        path = f"events/{event.scene}/M02/{route}"
                        body = (dict(decision="确认") if route == "review" else
                                dict(action=RIVER_STEPS[1], time_s=2.))

                def disk_failure():
                    clock.return_value = 1000.045
                    raise OSError("disk full")

                with patch.object(store, "_save", disk_failure):
                    self.http(store, path, 500, body, clock=clock)
                self.assertIn("PERSISTENCE_FAULT", store.feedback().active_inhibits)
                cancel, = store.drain_commands()
                goal = 2 if route == "result" else 1
                self.assertEqual((cancel.command_type, cancel.goal_id, cancel.issued_at_s),
                                 ("CANCEL", goal, 1000.045))
                old = MotionStatus(goal, "STOPPED", True, 1000.035, synthetic=synthetic)
                self.assertFalse(mission.on_status(old, received_at_s=1000.05))
                self.http(store, "system/recover-persistence", 200, {}, clock=clock)
                self.assertIsNone(mission.resume(1000.05))
                self.assertTrue(mission.on_status(replace(old, timestamp_s=1000.055),
                                                  received_at_s=1000.055))
                self.assertEqual(mission.resume(1000.060).goal_id, goal+1)

    def test_river_command_loses_authority_at_sync_or_later_drain(self):
        for synthetic, delay in product(MODES, ("sync", "mission", "store")):
            event = self.event(synthetic, "river")
            mission = MissionFSM([event.recheck_pose], synthetic=synthetic, river_approved=True,
                                 river_fence=RiverFence((0., 0.), 0., .5))
            store = EventStore(self.root / f"{delay}-{synthetic}.json", mission=mission)
            req = self.inspect(store, event, 1000.)
            clock = Mock(return_value=1000.245)
            sync = store._sync_directory

            def delayed_sync():
                self.assertEqual(store.feedback().active_goal_id, 2)
                self.assertFalse(store.drain_commands(clock=clock))
                sync()
                if delay == "sync":
                    clock.return_value = 1000.260

            with patch.object(store, "_sync_directory", delayed_sync):
                store.finish_recheck(self.result(req, 1000.24), clock=clock)
            if delay == "sync":
                self.assertEqual(store.feedback().motion_state, MotionState.BLOCKED_HOLD)
            else:
                self.assertEqual(store.feedback().active_goal_id, 2)
                clock.return_value = 1000.260
            if delay == "mission":
                cancel, = mission.drain_commands(now_s=clock())
            else:
                cancel, = store.drain_commands(now_s=1000.245, clock=clock)
            self.assertEqual((cancel.command_type, cancel.goal_id, cancel.issued_at_s),
                             ("CANCEL", 2, 1000.260))
            self.assertEqual(store.feedback().motion_state, MotionState.BLOCKED_HOLD)
            self.assertIn("RIVER_GEOFENCE", store.feedback().active_inhibits)
            self.assertFalse(store.drain_commands())

    def test_live_activation_survives_late_submission_but_crash_needs_trusted_tick(self):
        for synthetic, restart in product(MODES, repeat=2):
            mission = MissionFSM(synthetic=synthetic)
            store = EventStore(self.root / f"activation-{synthetic}-{restart}.json", mission=mission)
            req = self.prepare(store, self.event(synthetic))
            mission.inhibit("wait", now_s=100.)
            self.assertEqual(store.request_recheck(req, now_s=100.), "queued")
            mission.clear_inhibit("EXTERNAL")
            mission.resume(105.5)
            self.assertIn("r", mission._recheck_activated)
            self.assertEqual(mission._recheck_since_s["r"], 105.5)
            if restart:
                store = EventStore(store.path)
                self.assertIn("r", store._needs_recovery_tick)
                self.assertNotIn("r", store.mission._recheck_activated)
                self.assertFalse(store.mission.can_finish_recheck(self.result(req, 106.), now_s=106.))
            for t, expected in ((105., 409), (106., 409 if restart else 200)):
                self.http(store, "rechecks/r/result", expected, asdict(self.result(req, t)),
                          clock=lambda: 106.1)
            self.assertEqual(json.loads(store.path.read_text())["dispatched_s"]["r"],
                             106.1 if restart else 105.5)
            if restart:
                store.finish_recheck(self.result(req, 106.2), now_s=106.2)
            self.assertEqual(store.get("mall", "M02").work_order.status, "销项")

    def test_parent_reentry_and_physical_aliases_share_one_evidence_identity(self):
        root = self.root / "smoke"
        root.mkdir()
        (root / "rgb.png").write_bytes(b"evidence")
        (root / "link.png").symlink_to("rgb.png")
        (root / "escape.png").symlink_to("../outside.png")
        (self.root / "outside.png").write_bytes(b"outside")
        for http in MODES:
            store = EventStore(self.root / f"alias-{http}.json", image_root=None if http else root)
            first = self.prepare(store, self.event())
            store.request_recheck(first, now_s=10.)
            store.finish_recheck(replace(self.result(first, 11., "rgb.png"), outcome="still_abnormal"),
                                 now_s=11., image_root=root)
            second = replace(first, request_id="next", attempt_no=2)
            store.request_recheck(second, now_s=12.)
            for alias in ("../smoke/rgb.png", "sub/../../smoke/rgb.png", r"..\smoke\rgb.png",
                          "link.png", "escape.png", "./rgb.png", "sub/../rgb.png"):
                result = self.result(second, 13., alias)
                if http:
                    self.http(store, "rechecks/next/result", 409, asdict(result),
                              image_root=root, clock=lambda: 13.)
                else:
                    with self.assertRaises(Conflict):
                        store.finish_recheck(result, now_s=13.)
            for alias in ("../smoke/rgb.png", "%2e%2e%2fsmoke%2frgb.png", "escape.png"):
                self.http(store, "evidence?ref=" + alias, 404, image_root=root)
            self.assertEqual(self.http(store, "evidence?ref=rgb.png", 200, image_root=root),
                             b"evidence")
            store.finish_recheck(self.result(second, 13.), now_s=13.)

    def test_caller_driven_queue_uses_activation_after_live_or_restored_hold(self):
        for restart in MODES:
            store = EventStore(self.root / f"held-{restart}.json")
            req = self.prepare(store, self.event())
            store.mission.inhibit("hold", now_s=100.)
            self.assertEqual(store.request_recheck(req), "queued")
            self.assertEqual(json.loads(store.path.read_text())["awaiting_activation"], ["r"])
            if restart:
                mission = MissionFSM()
                mission.inhibit("hold", now_s=104.)
                store = EventStore(store.path, mission=mission)
            store.mission.clear_inhibit("EXTERNAL")
            store.mission.resume(105.5)
            store.finish_recheck(self.result(req, 106.), now_s=106.1)
            self.assertEqual(json.loads(store.path.read_text())["dispatched_s"]["r"], 105.5)

    def test_rounded_capture_cannot_cross_dispatch_at_any_time_origin(self):
        cases = ((BASE+.032, BASE+.050), (1000.000040, 1000.000050),
                 (1.00000008, 1.00000009))
        for synthetic, (sample, dispatch) in product(MODES, cases):
            store = EventStore(self.root / f"precision-{synthetic}-{dispatch}.json")
            event = self.event(synthetic)
            req = self.prepare(store, event)
            store.request_recheck(req, now_s=dispatch)
            rounded = c_float(sample).value
            self.assertGreater(rounded, dispatch)
            values = [rounded]
            if True in BACKENDS:
                import numpy as np
                values.append(np.float32(sample))
            for stamp in values:
                cap = replace(event.original_capture, mission_mode="RECHECK", parent_event_id="M02",
                              recheck_request_id="r", timestamp_s=stamp, capture_id="new",
                              image_ref="new.png")
                pipe = VisionPipeline(calibration=None if synthetic else chest_d435().matrix)
                result = pipe.process(cap, [], recheck=req, target_visible=True).recheck_result
                self.assertEqual(result._time_half_ulp_s, cap._time_half_ulp_s)
                self.assertLess(_earliest_result_time_s(result), dispatch)
                self.assertFalse(store.mission.can_finish_recheck(result, now_s=rounded))
                with self.assertRaises(Conflict):
                    store.finish_recheck(result, now_s=rounded)
                self.http(store, "rechecks/r/result", 409, asdict(result), clock=lambda: rounded)
            if True in BACKENDS:
                exact_cap = replace(cap, timestamp_s=np.float64(rounded))
                result = pipe.process(exact_cap, [], recheck=req, target_visible=True).recheck_result
                self.assertTrue(result._time_exact_f64)
                self.assertTrue(store.mission.can_finish_recheck(result, now_s=rounded))
            valid = self.result(req, dispatch)
            self.assertTrue(store.mission.can_finish_recheck(valid, now_s=rounded))
            self.http(store, "rechecks/r/result", 200, asdict(valid), clock=lambda: rounded)

    def test_inspection_and_river_workflow_are_independent_capture_bounds(self):
        event = self.event()
        mission = MissionFSM([event.recheck_pose], clock=lambda: BASE)
        store = EventStore(self.root / "inspection.json", mission=mission)
        req = self.prepare(store, event)
        store.request_recheck(req, now_s=BASE)
        t = BASE+.05
        mission.on_status(MotionStatus(1, "SUCCEEDED", True, t), received_at_s=t)
        self.assertTrue(mission.observe_pose(PoseSample(t, 1., 2., 0., 1), received_at_s=t))
        with self.assertRaises(Conflict):
            store.finish_recheck(self.result(req, BASE+.0625), now_s=BASE+.08)
        store.finish_recheck(self.result(req, BASE+.080), now_s=BASE+.08)

        river = EventStore(self.root / "workflow.json")
        event = self.event(scene="river")
        river.add(event)
        river.review("river", "M02", "确认")
        for action in RIVER_STEPS[1:]:
            river.river_step("M02", action, t)
        req = replace(req, scene="river", expected_category=event.category,
                      recheck_pose=event.recheck_pose)
        river.request_recheck(req, now_s=BASE)
        with self.assertRaises(Conflict):
            river.finish_recheck(self.result(req, BASE+.0625), now_s=BASE+.08)
        river.finish_recheck(self.result(req, BASE+.080), now_s=BASE+.08)
