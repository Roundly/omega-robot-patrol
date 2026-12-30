"""Round-8 depth, goal handover, settling and designated recheck regressions."""
from concurrent.futures import ThreadPoolExecutor
from ctypes import c_float
from dataclasses import asdict, replace
import http.client
import importlib.util
from itertools import product
import json
import math
from pathlib import Path
import socket
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from patrol_vn.console import ConsoleHandler
from patrol_vn.contracts import (CaptureBundle, Intrinsics, MotionState, MotionStatus,
                                 ObservationPose, Pose2D, PoseSample, RecheckRequest)
from patrol_vn.depth_guard import DepthGuard, _Hit, _Measurement, _Tracks, native_intrinsics
from patrol_vn.event_store import Conflict, EventStore, event_to_dict, request_from_dict
from patrol_vn.geo import PoseBuffer, SE2, chest_d435
from patrol_vn.mission_fsm import MissionFSM
from patrol_vn.vision_pipeline import Detection, ReplayDetector, VisionPipeline


HAS_NUMPY = importlib.util.find_spec("numpy") is not None
BACKENDS = (False, True) if HAS_NUMPY else (False,)
GROUND = [(2., y, 0.) for y in (-.4, 0., .4)]


class DepthV10Tests(unittest.TestCase):
    def test_innermost_edge_within_velocity_gate(self):
        # The static cluster has a minimum at 570 mm throughout. After two
        # 6 mm steps, a pixel at 622 mm fits the prediction exactly. The
        # exposed constituent can reach 611 mm, but not jump to 591 mm.
        for backend, posed, side, inner in product(BACKENDS, (False, True), (-1, 1), (False, True)):
            with self.subTest(numpy=backend, pose=posed, side=side, inner=inner):
                guard = DepthGuard(use_numpy=backend)
                for i, edge in enumerate((.640, .634, .628, .622, None)):
                    t = i/30
                    x = .950-.25*t
                    pose = Pose2D(.25*t, 0., 0.) if posed else None
                    points = [(x+.011, side*(.570+.008*j), .35) for j in range(13)]
                    if edge is not None:
                        points.append((x, side*edge, .35))
                    if i == 3:
                        points.append((x, side*.591, .35))
                        if inner:
                            points.append((x, side*.611, .35))
                    decision = guard.process_points(GROUND+points, timestamp_s=t, now_s=t,
                                                    speed_mps=.25, pose=pose)
                    if i == 3:
                        track, = guard._tracks.approaches
                        self.assertEqual(track.moving_edge.y, side*(.611 if inner else .622))
                        self.assertEqual(track.approaching, inner)
                    self.assertEqual(decision.status, "STOP_BLIND_LATCHED"
                                     if inner and i == 4 else "CLEAR")

    def test_z_jitter_requires_two_solid_rasters_and_no_descent(self):
        intr = native_intrinsics(640, 480)
        old = _Hit(.74, 0., .5, 320., 479.5)
        for before, after, descending, dz in product((False, True), (False, True),
                                                     (False, True), (.00052, .002, .00201)):
            with self.subTest(before=before, after=after, descending=descending, dz=dz):
                guard = DepthGuard(use_numpy=False)
                prior = _Tracks(near=[old], timestamp_s=0., solid=before,
                                descending={old} if descending else set())
                new = replace(old, z=old.z+dz)
                frame = _Measurement(True, {guard._cell(new.x, new.y, new.z): new},
                                     clipped=True, solid=after)
                tracks = _Tracks(near=[new], timestamp_s=.1, solid=after)
                lost = guard._lost([new], None, intr, .1, .65, 0., frame, tracks, prior)
                self.assertEqual(lost, not (before and after and not descending and dz <= .002))

    def test_turn_range_rounding_requires_a_solid_face_with_measurable_scatter(self):
        intr = native_intrinsics(640, 480)
        guard = DepthGuard(use_numpy=False)
        points = [_Hit(.70, .01*j, z, 320.-6*j, v)
                  for z, v in ((.54, 479.5), (.60, 420.5)) for j in range(-10, 11)]
        before = guard._wall_patch(points, intr)
        yaw = math.radians(1)
        # A shallow turn can produce only 0.08 mm of scatter while the
        # independently rounded plane distances differ by 0.61 mm.
        after = replace(before, normal=yaw, distance=.70061, residual=.00008)
        for solid, wall, delta, ok in (
                (True, after, None, True), (False, after, None, False),
                (True, replace(after, residual=0.), None, False),
                (True, replace(after, distance=.7011), None, False),
                (True, after, SE2(.001, 0., yaw), False)):
            with self.subTest(solid=solid, wall=wall, delta=delta):
                self.assertEqual(guard._patch_turn(before, wall, intr, delta, False, solid=solid)[0], ok)

    def test_pause_does_not_excuse_translation_or_new_loss(self):
        # The hidden return was previously rotated below the camera.
        # The visible bottom return has a neighbour within the normal
        # matching radius that must not hide its disappearance at rest.
        hidden = _Hit(.70, -.25, .5, 480., 500.)
        visible = [(.74, 0., .5), (.74, .04, .5)]
        for backend, cause in product(BACKENDS, ("speed", "odometry", "missing", "replaced",
                                                 "descending", "unchanged", "no_wall")):
            with self.subTest(numpy=backend, cause=cause):
                guard = DepthGuard(use_numpy=backend)
                pose = None if cause == "no_wall" else Pose2D(0., 0., 0.)
                first = guard.process_points(GROUND+visible, timestamp_s=0., now_s=0., pose=pose)
                self.assertEqual(first.status, "STOP_OBSTACLE")
                guard._tracks.occluded[guard._cell(hidden.x, hidden.y, hidden.z)] = hidden
                points = list(visible)
                if cause in ("missing", "replaced", "descending"):
                    points.pop(0)
                    if cause == "descending":
                        guard._tracks.descending.add(next(p for p in guard._near if p.y == 0.))
                    if cause != "missing":
                        points.append((.74, .22, .5))
                if cause == "odometry":
                    pose = Pose2D(.001, 0., 0.)
                decision = guard.process_points(GROUND+points, timestamp_s=.1, now_s=.1,
                                                speed_mps=.01 if cause == "speed" else 0., pose=pose)
                self.assertEqual(decision.status, "STOP_OBSTACLE" if cause == "unchanged"
                                 else "STOP_BLIND_LATCHED")

    def test_without_odometry_only_stationary_wall_can_sustain_hold(self):
        hidden = _Hit(.70, -.25, .5, 480., 500.)
        for backend, shift in product(BACKENDS, (0., .0005, .003)):
            with self.subTest(numpy=backend, shift=shift):
                guard = DepthGuard(use_numpy=backend)
                for i in range(2):
                    wall = [(1.+i*shift, .025*j, .46+.02*k)
                            for j in range(-10, 11) for k in range(23)]
                    d = guard.process_points(GROUND+wall, timestamp_s=i/10, now_s=i/10)
                    if i == 0:
                        self.assertEqual(d.status, "CLEAR")
                        guard._tracks.occluded[guard._cell(hidden.x, hidden.y, hidden.z)] = hidden
                self.assertEqual(d.status, "STOP_OBSTACLE" if shift < .002 else "STOP_BLIND_LATCHED")
                self.assertEqual(bool(guard._tracks.occluded), shift < .002)


@unittest.skipUnless(HAS_NUMPY and importlib.util.find_spec("mujoco"), "optional MuJoCo and NumPy")
class SimulatorV10Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root = Path(__file__).resolve().parents[1]
        with patch.object(sys, "path", [str(root), *sys.path]):
            from scripts import verify_mujoco_acceptance
        cls.sim = verify_mujoco_acceptance

    def replay(self, world, frames, *, speed=0., hz=30):
        """Share each raster measurement across independent pose and calibration histories."""
        camera = replace(chest_d435(), calibrated=True)
        guards = {(backend, mm, synthetic, posed):
                  DepthGuard(camera=camera, synthetic=synthetic, intrinsics=world.intr,
                             use_numpy=backend, require_vectorized=backend)
                  for backend, mm, synthetic, posed in product((False, True), repeat=4)}
        for i, yaw in frames:
            t = i/hz
            x = speed*t
            self.assertEqual(world.place(x, yaw=yaw)[1], 0)
            depth = world.depth()
            for mm, raster in ((False, depth), (True, self.sim.depth_mm(depth))):
                for backend in BACKENDS:
                    sensor = guards[backend, mm, True, False]
                    measure = sensor._vector_hits if backend else sensor._scalar_hits
                    reading = measure(raster if backend else raster.tolist(), .65, world.intr)
                    self.assertTrue(reading.valid)
                    for synthetic, posed in product((False, True), repeat=2):
                        guard = guards[backend, mm, synthetic, posed]
                        pose = Pose2D(x, 0., yaw) if posed else None
                        decision = guard._update(t, t, speed, None, False, pose,
                                                 lambda _: (reading, world.intr))
                        self.assertEqual(decision.synthetic, synthetic)
                        context = dict(frame=i, yaw=yaw, mm=mm, numpy=backend,
                                       synthetic=synthetic, posed=posed)
                        yield context, guard._tracks, decision

    def test_angled_crossings_behind_static_minimum(self):
        self.assertIn("test_v10_closure", self.sim.CLOSURE_MODULES)
        for side, (speed, y0) in product((-1, 1), ((.45, .657), (.65, .755))):
            with self.subTest(side=side, speed=speed):
                world = self.sim.World(oblique_deg=side*45, oblique_height_m=.35,
                                       upper_box=(1.236918831, side*.610, .175),
                                       upper_size=(.21, .04, .175))

                def frames():
                    for i in range(10, 17):
                        world.data.mocap_pos[0] = (.833, side*(y0-speed*i/30), .175)
                        yield i, 0.

                for context, tracks, d in self.replay(world, frames(), speed=.25):
                    with self.subTest(**context):
                        i = context["frame"]
                        self.assertEqual(d.status, "STOP_BLIND_LATCHED" if i == 16 else "CLEAR")
                        if i != 15:
                            continue
                        tr, = tracks.approaches
                        self.assertTrue(tr.approaching)
                        self.assertGreaterEqual(abs(tr.anchor.y)-abs(tr.moving_edge.y), .025)
                        self.assertAlmostEqual(abs(tr.cluster.edge.y), .570, delta=.001)
                        self.assertAlmostEqual(abs(tr.moving_edge.y), .59162 if speed == .45
                                               else .58962, delta=.001)

    def test_short_wall_top_and_shallow_turn_in_both_directions(self):
        for distance, angles in ((.55, (0, 1)), (.70, (0, -1, 0))):
            world = self.sim.World(wall=(.60, distance))
            for context, tracks, d in self.replay(world, enumerate(map(math.radians, angles))):
                with self.subTest(distance=distance, **context):
                    self.assertTrue(tracks.solid)
                    self.assertEqual(d.status, "STOP_OBSTACLE")

    def test_paused_post_retains_hidden_samples_until_turn_resumes(self):
        for side in (-1, 1):
            world = self.sim.World(wall=(1.60, 1.), post=(.65, side*.72, .4))
            frames = enumerate(math.radians(side*a) for a in (54, 55, 55, 55, 56))
            for context, tracks, d in self.replay(world, frames, hz=10):
                with self.subTest(**context):
                    self.assertEqual(d.status, "STOP_OBSTACLE")
                    if context["frame"] in (1, 2, 3):
                        self.assertTrue(tracks.occluded)
                        self.assertEqual(tracks.turning, context["frame"] == 1)


class MissionV10Tests(unittest.TestCase):
    base = 1_000_000.
    stop = ObservationPose("P", "mall", 1., 2., 0.)

    def start_goal(self):
        mission = MissionFSM([self.stop, replace(self.stop, waypoint_id="Q")])
        goal = mission.start(self.base).goal_id
        mission.drain_commands()
        return mission, goal

    def cancelled(self, standstill, terminal="STOPPED"):
        mission, goal = self.start_goal()
        moving = MotionStatus(goal, "MOVING", False, self.base + .015)
        self.assertTrue(mission.on_status(moving, received_at_s=moving.timestamp_s))
        mission.inhibit("blind", self.base + .050, source="DEPTH_BLIND")
        self.assertEqual([c.command_type for c in mission.drain_commands()], ["CANCEL"])
        stop = MotionStatus(goal, terminal, True, standstill)
        self.assertTrue(mission.on_status(stop, received_at_s=max(standstill, self.base + .070)))
        self.assertEqual(mission.state, MotionState.YIELDING)
        self.assertIsNone(mission.cancel_pending_goal_id)
        return mission, stop

    def test_cancel_restores_original_deadline_even_if_motion_arrives_after_timeout(self):
        # The whole binary32 tick must be later than the +50 ms CANCEL.
        stamp = c_float(self.base + .110).value
        self.assertEqual(stamp, c_float(self.base + .130).value)
        for late in (False, True):
            with self.subTest(late=late):
                mission, stop = self.cancelled(stamp)
                moving = replace(stop, state="MOVING", standstill_verified=False)
                receipt = self.base + (1.051 if late else .130)
                self.assertFalse(mission.on_status(moving, received_at_s=receipt))
                self.assertEqual(mission.cancel_pending_goal_id, stop.goal_id)
                self.assertEqual(mission._cancel_issued_s, self.base + .050)
                self.assertEqual(mission._pre_cancel_stamp_s, self.base + .015)
                self.assertIn("CANCEL_PENDING", mission.active_inhibits)
                if not late:
                    self.assertEqual(mission.state, MotionState.CANCEL_PENDING)
                    for i in range(2, 21):
                        report = replace(moving, timestamp_s=self.base + i / 16)
                        self.assertFalse(mission.on_status(report, received_at_s=report.timestamp_s))
                        if i == 17:  # 1.0625 s, before a restarted timeout could fire
                            self.assertEqual(mission.state, MotionState.FAULT)
                self.assertEqual(mission.state, MotionState.FAULT)
                self.assertEqual(mission.active_inhibits["ESTOP_ESCALATION"], "cancel_timeout")
                self.assertTrue(mission.clear_inhibit("DEPTH_BLIND"))
                self.assertIsNone(mission.resume())
                self.assertFalse(mission.drain_commands())

    def test_cancel_repeated_contradictions_need_strictly_newer_stop(self):
        vetoes = (("MOVING", True), ("MOVING", False), ("ACK", False), ("SUCCEEDED", False),
                  ("CANCELLED", False), ("ABORTED", False), ("STOPPED", False))
        for terminal, (state, verified), offset in product(
                ("CANCELLED", "ABORTED", "STOPPED"), vetoes, (0., .005)):
            with self.subTest(terminal=terminal, state=state, verified=verified, offset=offset):
                mission, stop = self.cancelled(self.base + .055, terminal)
                self.assertTrue(mission.clear_inhibit("DEPTH_BLIND"))
                stamp = stop.timestamp_s + offset
                veto = MotionStatus(stop.goal_id, state, verified, stamp)
                self.assertFalse(mission.on_status(veto, received_at_s=stamp))  # queued
                self.assertIsNone(mission.resume())
                self.assertFalse(mission.on_status(replace(stop, timestamp_s=stamp)))
                newer = self.base + .100
                self.assertFalse(mission.on_status(replace(veto, timestamp_s=newer),
                                                   received_at_s=newer))
                self.assertFalse(mission.on_status(veto))
                self.assertFalse(mission.on_status(replace(stop, timestamp_s=newer)))
                fresh = replace(stop, timestamp_s=self.base + .1875)
                self.assertTrue(mission.on_status(fresh, received_at_s=fresh.timestamp_s))
                self.assertFalse(mission.on_status(veto))  # now genuinely older
                self.assertEqual(mission.resume().goal_id, stop.goal_id + 1)

    def test_contradiction_never_demotes_fault_or_blocked_hold(self):
        for state in (MotionState.FAULT, MotionState.BLOCKED_HOLD):
            with self.subTest(state=state):
                mission, stop = self.cancelled(self.base + .060)
                if state == MotionState.FAULT:
                    mission.invalidate_map(2)
                else:
                    mission.replan(failure="blocked")
                before = dict(mission.active_inhibits)
                self.assertFalse(mission.on_status(replace(stop, standstill_verified=False)))
                self.assertEqual(mission.state, state)
                self.assertEqual(mission.active_inhibits,
                                 dict(before, CANCEL_PENDING="awaiting_verified_standstill"))

    def test_cancelled_motion_halts_replacement_even_during_its_own_cancel(self):
        for phase, offset in product(("active", "undelivered", "cancelling"), (0., .01)):
            with self.subTest(phase=phase, offset=offset):
                mission, goal = self.start_goal()
                tick = self.base + .01
                mission.replan(mapped=True, now_s=tick)
                mission.drain_commands()
                self.assertTrue(mission.on_status(MotionStatus(goal, "CANCELLED", True, tick)))
                self.assertEqual(mission.active_goal_id, goal + 1)
                if phase != "undelivered":
                    self.assertEqual([c.goal_id for c in mission.drain_commands()], [goal + 1])
                if phase == "cancelling":
                    mission.inhibit("pause")
                moving = MotionStatus(goal, "MOVING", False, tick + offset)
                self.assertFalse(mission.on_status(moving, received_at_s=moving.timestamp_s))
                self.assertEqual(mission.state, MotionState.FAULT)
                self.assertEqual(mission.active_inhibits["ESTOP_ESCALATION"],
                                 "cancelled_goal_still_moving")
                self.assertEqual(mission.cancel_pending_goal_id, goal + 1)
                self.assertEqual([(c.command_type, c.goal_id) for c in mission.drain_commands()],
                                 [("CANCEL", goal + 1)])

    def test_older_or_untrusted_motion_cannot_revoke_cancel(self):
        mission, stop = self.cancelled(self.base + .060)
        motion = replace(stop, state="MOVING", standstill_verified=False)
        for handover in (False, True):
            if handover:
                mission.clear_inhibit("DEPTH_BLIND")
                mission.resume()
            before = mission.feedback()
            for bad in (replace(motion, timestamp_s=self.base + .055),
                        replace(motion, synthetic=False), replace(motion, timestamp_s=self.base + .2),
                        replace(motion, goal_id=99), stop):
                self.assertFalse(mission.on_status(bad, received_at_s=self.base + .080))
                self.assertEqual(mission.feedback(), before)

    def pose(self, mission, elapsed):
        sample = PoseSample(self.base + elapsed, 1., 2., 0., 1)
        return mission.observe_pose(sample, received_at_s=sample.timestamp_s)

    def test_intervening_motion_restarts_settlement_without_heartbeat(self):
        vetoes = (("MOVING", False), ("MOVING", True), ("SUCCEEDED", False), ("STOPPED", False))
        stamps = (self.base, c_float(self.base + .375).value, self.base + .44)
        for inspecting, (state, verified), stamp in product((False, True), vetoes, stamps):
            with self.subTest(inspecting=inspecting, state=state, verified=verified, stamp=stamp):
                mission, goal = self.start_goal()
                success = MotionStatus(goal, "SUCCEEDED", True, self.base)
                self.assertTrue(mission.on_status(success))
                for elapsed in (0., .125, .25, .375):
                    self.assertFalse(self.pose(mission, elapsed))
                watermark = self.base + .5
                self.assertTrue(mission.on_status(replace(success, timestamp_s=watermark),
                                                  received_at_s=watermark))
                if inspecting:
                    self.assertTrue(self.pose(mission, .5))
                veto = MotionStatus(goal, state, verified, stamp)
                self.assertFalse(mission.on_status(veto, received_at_s=self.base + .51))
                self.assertEqual(mission.state, MotionState.SETTLING)
                self.assertEqual(mission._status_s, watermark)
                half_tick = .03125 if c_float(stamp).value == stamp else 0.
                self.assertEqual(mission._active_motion_stamp_s, stamp + half_tick)
                self.assertIsNone(mission._inspection_s)
                self.assertFalse(self.pose(mission, .49))
                self.assertIsNone(mission._settled_since)
                for elapsed in (.52, .645, .77, .895, 1.019):
                    self.assertFalse(self.pose(mission, elapsed))
                    self.assertFalse(mission.complete_observation())
                self.assertFalse(mission.drain_commands())
                self.assertTrue(self.pose(mission, 1.02))
                self.assertTrue(mission.complete_observation())
                self.assertEqual([c.goal_id for c in mission.drain_commands()], [goal + 1])
                self.assertIsNone(mission._standstill_started_stamp_s)
                self.assertIsNone(mission._settle_after_s)

    def test_motion_before_current_standstill_cannot_interrupt_settlement(self):
        mission, goal = self.start_goal()
        success = MotionStatus(goal, "SUCCEEDED", True, self.base + .2)
        self.assertTrue(mission.on_status(success, received_at_s=success.timestamp_s))
        self.assertFalse(self.pose(mission, .2))
        self.assertFalse(self.pose(mission, .45))
        heartbeat = replace(success, state="STOPPED", timestamp_s=self.base + .5)
        self.assertTrue(mission.on_status(heartbeat, received_at_s=heartbeat.timestamp_s))
        for state in ("MOVING", "STOPPED", "SUCCEEDED", "CANCELLED"):
            old = MotionStatus(goal, state, False, self.base + .19)
            self.assertFalse(mission.on_status(old))
        self.assertTrue(self.pose(mission, .7))
        self.assertTrue(mission.complete_observation())

    def test_intervening_motion_on_first_pose_or_standstill_tick(self):
        # Controller and pose streams can lead each other within allowed skew.
        for standstill, first_pose in ((.20, .25), (.25, .20)):
            with self.subTest(standstill=standstill, first_pose=first_pose):
                mission, goal = self.start_goal()
                success = MotionStatus(goal, "SUCCEEDED", True, self.base + standstill)
                self.assertTrue(mission.on_status(success, received_at_s=self.base + .20))
                self.assertFalse(self.pose(mission, first_pose))
                newer = replace(success, timestamp_s=self.base + .375)
                self.assertTrue(mission.on_status(newer, received_at_s=newer.timestamp_s))
                moving = MotionStatus(goal, "MOVING", False, self.base + .20)
                self.assertFalse(mission.on_status(moving))
                self.assertIsNone(mission._settled_since)
                self.assertFalse(self.pose(mission, .375))
                self.assertFalse(mission.on_status(moving))  # outside the restarted window
                self.assertFalse(self.pose(mission, .625))
                self.assertTrue(self.pose(mission, .875))


class ReclassifiedRecheckTests(unittest.TestCase):
    depth = ((2.,) * 100,) * 100
    original = Detection("通道占用")
    reviewed = Detection("杂物堆放")
    distant = Detection("通道占用", (.70, .4, .90, .6))

    def parent(self, synthetic=True):
        frame = CaptureBundle("before", 0., "mall", "P1", 0, "before.jpg", None,
                              Pose2D(0., 0., 0.), 1, 1, "v1", True, .6, synthetic=synthetic,
                              intrinsics=Intrinsics(50, 50, 50, 50, 100, 100))
        pipe = VisionPipeline(calibration=None if synthetic else chest_d435().matrix)
        event, = pipe.process(frame, [self.original], depth_m=self.depth).events
        self.assertEqual(event.loc_status, "verified")
        return replace(event, event_id="M02")

    @staticmethod
    def request(event):
        return RecheckRequest("r", event.event_id, event.scene, 1, event.recheck_pose,
                              event.target_xy_m, event.category, synthetic=event.synthetic)

    def api(self, store, path, body=None, status=200):
        # Exercise the HTTP handler and JSON codec without opening a listening port.
        client, peer = socket.socketpair()
        with client, peer, patch.object(ConsoleHandler, "log_request"):
            conn = http.client.HTTPConnection("localhost")
            conn.sock = client
            if body is None:
                conn.request("GET", "/api/" + path)
            else:
                conn.request("POST", "/api/" + path, json.dumps(body).encode(),
                             {"Content-Type": "application/json"})
            ConsoleHandler(peer, ("127.0.0.1", 0), SimpleNamespace(store=store))
            with conn.getresponse() as response:
                raw = response.read()
                self.assertEqual(response.status, status, raw)
                return json.loads(raw)

    def test_m02_console_to_settled_capture_and_durable_result(self):
        scenarios = (
            ([self.original], "still_abnormal", "退回整改"),
            ([self.reviewed], "still_abnormal", "退回整改"),
            ([], "cleared", "销项"),
            ([self.distant], "cleared", "销项"),
        )
        modes = product((False, True), (False, True), (False, True), scenarios)
        for synthetic, asynchronous, history, (rows, outcome, status) in modes:
            with self.subTest(synthetic=synthetic, asynchronous=asynchronous, history=history,
                              rows=rows), tempfile.TemporaryDirectory() as directory:
                event = self.parent(synthetic)
                mission = MissionFSM([event.recheck_pose], synthetic=synthetic, map_epoch=1)
                store = EventStore(Path(directory) / "ledger.json", mission=mission)
                self.api(store, "events", event_to_dict(event))
                self.api(store, "events/mall/M02/review", dict(decision="改判", category="杂物堆放"))
                request = asdict(self.request(store.get("mall", "M02")))
                del request["original_category"]  # Legacy console payload.
                posted = self.api(store, "rechecks", request)
                self.assertEqual(posted["status"], "active")
                self.assertEqual(self.api(store, "rechecks/r"), posted)
                bound = request_from_dict(posted["request"])
                self.assertEqual((bound.expected_category, bound.original_category, bound.map_epoch),
                                 ("杂物堆放", "通道占用", 1))
                self.assertEqual(mission.active_recheck, bound)
                self.assertEqual(self.api(store, "rechecks", asdict(bound)), posted)
                self.api(store, "rechecks", dict(request, original_category="杂物堆放"), 409)
                goal, = store.drain_commands()
                self.assertTrue(mission.on_status(
                    MotionStatus(goal.goal_id, "SUCCEEDED", True, .25, synthetic=synthetic),
                    received_at_s=.25))
                poses = PoseBuffer()
                for stamp in (.25, .5, .75):
                    pose = PoseSample(stamp, 0., 0., 0., 1, synthetic=synthetic)
                    poses.add(pose)
                    mission.observe_pose(pose, received_at_s=stamp)
                shot = replace(event.original_capture, capture_id="after", image_ref="after.jpg",
                               **mission.capture_context(.751, poses))
                detector = ReplayDetector({"after": rows}, synthetic=synthetic)
                pipe = VisionPipeline(detector, calibration=None if synthetic else chest_d435().matrix)
                context = dict(depth_m=self.depth, recheck=bound, target_visible=True)
                prior = store.events() if history else ()
                if asynchronous:
                    with ThreadPoolExecutor(1) as executor:
                        result = pipe.submit(executor, shot, **context).result(existing_events=prior)
                else:
                    result = pipe.process(shot, existing_events=prior, **context)
                check = result.recheck_result
                self.assertEqual(check.outcome, outcome)
                self.assertEqual(check.reason, "target_detected" if outcome == "still_abnormal"
                                 else "visible_target_area_clear")
                self.assertFalse(result.merged_event_ids)
                if rows == [self.distant]:
                    new, = result.events
                    self.assertEqual(new.category, "通道占用")
                    self.assertGreater(math.dist(event.target_xy_m, new.target_xy_m), 1.)
                    self.api(store, "events", event_to_dict(new))
                else:
                    self.assertFalse(result.events)
                closed = self.api(store, "rechecks/r/result", asdict(check))
                self.assertEqual(closed["work_order"]["status"], status)
                self.assertEqual(mission.get_recheck_result("r"), check)
                self.assertIsNone(mission.active_recheck)
                loaded = EventStore(store.path)
                self.assertEqual(len(loaded.events()), 1 + len(result.events))
                self.assertEqual(loaded.recheck("r")["request"], bound)
                self.assertEqual(loaded.get("mall", "M02").work_order.attempts, (check,))
                self.assertEqual(self.api(loaded, "rechecks", request)["status"], "completed")

    def test_parent_fallback_unresolved_and_nms_suppressed_original_label(self):
        with tempfile.TemporaryDirectory() as directory:
            store = EventStore(Path(directory) / "ledger.json")
            event = store.add(self.parent())
            reviewed = store.review("mall", "M02", "改判", category="杂物堆放")
            bare = self.request(reviewed)
            store.request_recheck(bare)
            bound = store.mission.active_recheck
            shot = replace(event.original_capture, capture_id="after", mission_mode="RECHECK",
                           parent_event_id="M02", recheck_request_id="r")
            # The higher scoring box is distant and misses the target bearing.
            # NMS removes the overlapping, lower scoring box spanning the target.
            kept = Detection("通道占用", (.60, .4, 1., .6))
            suppressed = Detection("通道占用", (.48, .4, .88, .6), confidence=.8)
            cases = (
                ([self.original], "still_abnormal", "target_detected"),
                ([replace(self.original, needs_closeup=True)], "unobservable", "target_unresolved"),
                ([kept], "cleared", "visible_target_area_clear"),
                ([kept, suppressed], "unobservable", "target_bearing_occupied"),
            )
            for req, prior in ((bare, (reviewed,)), (bound, ())):
                for rows, outcome, reason in cases:
                    with self.subTest(req=req, rows=rows):
                        result = VisionPipeline().process(
                            shot, rows, depth_m=self.depth, recheck=req,
                            target_visible=True, existing_events=prior)
                        check = result.recheck_result
                        self.assertEqual((check.outcome, check.reason), (outcome, reason))
                        self.assertEqual(len(result.events), int(kept in rows))

    def test_missing_original_category_on_legacy_restart_and_validation(self):
        with tempfile.TemporaryDirectory() as directory:
            store = EventStore(Path(directory) / "ledger.json")
            store.add(self.parent())
            revised = store.review("mall", "M02", "改判", category="杂物堆放")
            req = self.request(revised)
            for invalid in ("", "  ", 1):
                with self.assertRaises(ValueError):
                    replace(req, original_category=invalid)
            for wrong in ("杂物堆放", "落水"):
                with self.assertRaises(Conflict):
                    store.request_recheck(replace(req, original_category=wrong))
            with self.assertRaises(ValueError):
                MissionFSM().validate_recheck(replace(req, original_category="落水"))
            self.assertEqual(store.request_recheck(req), "active")
            data = json.loads(store.path.read_text(encoding="utf-8"))
            self.assertEqual(data["requests"][0].pop("original_category"), "通道占用")
            store.path.write_text(json.dumps(data), encoding="utf-8")
            recovered = EventStore(store.path)
            self.assertEqual(recovered.mission.active_recheck.original_category, "通道占用")
            self.assertEqual(recovered.request_recheck(req), "active")
            recovered.add(replace(self.parent(), event_id="M03"))
            confirmed = recovered.review("mall", "M03", "确认")
            second = replace(self.request(confirmed), request_id="r2")
            with self.assertRaises(Conflict):
                recovered.request_recheck(replace(second, original_category="杂物堆放"))
            self.assertEqual(recovered.request_recheck(second), "queued")
            self.assertIsNone(recovered.recheck("r2")["request"].original_category)
