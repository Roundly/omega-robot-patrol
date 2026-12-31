"""Round-10 regressions for blind approaches, pauses and controller supervision."""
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
import time
import unittest
from unittest.mock import Mock, patch

from patrol_vn.console import ConsoleHandler, make_server
from patrol_vn.contracts import (CaptureBundle, MotionState, MotionStatus, ObservationPose,
                                 PatrolEvent, Pose2D, PoseSample, RecheckRequest, RecheckResult)
from patrol_vn.depth_guard import DepthGuard, _Hit, _Tracks, native_intrinsics, stopping_distance
from patrol_vn.event_store import EventStore
from patrol_vn.mission_fsm import MissionFSM


BASE = 1_000_000.
HAS_NUMPY = importlib.util.find_spec("numpy") is not None
BACKENDS = (False, True) if HAS_NUMPY else (False,)
GROUND = [(2., y, 0.) for y in (-.4, 0., .4)]


def float32(value):
    """Round controller samples to binary32 even without NumPy."""
    return c_float(value).value


class DepthV12Tests(unittest.TestCase):
    def test_static_sloping_face_needs_connected_samples_bracketing_the_ray(self):
        # At 0.35 m/s the bottom of a stationary 45° end face is sampled
        # between successive voxels. Both individual offsets exceed 2 mm.
        for backend, side in product(BACKENDS, (-1, 1)):
            guard = DepthGuard(use_numpy=backend)
            dx = .35/30
            points = [(.95+dx+d, side*(.59-d), .30) for d in (-.005, .005)]
            guard.process_points(GROUND+points, timestamp_s=0., now_s=0.)
            track, = guard._tracks.approaches
            p = _Hit(.95, side*.59, .30, 0., 476.5)
            static = guard._static_surface([track], None, dx, raster=True)
            self.assertTrue(static(p))
            self.assertFalse(static(replace(p, y=side*.5879)))
            self.assertFalse(guard._static_surface([track], None, dx)(p))
            separate = [replace(track, cluster=replace(track.cluster, points=(h,)))
                        for h in track.cluster.points]
            self.assertFalse(guard._static_surface(separate, None, dx, raster=True)(p))

    def test_clipped_and_visible_edges_have_distinct_confirmation_floors(self):
        # Both speeds exceed the visible velocity floor. Only travel and
        # clipping differ. A lone large step never confirms either track.
        cases = ((.895, .0119, True), (.895, .012, True),
                 (.910, .0249, False), (.910, .025, True))
        for backend, side, (x, travel, confirmed) in product(BACKENDS, (-1, 1), cases):
            with self.subTest(numpy=backend, side=side, x=x, travel=travel):
                guard = DepthGuard(use_numpy=backend)
                for i in range(4):
                    t = i/30
                    points = [(x, side*(.610-i*travel/2), .35)] if i < 3 else []
                    d = guard.process_points(GROUND+points, timestamp_s=t, now_s=t, speed_mps=.25)
                    if i < 3:
                        tr, = guard._tracks.approaches
                        self.assertEqual(tr.approaching, confirmed and i == 2)
                    self.assertEqual(d.status, "STOP_BLIND_LATCHED" if confirmed and i == 3 else "CLEAR")

    def test_clipped_angled_runs_and_stationary_neighbor(self):
        # Replay the moving edge of a 45° top against its stationary
        # neighbour. Sampling at the bottom ray subtracts ego speed from
        # apparent lateral speed. This replay also runs without NumPy.
        cases = ((.45, .657, 11, 11), (.45, .657, 11, 15), (.33, .605, 7, None))
        for backend, encode, side, posed, moving, case in product(
                BACKENDS, (float, float32), (-1, 1), (False, True), (False, True), cases):
            lateral, y0, start, drop = case
            with self.subTest(numpy=backend, encode=encode, side=side, posed=posed,
                              moving=moving, case=case):
                guard = DepthGuard(use_numpy=backend)
                for i in range(start, 17):
                    if i == drop:
                        continue
                    t = encode(i/30)
                    near = .833 + .27/math.sqrt(2) + .003 - .25*t
                    cloud = [(near+dx, side*(.570+.008*j), .35)
                             for j in range(11) for dx in (0., .008, .016) if near+dx >= .895]
                    if moving and i < 16:
                        y = y0 + (.895-.833) - .02*math.sqrt(2) - (lateral-.25)*t
                        cloud.extend((.895+dx, side*(y+dx), .35) for dx in (0., .008, .016, .024, .032)
                                     if .895+dx < near-.003)
                    pose = Pose2D(.25*t, 0., 0.) if posed else None
                    points = GROUND + [tuple(map(encode, p)) for p in cloud]
                    d = guard.process_points(points, timestamp_s=t, now_s=t, speed_mps=.25, pose=pose)
                    self.assertEqual(d.status, "STOP_BLIND_LATCHED" if moving and i == 16 else "CLEAR")
                    if moving and i == (14 if drop == 15 else 15):
                        tr, = guard._tracks.approaches
                        self.assertTrue(tr.approaching)
                        self.assertEqual(tr.inward_steps, 8 if drop is None else 3)
                        travel = abs(tr.anchor.y)-abs(tr.moving_edge.y)
                        self.assertGreaterEqual(travel, .0199)
                        self.assertLess(travel, .025)

    def test_prediction_uses_current_braking_margin_and_every_track(self):
        for backend, encode, side, speed in product(
                BACKENDS, (float, float32), (-1, 1), (.25, .35, .45, .46, .47, .48, .50)):
            with self.subTest(numpy=backend, encode=encode, side=side, speed=speed):
                guard = DepthGuard(use_numpy=backend)
                for i in range(4):
                    # Keep an independent stationary component on the other side.
                    points = [(.94, -side*.65, .35)]
                    if i < 3:
                        points.append((.895, side*(.620-.010*i), .35))
                    t = encode(i/30)
                    d = guard.process_points(GROUND+[tuple(map(encode, p)) for p in points],
                                             timestamp_s=t, now_s=t, speed_mps=encode(speed))
                    expected = "STOP_BLIND_LATCHED" if i == 3 else "CLEAR"
                    if i == 1 and speed >= .48:
                        expected = "STOP_OBSTACLE"
                    if i == 2 and speed >= .45:
                        expected = "STOP_BLIND_APPROACH"
                    self.assertEqual(d.status, expected)
                    self.assertEqual(d.latched, expected.startswith("STOP_BLIND"))
                    self.assertIsNone(d.nearest_m)

    def test_confirmed_edge_rechecks_configured_margin_inclusively(self):
        for backend, extra in product(BACKENDS, (0., .0001)):
            guard = DepthGuard(use_numpy=backend, visibility_margin_m=.125)
            limit = stopping_distance(.5)+.125
            for i in range(4):
                t = i/30
                point = (limit+extra, .64-.015*i, .35)
                d = guard.process_points(GROUND+[point], timestamp_s=t, now_s=t,
                                         speed_mps=.5 if i == 3 else .25)
                self.assertEqual(d.status, "STOP_BLIND_APPROACH" if i == 3 and not extra else "CLEAR")
                if i >= 2:
                    self.assertTrue(guard._tracks.approaches[0].approaching)

    def test_pause_pixel_flip_with_and_without_loss_or_descent(self):
        # Two separate vertical strips break raster continuity. The bottom
        # return rises by 0.79 mm when the optical depth rounds down by 1 mm.
        hidden = _Hit(.70, -.25, .5, 120., 125.)
        for backend, yaw, cause in product(BACKENDS, (0., -.002, .003),
                                           ("flip", "missing", "descending", "translation")):
            with self.subTest(numpy=backend, yaw=yaw, cause=cause):
                guard = DepthGuard(use_numpy=backend)
                depth = [[2.]*160 for _ in range(120)]
                for row in depth[-20:]:
                    row[57] = row[80] = .935
                d = guard.process(depth, timestamp_s=0., now_s=0., pose=Pose2D(0., 0., 0.))
                self.assertEqual(d.status, "STOP_OBSTACLE")
                self.assertFalse(guard._tracks.solid)
                guard._tracks.occluded[guard._cell(hidden.x, hidden.y, hidden.z)] = hidden
                if cause == "descending":
                    old = next(h for h in guard._near if h.v == 119.5 and h.u == 57.5)
                    guard._tracks.descending.add(old)
                depth[-1][57] = 2. if cause == "missing" else .934
                pose = Pose2D(.001 if cause == "translation" else 0., 0., math.radians(yaw))
                d = guard.process(depth, timestamp_s=.1, now_s=.1, pose=pose)
                self.assertEqual(d.status, "STOP_OBSTACLE" if cause == "flip" else "STOP_BLIND_LATCHED")

    def test_subpixel_tolerance_is_axial_and_requires_matching_depth(self):
        guard = DepthGuard(use_numpy=False)
        intr = native_intrinsics(32, 32)
        old = _Hit(.95, .1, .30, 12.5, 30.5)
        for vertical, sign, descending in product((False, True), (-1, 1), (False, True)):
            prior = _Tracks(descending={old} if descending else set())
            for distance, neighbor, diagonal in ((.1, .934, False), (.16, .934, False),
                                                 (.1, .940, False), (.1, .934, True)):
                depth = [[2.]*32 for _ in range(32)]
                coord = 20+sign*distance
                other = 19 if sign > 0 else 20
                u, v = (12.5, coord) if vertical else (coord, 12.5)
                row, col = (other, 12+diagonal) if vertical else (12+diagonal, other)
                depth[row][col] = neighbor
                self.assertEqual(guard._pause_depth_matches(depth, u, v, .935, intr, old, prior),
                                 distance < .15 and neighbor == .934 and not diagonal and not descending)


@unittest.skipUnless(HAS_NUMPY and importlib.util.find_spec("mujoco"), "optional MuJoCo and NumPy")
class SimulatorV12Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with patch.object(sys, "path", [str(Path(__file__).resolve().parents[1]), *sys.path]):
            from scripts import verify_mujoco_acceptance
        cls.sim = verify_mujoco_acceptance

    def replay(self, world, frames, speed, drops=(None,)):
        # Decode each native raster once per backend. Offline scalar decoding
        # can exceed a live lease. Every association history remains independent.
        histories = {(backend, drop, *key): guard for backend, drop in product(BACKENDS, drops)
                     for key, guard in self.sim._depth_guards(world, vectorized=backend).items()}
        sensor = DepthGuard(intrinsics=world.intr)
        required = stopping_distance(speed)
        for i, yaw, depth in frames:
            t = i/30
            for encoding, data in (("exact", depth), ("1mm", self.sim.depth_mm(depth))):
                readings = {False: sensor._scalar_hits(data.tolist(), required, world.intr),
                            True: sensor._vector_hits(data, required, world.intr)}
                for key, guard in histories.items():
                    backend, drop, fmt, synthetic, posed = key
                    if fmt != encoding or i == drop:
                        continue
                    pose = Pose2D(speed*t, 0., yaw) if posed else None
                    decision = guard._update(t, t, speed, None, False, pose,
                                             lambda _: (readings[backend], world.intr))
                    self.assertEqual(decision.synthetic, synthetic)
                    yield i, key, guard, decision

    def test_mirrored_crossings_with_three_mm_neighbor(self):
        self.assertIn("test_v12_closure", self.sim.CLOSURE_MODULES)
        cases = ((.25, .45, .657, 9, 16, (11, 15)), (.25, .33, .605, 5, 16, (None,)),
                 (.47, .80, .630, 1, 9, (None,)), (.50, .80, .630, 1, 8, (None, 7)))
        for side, (speed, lateral, y0, first, loss, drops) in product((-1, 1), cases):
            world = self.sim.World(oblique_deg=side*45, oblique_height_m=.35,
                                   upper_box=(.833+.27/math.sqrt(2)+.003+.21, side*.61, .175),
                                   upper_size=self.sim.NEIGHBOR_SIZE)

            def frames():
                for i in range(first, loss+1):
                    world.data.mocap_pos[0] = (.833, side*(y0-lateral*i/30), .175)
                    self.assertEqual(world.place(speed*i/30)[1], 0)
                    yield i, 0., world.depth()

            stops = {}
            for i, key, guard, d in self.replay(world, frames(), speed, drops):
                with self.subTest(speed=speed, lateral=lateral, side=side, frame=i, mode=key):
                    if d.stop:
                        stops.setdefault(key, i)
                    if speed == .25:
                        self.assertEqual(d.status, "STOP_BLIND_LATCHED" if i == loss else "CLEAR")
                        if i == (14 if key[1] == 15 else 15):
                            tr, = guard._tracks.approaches
                            self.assertTrue(tr.approaching)
                            if side > 0:
                                travel = abs(tr.anchor.y)-abs(tr.moving_edge.y)
                                self.assertAlmostEqual(travel, .02199 if lateral == .33 else .020,
                                                       delta=.0001)
                                self.assertEqual(tr.inward_steps, 8 if lateral == .33 else 3)
                    else:
                        # The positive-side edge first appears at frame 5 at
                        # maximum speed. Waiting until frame 7 to brake collides.
                        latch = 3 if side < 0 else (7 if speed == .50 else 6)
                        expected = "CLEAR"
                        if i == latch-1 and speed == .50:
                            expected = "STOP_OBSTACLE"
                        if i >= latch:
                            expected = "STOP_BLIND_APPROACH" if i == latch else "STOP_BLIND_LATCHED"
                        self.assertEqual(d.status, expected)
                        self.assertEqual(d.latched, i >= latch)
                        self.assertIsNone(d.nearest_m)

            # Loss is within the reaction interval in all these replays.
            # Continue each distinct scalar or vector stop trajectory through
            # standstill, including the crossing's arrival on the centreline.
            self.assertEqual(len(stops), len(BACKENDS)*len(drops)*8)
            for stop in set(stops.values()):
                self.assertLessEqual((loss-stop)/30, self.sim.REACTION)
                for i in range(loss+1, 91):
                    t = i/30
                    elapsed = max(0., t-stop/30-self.sim.REACTION)
                    braking = min(speed/self.sim.BRAKE, elapsed)
                    x = speed*(t-elapsed+braking)-.5*self.sim.BRAKE*braking**2
                    world.data.mocap_pos[0] = (.833, side*max(0., y0-lateral*t), .175)
                    self.assertEqual(world.place(x)[1], 0, (side, speed, lateral, stop, i))
                self.assertGreaterEqual(elapsed, speed/self.sim.BRAKE)

    def test_mirrored_post_pixel_and_micro_yaw(self):
        for side, flip in product((-1, 1), (False, True)):
            world = self.sim.World(wall=(1.60, 1.), post=(.65, side*.72, .40))
            pause = 55 if flip else (55.002 if side < 0 else 54.997)

            def frames():
                for i, degree in enumerate((54, 55, pause, 56)):
                    yaw = math.radians(side*degree)
                    self.assertEqual(world.place(0., yaw=yaw)[1], 0)
                    depth = world.depth()
                    if flip and i in (1, 2):
                        depth[self.sim._boundary_pixel(depth, side)] = .935 if i == 1 else .934
                    yield i, yaw, depth

            for i, key, guard, d in self.replay(world, frames(), 0.):
                with self.subTest(side=side, flip=flip, frame=i, mode=key):
                    self.assertEqual(d.status, "STOP_OBSTACLE")
                    self.assertFalse(d.latched)
                    if i in (1, 2):
                        self.assertTrue(guard._tracks.occluded)
                    if i == 3:
                        self.assertTrue(guard._tracks.turning)


class MissionV12Tests(unittest.TestCase):
    target = ObservationPose("P", "mall", 1., 2., 0.)

    def command(self, source, kind, goal):
        commands = source.drain_commands()
        self.assertEqual([(c.command_type, c.goal_id) for c in commands], [(kind, goal)])
        return commands[0]

    @staticmethod
    def m02(store):
        synthetic = store.mission.synthetic
        capture = CaptureBundle("before", 1., "mall", "P", 0, "before.jpg", None,
                                Pose2D(1., 2., 0.), 1, 1, "v1", True, .6, synthetic=synthetic)
        pose = ObservationPose("P", "mall", 1., 2., 0., synthetic=synthetic)
        store.add(PatrolEvent("M02", capture, "通道占用", target_xy_m=(2., 2.),
                              loc_status="verified", recheck_pose=pose, synthetic=synthetic))
        event = store.review("mall", "M02", "改判", category="杂物堆放")
        return RecheckRequest("r", "M02", "mall", 1, pose, event.target_xy_m,
                              event.category, synthetic=synthetic, map_epoch=1)

    def post_recheck(self, store, request, **options):
        # Use the server factory and the complete HTTP codec without a listener
        # or thread scheduling affecting the simulated receipt time.
        with make_server(store, bind_and_activate=False, **options) as server:
            client, peer = socket.socketpair()
            with client, peer, patch.object(ConsoleHandler, "log_request"):
                conn = http.client.HTTPConnection("localhost")
                conn.sock = client
                conn.request("POST", "/api/rechecks", json.dumps(asdict(request)).encode(),
                             {"Content-Type": "application/json"})
                server.finish_request(peer, ("127.0.0.1", 0))
                with conn.getresponse() as response:
                    raw = response.read()
                    self.assertEqual(response.status, 200, raw)
                    return json.loads(raw)["status"]

    def test_http_cancel_rejects_stop_sampled_between_callback_and_m02(self):
        # A small origin keeps the 7.20 ms sample distinct from dispatch even
        # for controllers that serialize timestamps as binary32.
        start = 10.
        for synthetic, encode, explicit in product((False, True), (float, float32), (False, True)):
            with self.subTest(synthetic=synthetic, encode=encode, explicit=explicit), \
                    tempfile.TemporaryDirectory() as tmp, patch("time.monotonic", return_value=start) as clock:
                options = dict(clock=time.monotonic) if explicit else {}
                target = replace(self.target, synthetic=synthetic)
                mission = MissionFSM([target], synthetic=synthetic, map_epoch=1, **options)
                store = EventStore(Path(tmp) / "events.json", mission=mission, **options)
                request = self.m02(store)
                mission.start(start)
                self.command(store, "GOTO", 1)
                clock.return_value = start+.00003
                moving = MotionStatus(1, "MOVING", False, encode(clock()), synthetic=synthetic)
                self.assertTrue(mission.on_status(moving, received_at_s=clock()))
                queued = MotionStatus(1, "STOPPED", True, encode(start+.00720), synthetic=synthetic)
                clock.return_value = start+.02221
                self.assertEqual(self.post_recheck(store, request, **options), "active")
                self.assertEqual(self.command(store, "CANCEL", 1).issued_at_s, clock())
                clock.return_value = start+.023
                self.assertFalse(mission.on_status(queued, received_at_s=clock()))
                self.assertEqual(mission.state, MotionState.CANCEL_PENDING)
                self.assertFalse(store.drain_commands())
                clock.return_value = start+.030
                fresh = replace(queued, timestamp_s=encode(clock()))
                self.assertTrue(mission.on_status(fresh, received_at_s=clock()))
                self.assertEqual(self.command(store, "GOTO", 2).target_pose, request.recheck_pose)

    def test_independent_dispatch_clocks_and_explicit_store_timestamp(self):
        # Each layer must work even when automatic monotonic alignment is off.
        for layer in ("mission", "store", "server", "now_s"):
            with self.subTest(layer=layer), tempfile.TemporaryDirectory() as tmp, \
                    patch("time.monotonic", return_value=500.):
                clock = Mock(return_value=10.25)
                mission = MissionFSM([self.target], clock=clock if layer == "mission" else None)
                store = EventStore(Path(tmp) / "events.json", mission=mission,
                                   clock=clock if layer in ("store", "now_s") else None)
                request = self.m02(store)
                mission.start(10.)
                self.command(store, "GOTO", 1)
                if layer == "store":
                    self.assertEqual(store.request_recheck(request), "active")
                elif layer == "now_s":
                    self.assertEqual(store.request_recheck(request, now_s=10.125), "active")
                else:
                    options = dict(clock=clock) if layer == "server" else {}
                    self.assertEqual(self.post_recheck(store, request, **options), "active")
                self.assertEqual(self.command(store, "CANCEL", 1).issued_at_s, 10.25)

    def test_monotonic_alignment_survives_delayed_callbacks(self):
        request = RecheckRequest("r", "M02", "mall", 1, self.target, (2., 2.), "通道占用")
        for wall, expected in ((10.75, "active"), (12., "queued")):
            with self.subTest(wall=wall), patch("time.monotonic", return_value=10.04) as clock:
                mission = MissionFSM([self.target])
                mission.start(10.)
                self.command(mission, "GOTO", 1)
                clock.return_value = wall
                moving = MotionStatus(1, "MOVING", False, 10.25)
                # A delayed callback cannot refresh the heartbeat or hide an ACK timeout.
                self.assertFalse(mission.on_status(moving, received_at_s=10.25))
                self.assertEqual(mission.request_recheck(request), expected)
                self.assertEqual(self.command(mission, "CANCEL", 1).issued_at_s, wall)

    def settle(self, mission, encode):
        self.command(mission, "GOTO", 1)
        target = mission.target
        success = MotionStatus(1, "SUCCEEDED", True, encode(BASE), synthetic=mission.synthetic)
        self.assertTrue(mission.on_status(success, received_at_s=BASE))
        for offset in (0., .25, .5):
            stamp = encode(BASE+offset)
            if offset == .5:
                stopped = replace(success, state="STOPPED", timestamp_s=stamp)
                self.assertTrue(mission.on_status(stopped, received_at_s=stamp))
            pose = PoseSample(stamp, target.x_m, target.y_m, target.yaw_rad, 1,
                              synthetic=mission.synthetic)
            self.assertEqual(mission.observe_pose(pose, received_at_s=stamp), offset == .5)
        self.assertEqual(mission.state, MotionState.INSPECTING)

    def test_completed_patrol_motion_blocks_http_recheck_even_after_later_cancel(self):
        for synthetic, encode, second in product((False, True), (float, float32), (False, True)):
            with self.subTest(synthetic=synthetic, encode=encode, second=second), \
                    tempfile.TemporaryDirectory() as tmp:
                target = replace(self.target, synthetic=synthetic)
                route = [target, replace(target, waypoint_id="Q")] if second else [target]
                mission = MissionFSM(route, synthetic=synthetic, map_epoch=1)
                store = EventStore(Path(tmp) / "events.json", mission=mission)
                request = self.m02(store)
                mission.start(BASE)
                self.settle(mission, encode)
                self.assertTrue(mission.complete_observation(BASE+.5))
                if second:
                    self.command(store, "GOTO", 2)
                    mission.inhibit("blind", BASE+.5625, source="DEPTH_BLIND")
                    self.command(store, "CANCEL", 2)
                    stopped = MotionStatus(2, "CANCELLED", True, encode(BASE+.625), synthetic=synthetic)
                    self.assertTrue(mission.on_status(stopped, received_at_s=BASE+.625))
                    self.assertTrue(mission.clear_inhibit("DEPTH_BLIND"))
                    self.assertEqual(mission.state, MotionState.YIELDING)
                else:
                    self.assertEqual(mission.state, MotionState.IDLE)
                moving = MotionStatus(1, "MOVING", False, encode(BASE+.625), synthetic=synthetic)
                for ignored in (replace(moving, synthetic=not synthetic),
                                replace(moving, timestamp_s=encode(BASE+.375)),
                                replace(moving, timestamp_s=encode(BASE+.75))):
                    self.assertFalse(mission.on_status(ignored, received_at_s=BASE+.625))
                    self.assertFalse(mission.safety_latched)
                for i in range(1, 15):
                    stamp = encode(BASE+.625+i/16)
                    self.assertFalse(mission.on_status(replace(moving, timestamp_s=stamp),
                                                       received_at_s=stamp))
                    self.assertEqual(mission.state, MotionState.FAULT)
                    self.assertEqual(mission.active_inhibits["ESTOP_ESCALATION"],
                                     "completed_goal_still_moving")
                self.assertEqual(self.post_recheck(store, request), "queued")
                self.assertFalse(mission.clear_inhibit("ESTOP_ESCALATION"))
                self.assertIsNone(mission.resume())
                self.assertFalse(store.drain_commands())

    def test_completed_recheck_contradiction_at_stop_tick_cancels_active_patrol(self):
        for synthetic, encode, (state, verified) in product(
                (False, True), (float, float32), (("MOVING", True), ("STOPPED", False))):
            with self.subTest(synthetic=synthetic, encode=encode, state=state):
                target = replace(self.target, synthetic=synthetic)
                mission = MissionFSM([target], synthetic=synthetic)
                request = RecheckRequest("r", "M02", "mall", 1, target, (2., 2.), "通道占用",
                                         synthetic=synthetic)
                self.assertEqual(mission.request_recheck(request, now_s=BASE), "active")
                self.settle(mission, encode)
                result = RecheckResult("r", "M02", 1, "after", "after.jpg", "cleared", "",
                                       encode(BASE+.5625), synthetic=synthetic)
                self.assertTrue(mission.finish_recheck(result, now_s=BASE+.5625))
                self.command(mission, "GOTO", 2)
                contradictory = MotionStatus(1, state, verified, encode(BASE+.5), synthetic=synthetic)
                self.assertFalse(mission.on_status(contradictory, received_at_s=BASE+.625))
                self.assertEqual(mission.state, MotionState.FAULT)
                self.assertEqual(mission.active_inhibits["ESTOP_ESCALATION"],
                                 "completed_goal_still_moving")
                self.command(mission, "CANCEL", 2)

    def test_intervening_motion_cannot_erase_delayed_failure_in_either_order(self):
        for synthetic, encode, state, verified, motion_first in product(
                (False, True), (float, float32), ("ABORTED", "CANCELLED"), (False, True), (False, True)):
            with self.subTest(synthetic=synthetic, encode=encode, state=state,
                              verified=verified, motion_first=motion_first):
                target = replace(self.target, synthetic=synthetic)
                mission = MissionFSM([target, replace(target, waypoint_id="Q")], synthetic=synthetic)
                mission.start(BASE)
                self.settle(mission, encode)
                motion = MotionStatus(1, "MOVING", False, encode(BASE+.375), synthetic=synthetic)
                failure = MotionStatus(1, state, verified, encode(BASE+.4375), synthetic=synthetic)
                reports = (motion, failure) if motion_first else (failure, motion)
                for i, report in enumerate(reports):
                    self.assertFalse(mission.on_status(report, received_at_s=BASE+.51+i*.01))
                    if report is failure:
                        self.assertEqual(mission.state, MotionState.BLOCKED_HOLD)
                        self.assertEqual(mission.active_inhibits["CONTROLLER_FAULT"], state)
                        self.command(mission, "CANCEL", 1)
                    elif motion_first:
                        self.assertEqual(mission.state, MotionState.SETTLING)
                        self.assertFalse(mission.drain_commands())
                for offset in (.5625, .75, .9375, 1.0625):
                    pose = PoseSample(encode(BASE+offset), 1., 2., 0., 1, synthetic=synthetic)
                    self.assertFalse(mission.observe_pose(pose, received_at_s=BASE+offset))
                self.assertFalse(mission.complete_observation(BASE+1.065))
                self.assertFalse(mission.completed)
                self.assertFalse(mission.drain_commands())

    def test_skewed_pose_before_controller_stop_also_survives_restart(self):
        # The first accepted pose can lead the verified controller stamp.
        # Failure between those stamps remains in scope after a restart.
        for motion_first in (False, True):
            mission = MissionFSM([self.target])
            mission.start(0.)
            self.command(mission, "GOTO", 1)
            success = MotionStatus(1, "SUCCEEDED", True, .25)
            self.assertTrue(mission.on_status(success, received_at_s=.21))
            mission.observe_pose(PoseSample(.21, 1., 2., 0., 1), received_at_s=.21)
            self.assertTrue(mission.on_status(MotionStatus(1, "STOPPED", True, .50), received_at_s=.50))
            motion = MotionStatus(1, "MOVING", False, .375)
            failure = MotionStatus(1, "ABORTED", False, .22)
            for report in ((motion, failure) if motion_first else (failure, motion)):
                self.assertFalse(mission.on_status(report, received_at_s=.51))
            self.assertEqual(mission.active_inhibits["CONTROLLER_FAULT"], "ABORTED")
            self.command(mission, "CANCEL", 1)
