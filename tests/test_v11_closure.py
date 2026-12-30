"""Round-9 depth, cancellation, settlement and ordinary patrol regressions."""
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
from patrol_vn.depth_guard import DepthGuard, _Hit, _Tracks, native_intrinsics, stopping_distance
from patrol_vn.event_store import EventStore, event_to_dict
from patrol_vn.geo import chest_d435
from patrol_vn.mission_fsm import MissionFSM, RiverFence
from patrol_vn.vision_pipeline import Detection, ReplayDetector, VisionPipeline, associated


BASE = 1_000_000.
HAS_NUMPY = importlib.util.find_spec("numpy") is not None
BACKENDS = (False, True) if HAS_NUMPY else (False,)
GROUND = [(2., y, 0.) for y in (-.4, 0., .4)]
# Robot speed, lateral speed, initial Y, first clipped sample, loss, omitted frames.
CROSSINGS = ((.25, .45, .657, 11, 16, (12, 13, 14)),
             (.46, .80, .630, 4, 9, (None,)),
             (.25, .35, .605, 6, 16, (None,)))


def float32(value):
    """Exercise 62.5 ms controller ticks at BASE, including stdlib-only runs."""
    return c_float(value).value


class DepthV11Tests(unittest.TestCase):
    def test_clipped_edge_and_stationary_neighbor(self):
        # Sample a 45-degree edge at the lower frustum and the first rows
        # of a stationary top 3 mm beyond its far corner. The apparent
        # inward speed here is lateral speed minus longitudinal speed.
        modes = product(BACKENDS, (False, True), (-1, 1), (float, float32), CROSSINGS)
        for backend, posed, side, encode, case in modes:
            speed, lateral, y0, first, loss, drops = case
            for drop, moving in product(drops, (False, True)):
                with self.subTest(numpy=backend, posed=posed, side=side, encode=encode,
                                  case=case, drop=drop, moving=moving):
                    guard = DepthGuard(use_numpy=backend)
                    for i in range(first, loss+1):
                        if i == drop:
                            continue
                        t = encode(i/30)
                        x = .895
                        near = .833 + .27/math.sqrt(2) + .003 - speed*t
                        points = [(near+d, side*(.570+.008*j), .35) for j in range(11)
                                  for d in (0., .008, .016) if near+d >= x]
                        if moving and i < loss:
                            y = y0 + (x-.833) - .02*math.sqrt(2) - (lateral-speed)*t
                            points.extend((x+d, side*(y+d), .35) for d in (0., .008, .016, .024, .032)
                                          if x+d < near-.003)
                        cloud = GROUND + [tuple(map(encode, p)) for p in points]
                        pose = Pose2D(encode(speed*t), 0., 0.) if posed else None
                        d = guard.process_points(cloud, timestamp_s=t, now_s=t,
                                                 speed_mps=encode(speed), pose=pose)
                        # At 0.46 m/s the third sample confirms a crossing
                        # inside the braking margin while it is still visible.
                        expected = "CLEAR"
                        if moving and speed == .46 and i >= first+2:
                            expected = "STOP_BLIND_APPROACH" if i == first+2 else "STOP_BLIND_LATCHED"
                        elif moving and i == loss:
                            expected = "STOP_BLIND_LATCHED"
                        self.assertEqual(d.status, expected)
                        if i == loss-1:
                            tr, = guard._tracks.approaches
                            self.assertEqual(tr.approaching, moving)
                            self.assertEqual(tr.inward_steps, i-first-int(drop is not None)
                                             if moving else 0)
                            self.assertAlmostEqual(tr.inward_mps, lateral-speed if moving else 0.,
                                                   delta=1e-5)

    def test_recovery_across_two_frames_needs_both_axes_and_fresh_support(self):
        # At the merge the clipped point is 33 mm forward and 50 mm
        # inward of its projection. Only the static neighbor survives loss.
        for backend, posed, side in product(BACKENDS, (False, True), (-1, 1)):
            with self.subTest(numpy=backend, posed=posed, side=side):
                guard = DepthGuard(use_numpy=backend)
                for i in (0, 1, 2, 4, 5):
                    t = i/30
                    near = .906 + .50*(4-i)/30
                    points = [(near+d, side*(.57+.008*j), .35) for j in range(11)
                              for d in (0., .008, .016) if near+d >= .895]
                    if i <= 4:
                        points.append((.895, side*(.70-.025*i), .35))
                    pose = Pose2D(.5*t, 0., 0.) if posed else None
                    d = guard.process_points(GROUND+points, timestamp_s=t, now_s=t,
                                             speed_mps=.5, pose=pose)
                    self.assertEqual(d.status, {1: "STOP_OBSTACLE", 2: "STOP_BLIND_APPROACH",
                                                4: "STOP_BLIND_LATCHED",
                                                5: "STOP_BLIND_LATCHED"}.get(i, "CLEAR"))
                    if i == 4:
                        tr, = guard._tracks.approaches
                        self.assertTrue(tr.approaching)
                        self.assertAlmostEqual(tr.moving_edge.y, side*.60)

    def test_velocity_floor_travel_and_braking_horizon(self):
        for backend, (velocity, end, latch) in product(
                BACKENDS, ((.049, .59, False), (.051, .59, True),
                           (.051, .64, False), (.10, .59, True))):
            with self.subTest(numpy=backend, velocity=velocity, end=end):
                guard = DepthGuard(use_numpy=backend)
                for i in range(8):
                    t = i/10
                    points = [(.895, end+velocity*(.6-t), .35)] if i <= 6 else []
                    d = guard.process_points(GROUND+points, timestamp_s=t, now_s=t, speed_mps=.25)
                    self.assertEqual(d.latched, latch and i == 7)
                    if i < 2:
                        self.assertFalse(guard._tracks.approaches[0].approaching)

    def test_slow_drift_is_ambiguous_only_when_clipped(self):
        # Replay the v6 slow-drift control at the last row as well as
        # six pixels above it. Only the former can hide a faster approach.
        for backend, x in product(BACKENDS, (.895, .910)):
            with self.subTest(numpy=backend, x=x):
                guard = DepthGuard(use_numpy=backend)
                for i, y in enumerate((.60, .585, .57, None)):
                    points = GROUND + ([(x, y, .35)] if y is not None else [])
                    d = guard.process_points(points, timestamp_s=.2*i, now_s=.2*i, speed_mps=.25)
                    self.assertEqual(d.status, "STOP_BLIND_LATCHED" if i == 3 and x == .895 else "CLEAR")

    def test_visible_voxel_merge_during_pause_and_independent_disappearance(self):
        hidden = _Hit(.70, -.25, .5, 480., 500.)
        wall = [(1., .025*j, .46+.02*k) for j in range(-10, 11) for k in range(23)]
        for backend, posed, missing in product(BACKENDS, (False, True), (False, True)):
            with self.subTest(numpy=backend, posed=posed, missing=missing):
                guard = DepthGuard(use_numpy=backend)
                for i in range(2):
                    # A 1 mm change merges two adjacent voxels. A separate
                    # low return must still be visible after that merge.
                    points = [(.74, .0395+.001*i, .5), (.74, .065, .5)]
                    if not i or not missing:
                        points.append((.74, -.1, .5))
                    pose = Pose2D(0., 0., math.radians(i*.001)) if posed else None
                    d = guard.process_points(GROUND+wall+points, timestamp_s=i/10, now_s=i/10,
                                             pose=pose)
                    if not i:
                        count = len(guard._near)
                        guard._tracks.occluded[guard._cell(hidden.x, hidden.y, hidden.z)] = hidden
                self.assertEqual(len(guard._near), count-1-int(missing))
                self.assertEqual(d.status, "STOP_BLIND_LATCHED" if missing else "STOP_OBSTACLE")
                if not missing:
                    self.assertTrue(guard._tracks.occluded)

    def test_neighbor_inside_same_matching_radius_cannot_hide_a_new_loss(self):
        hidden = _Hit(.70, -.25, .5, 480., 500.)
        for backend, (neighbor, yaw), descending in product(
                BACKENDS, ((.04, -.001), (-.039, 0.), (-.030, 0.)), (False, True)):
            with self.subTest(numpy=backend, neighbor=neighbor, yaw=yaw, descending=descending):
                guard = DepthGuard(use_numpy=backend)
                remaining = GROUND + [(.74, neighbor, .5)]
                guard.process_points(remaining+[(.74, 0., .5)], timestamp_s=0., now_s=0.,
                                     pose=Pose2D(0., 0., 0.))
                guard._tracks.occluded[guard._cell(hidden.x, hidden.y, hidden.z)] = hidden
                if descending:
                    guard._tracks.descending.add(next(h for h in guard._near if h.y == 0.))
                d = guard.process_points(remaining, timestamp_s=.1, now_s=.1,
                                         pose=Pose2D(0., 0., math.radians(yaw)))
                self.assertEqual(d.status, "STOP_BLIND_LATCHED")

    def test_paused_raster_requires_return_on_the_projected_ray(self):
        # The lower neighbor is within one pixel and 34 mm in XY. Its
        # optical depth cannot explain the lost foreground sample.
        hidden = _Hit(.70, -.25, .5, 120., 125.)
        for backend, missing in product(BACKENDS, (False, True)):
            with self.subTest(numpy=backend, missing=missing):
                guard = DepthGuard(use_numpy=backend)
                depth = [[2.]*160 for _ in range(120)]
                depth[-1][80:82] = [.64, .68]
                first = guard.process(depth, timestamp_s=0., now_s=0., pose=Pose2D(0., 0., 0.))
                self.assertEqual(first.status, "STOP_OBSTACLE")
                guard._tracks.occluded[guard._cell(hidden.x, hidden.y, hidden.z)] = hidden
                if missing:
                    depth[-1][80] = 2.
                d = guard.process(depth, timestamp_s=.1, now_s=.1, pose=Pose2D(0., 0., 0.))
                self.assertEqual(d.status, "STOP_BLIND_LATCHED" if missing else "STOP_OBSTACLE")

    def test_only_a_stationary_intact_top_remembers_an_established_turn(self):
        guard = DepthGuard(use_numpy=False)
        intr = native_intrinsics(640, 480)
        top = [_Hit(.69, y, .56, 300.-600*y, 479.5) for y in (.01, .03, .05)]
        for turning, memory, solid, speed in product((False, True), (False, True),
                                                     (False, True), (0., .01)):
            prior = _Tracks(turning=turning, turn_memory=memory, solid=True, wall_strips={0: top})
            tracks = _Tracks(solid=solid)
            turn, *_ = guard._wall_turn(top, {0: top}, intr, None, speed, tracks, prior)
            self.assertFalse(turn)
            self.assertEqual(tracks.turn_memory, bool((turning or memory) and solid and not speed))


@unittest.skipUnless(HAS_NUMPY and importlib.util.find_spec("mujoco"), "optional MuJoCo and NumPy")
class SimulatorV11Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root = Path(__file__).resolve().parents[1]
        with patch.object(sys, "path", [str(root), *sys.path]):
            from scripts import verify_mujoco_acceptance
        cls.sim = verify_mujoco_acceptance

    def readings(self, world, speed, encodings=("exact", "1mm")):
        # Share only the immutable measurements between histories. Full
        # scalar raster conversion can take longer than a live depth lease.
        sensor = DepthGuard(intrinsics=world.intr)
        required = stopping_distance(speed)
        cache = {}

        def measure(x=0., yaw=0., pixel_mm=None):
            key = x, yaw, pixel_mm
            if key not in cache:
                self.assertEqual(world.place(x, yaw=yaw)[1], 0)
                depth = world.depth()
                if pixel_mm:
                    pixel = self.sim._pause_pixel(depth, 1 if yaw > 0 else -1)
                    depth[pixel] = pixel_mm/1000
                rows = {}
                for encoding in encodings:
                    data = depth if encoding == "exact" else self.sim.depth_mm(depth)
                    rows[encoding, False] = sensor._scalar_hits(data.tolist(), required, world.intr)
                    rows[encoding, True] = sensor._vector_hits(data, required, world.intr)
                cache[key] = rows
            return cache[key]
        return measure

    def replay(self, world, frames, speed=0., encoding=None):
        guards = {(k, backend): guard for backend in BACKENDS
                  for k, guard in self.sim._depth_guards(world, vectorized=backend).items()
                  if encoding is None or k[0] == encoding}
        for i, yaw, readings in frames:
            t = i/30
            for ((fmt, synthetic, posed), backend), guard in guards.items():
                pose = Pose2D(speed*t, 0., yaw) if posed else None
                reading = readings[fmt, backend]
                d = guard._update(t, t, speed, None, False, pose, lambda _: (reading, world.intr))
                self.assertEqual(d.synthetic, synthetic)
                yield dict(frame=i, encoding=fmt, numpy=backend, synthetic=synthetic, posed=posed), guard, d

    def test_loss_frame_for_each_angled_crossing(self):
        self.assertIn("test_v11_closure", self.sim.CLOSURE_MODULES)
        for side, (speed, lateral, y0, first, loss, drops) in product((-1, 1), CROSSINGS):
            world = self.sim.World(oblique_deg=side*45, oblique_height_m=.35,
                                   upper_box=(.833+.27/math.sqrt(2)+.003+.21, side*.61, .175),
                                   upper_size=self.sim.NEIGHBOR_SIZE)
            measure = self.readings(world, speed)
            frames = []
            for i in range(first-1, loss+1):
                world.data.mocap_pos[0] = (.833, side*(y0-lateral*i/30), .175)
                frames.append((i, 0., measure(speed*i/30)))
            for drop in drops:
                delivered = (f for f in frames if f[0] != drop)
                for context, guard, d in self.replay(world, delivered, speed):
                    with self.subTest(side=side, speed=speed, lateral=lateral, drop=drop, **context):
                        i = context["frame"]
                        # The offset camera sees the negative-side edge one
                        # frame earlier. Both fast crossings stop on confirmation.
                        brake = (5 if side < 0 else 6) if speed == .46 else loss
                        expected = "CLEAR"
                        if i >= brake:
                            expected = ("STOP_BLIND_APPROACH" if i == brake and brake < loss
                                        else "STOP_BLIND_LATCHED")
                        self.assertEqual(d.status, expected)
                        if i == loss-1:
                            tr, = guard._tracks.approaches
                            self.assertTrue(tr.approaching)
                            self.assertGreaterEqual(abs(tr.anchor.y)-abs(tr.moving_edge.y), .025)
                            self.assertAlmostEqual(tr.inward_mps, lateral-speed, delta=.025)

    def test_post_holds_through_micro_yaw_and_one_pixel_flip(self):
        for side in (-1, 1):
            world = self.sim.World(wall=(1.60, 1.), post=(.65, side*.72, .40))
            measure = self.readings(world, 0.)
            for flip in (False, True):
                frames = []
                for i, angle in enumerate((54, 55, 55 if flip else 55.001, 56)):
                    yaw = math.radians(side*angle)
                    pixel = 909+i if flip and i in (1, 2) else None
                    frames.append((i, yaw, measure(yaw=yaw, pixel_mm=pixel)))
                for context, guard, d in self.replay(world, frames):
                    with self.subTest(side=side, flip=flip, **context):
                        self.assertEqual(d.status, "STOP_OBSTACLE")
                        if context["frame"] in (1, 2):
                            self.assertTrue(guard._tracks.occluded)
                        if context["frame"] == 3:
                            self.assertTrue(guard._tracks.turning)

    def test_low_wall_pauses_retain_turn_without_guessing_motion(self):
        for height, distance, encoding in ((.56, .666, "1mm"), (.60, .625, "exact")):
            world = self.sim.World(wall=(height, distance))
            measure = self.readings(world, 0., (encoding,))
            for side, pause in product((-1, 1), (1, 5)):
                angles = [5, 4, 3, 2] + [2]*pause + [1, 0, -1]
                frames = []
                for i, angle in enumerate(angles):
                    yaw = math.radians(side*angle)
                    frames.append((i, yaw, measure(yaw=yaw)))
                for context, guard, d in self.replay(world, frames, encoding=encoding):
                    with self.subTest(side=side, pause=pause, **context):
                        self.assertEqual(d.status, "STOP_OBSTACLE")
                        i = context["frame"]
                        if 4 <= i < 4+pause:
                            self.assertFalse(guard._tracks.turning)
                            self.assertEqual(guard._tracks.turn_memory, not context["posed"])
                        if i == 4+pause:
                            self.assertTrue(guard._tracks.turning)


class MissionV11Tests(unittest.TestCase):
    stop = ObservationPose("P", "mall", 1., 2., 0.)

    def test_each_earlier_cancellation_remains_auditable_after_handover(self):
        for encode, (count, old), tied in product(
                (float, float32), ((2, 1), (4, 1), (4, 2), (4, 3)), (False, True)):
            with self.subTest(encode=encode, count=count, old=old, tied=tied):
                mission = MissionFSM([self.stop])
                mission.start(BASE)
                for goal in range(1, count+1):
                    if goal > 1:
                        mission.resume()
                    goto, = mission.drain_commands()
                    self.assertEqual((goto.command_type, goto.goal_id), ("GOTO", goal))
                    end = BASE + goal/4
                    moving = MotionStatus(goal, "MOVING", False, encode(end-.125))
                    self.assertTrue(mission.on_status(moving, received_at_s=end-.125))
                    mission.inhibit("blind", end-.0625, source="DEPTH_BLIND")
                    cancel, = mission.drain_commands()
                    self.assertEqual((cancel.command_type, cancel.goal_id), ("CANCEL", goal))
                    stopped = MotionStatus(goal, "STOPPED", True, encode(end))
                    self.assertTrue(mission.on_status(stopped, received_at_s=end))
                    self.assertTrue(mission.clear_inhibit("DEPTH_BLIND"))
                self.assertEqual(mission.state, MotionState.YIELDING)
                self.assertIsNone(mission.cancel_pending_goal_id)
                stamp = encode(BASE + old/4 if tied else end+.06)
                report = MotionStatus(old, "MOVING", False, stamp)
                for ignored in (replace(report, synthetic=False),
                                replace(report, timestamp_s=encode(BASE+old/4-.125)),
                                replace(report, timestamp_s=encode(end+.25))):
                    self.assertFalse(mission.on_status(ignored, received_at_s=end+.0625))
                    self.assertFalse(mission.safety_latched)
                self.assertFalse(mission.on_status(report, received_at_s=end+.0625))
                self.assertEqual(mission.state, MotionState.FAULT)
                self.assertEqual(mission.active_inhibits["ESTOP_ESCALATION"],
                                 "cancelled_goal_still_moving")
                self.assertIsNone(mission.resume())
                self.assertFalse(mission.drain_commands())

    def window(self, encode, first=0., stopped=0., river=False):
        target = replace(self.stop, scene="river") if river else self.stop
        fence = RiverFence((0., 0.), 0., .95) if river else None
        mission = MissionFSM([target, replace(target, waypoint_id="Q")], river_fence=fence)
        pose = PoseSample(encode(BASE), target.x_m, target.y_m, target.yaw_rad, 1)
        if river:
            mission.observe_pose(pose, received_at_s=BASE)
        goal = mission.start(BASE).goal_id
        mission.drain_commands()
        success = MotionStatus(goal, "SUCCEEDED", True, encode(BASE+stopped))
        self.assertTrue(mission.on_status(success, received_at_s=BASE+stopped))
        for tick in (first, .25, .375, .5):
            if tick == .5:
                heartbeat = replace(success, state="STOPPED", timestamp_s=encode(BASE+tick))
                self.assertTrue(mission.on_status(heartbeat, received_at_s=BASE+tick))
            sample = replace(pose, timestamp_s=encode(BASE+tick))
            self.assertEqual(mission.observe_pose(sample, received_at_s=BASE+tick),
                             tick-first >= target.settle_time_s)
        self.assertEqual(mission.state, MotionState.SETTLING if first else MotionState.INSPECTING)
        return mission, goal, sample

    def test_delayed_failure_inside_standstill_blocks_inspection_and_dispatch(self):
        for encode, state, verified, first, offset in product(
                (float, float32), ("ABORTED", "CANCELLED"), (False, True), (0., .125), (0., .44)):
            with self.subTest(encode=encode, state=state, verified=verified, first=first, t=offset):
                mission, goal, _ = self.window(encode, first)
                reason = "drive failure" if verified else None
                failure = MotionStatus(goal, state, verified, encode(BASE+offset), reason)
                self.assertFalse(mission.on_status(failure, received_at_s=BASE+.51))
                self.assertEqual(mission.state, MotionState.BLOCKED_HOLD)
                self.assertEqual(mission.active_inhibits["CONTROLLER_FAULT"], reason or state)
                self.assertEqual(mission._status_s, BASE+.5)
                self.assertIsNone(mission._inspection_s)
                self.assertFalse(mission.complete_observation(BASE+.52))
                self.assertEqual([(c.command_type, c.goal_id) for c in mission.drain_commands()],
                                 [("CANCEL", goal)])

    def test_pre_standstill_failure_and_untrusted_status_cannot_interrupt(self):
        for encode, state in product((float, float32), ("ABORTED", "CANCELLED")):
            with self.subTest(encode=encode, state=state):
                mission, goal, latest = self.window(encode, first=.125, stopped=.125)
                failure = MotionStatus(goal, state, False, encode(BASE+.44))
                for ignored in (replace(failure, timestamp_s=encode(BASE)),
                                replace(failure, synthetic=False), replace(failure, goal_id=goal+1)):
                    self.assertFalse(mission.on_status(ignored, received_at_s=BASE+.51))
                final = replace(latest, timestamp_s=BASE+.625)
                self.assertTrue(mission.observe_pose(final, received_at_s=final.timestamp_s))
                self.assertTrue(mission.complete_observation())

    def test_intervening_pose_excursion_requires_a_new_continuous_window(self):
        for encode, first, excursion in product((float, float32), (0., .125),
                                                (dict(x_m=1.16), dict(y_m=2.16), dict(yaw_rad=.16))):
            with self.subTest(encode=encode, first=first, excursion=excursion):
                mission, goal, latest = self.window(encode, first)
                delayed = replace(latest, timestamp_s=encode(BASE+.44), **excursion)
                self.assertFalse(mission.observe_pose(delayed, received_at_s=BASE+.51))
                self.assertEqual(mission.state, MotionState.SETTLING)
                self.assertIsNone(mission._inspection_s)
                self.assertIsNone(mission._settled_since)
                self.assertEqual(mission._settle_after_s, latest.timestamp_s)
                self.assertEqual(mission._latest_pose, latest)
                self.assertEqual(mission._pose_s, latest.timestamp_s)
                self.assertFalse(mission.complete_observation(BASE+.52))
                self.assertFalse(mission.observe_pose(latest))  # replay cannot restart settlement
                self.assertIsNone(mission._settled_since)
                for tick in (.5625, .75, .9375, 1.):
                    sample = replace(latest, timestamp_s=encode(BASE+tick))
                    self.assertFalse(mission.observe_pose(sample, received_at_s=BASE+tick))
                    self.assertFalse(mission.complete_observation())
                    self.assertFalse(mission.drain_commands())
                final = replace(latest, timestamp_s=encode(BASE+1.0625))
                self.assertTrue(mission.observe_pose(final, received_at_s=final.timestamp_s))
                self.assertTrue(mission.complete_observation())
                self.assertEqual([c.goal_id for c in mission.drain_commands()], [goal+1])

    def test_delayed_degraded_pose_or_fence_violation_faults(self):
        cases = ((dict(quality_ok=False), "localization_degraded"),
                 (dict(localization_epoch=2), "localization_epoch_changed"),
                 (dict(x_m=.94), "river_geofence"))  # still inside XY tolerance
        for encode, first, (changes, reason) in product((float, float32), (0., .125), cases):
            with self.subTest(encode=encode, first=first, reason=reason):
                river = reason == "river_geofence"
                mission, goal, latest = self.window(encode, first, river=river)
                delayed = replace(latest, timestamp_s=encode(BASE+.44), **changes)
                self.assertFalse(mission.observe_pose(delayed, received_at_s=BASE+.51))
                self.assertEqual(mission.state, MotionState.FAULT)
                source = "RIVER_GEOFENCE" if river else "LOCALIZATION_STALE"
                self.assertEqual(mission.active_inhibits[source], reason)
                self.assertIsNone(mission._inspection_s)
                self.assertIsNone(mission._settled_since)
                self.assertEqual(mission._latest_pose, latest)
                self.assertFalse(mission.complete_observation(BASE+.52))
                self.assertEqual([(c.command_type, c.goal_id) for c in mission.drain_commands()],
                                 [("CANCEL", goal)])

    def test_delayed_safe_or_out_of_window_pose_preserves_settlement(self):
        for encode in (float, float32):
            with self.subTest(encode=encode):
                mission, _, latest = self.window(encode, first=.125)
                safe = replace(latest, timestamp_s=encode(BASE+.44), x_m=1.1)
                for ignored in (safe, replace(safe, synthetic=False, quality_ok=False),
                                replace(safe, timestamp_s=encode(BASE+.0625), quality_ok=False)):
                    self.assertFalse(mission.observe_pose(ignored, received_at_s=BASE+.51))
                    self.assertEqual(mission._latest_pose, latest)
                    self.assertEqual(mission._pose_s, latest.timestamp_s)
                final = replace(latest, timestamp_s=BASE+.625)
                self.assertTrue(mission.observe_pose(final, received_at_s=final.timestamp_s))
                self.assertFalse(mission.observe_pose(safe))
                self.assertTrue(mission.complete_observation())


class PatrolV11Tests(unittest.TestCase):
    depth = ((2.,) * 100,) * 100

    def api(self, store, path, body=None):
        # Exercise the real console request/response codecs without a listening port.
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
                self.assertEqual(response.status, 200, raw)
                return json.loads(raw)

    def reviewed_event(self, store, synthetic):
        frame = CaptureBundle("before", BASE, "mall", "P", 0, "before.jpg", None,
                              Pose2D(0., 0., 0.), 1, 1, "v1", True, .6, synthetic=synthetic,
                              intrinsics=Intrinsics(50, 50, 50, 50, 100, 100))
        pipe = VisionPipeline(calibration=None if synthetic else chest_d435().matrix)
        event, = pipe.process(frame, [Detection("通道占用")], depth_m=self.depth).events
        self.assertEqual(event.loc_status, "verified")
        self.api(store, "events", event_to_dict(replace(event, event_id="M02")))
        self.api(store, "events/mall/M02/review", dict(decision="改判", category="杂物堆放"))
        return store.get("mall", "M02")

    def test_m02_interrupt_then_second_cancel_escalates_old_patrol_motion(self):
        for encode, synthetic in product((float, float32), (False, True)):
            with self.subTest(encode=encode, synthetic=synthetic), tempfile.TemporaryDirectory() as tmp:
                target = ObservationPose("P", "mall", 1., 2., 0., synthetic=synthetic)
                mission = MissionFSM([target], synthetic=synthetic, map_epoch=1)
                store = EventStore(Path(tmp) / "ledger.json", mission=mission)
                event = self.reviewed_event(store, synthetic)
                mission.start(BASE)
                patrol, = store.drain_commands()
                self.assertEqual((patrol.command_type, patrol.goal_id), ("GOTO", 1))
                req = RecheckRequest("r", "M02", "mall", 1, event.recheck_pose,
                                     event.target_xy_m, event.category, synthetic=synthetic)
                posted = self.api(store, "rechecks", asdict(req))
                self.assertEqual(posted["status"], "active")
                self.assertEqual(posted["request"]["original_category"], "通道占用")
                for goal in (1, 2):
                    if goal == 2:
                        recheck, = store.drain_commands()
                        self.assertEqual((recheck.command_type, recheck.goal_id), ("GOTO", 2))
                        self.assertEqual(recheck.target_pose, event.recheck_pose)
                        mission.inhibit("blind", BASE+.1875, source="DEPTH_BLIND")
                    cancel, = store.drain_commands()
                    self.assertEqual((cancel.command_type, cancel.goal_id), ("CANCEL", goal))
                    stop = MotionStatus(goal, "CANCELLED", True, encode(BASE+goal/8),
                                        synthetic=synthetic)
                    self.assertTrue(mission.on_status(stop, received_at_s=stop.timestamp_s))
                self.assertTrue(mission.clear_inhibit("DEPTH_BLIND"))
                for i in range(1, 15):
                    moving = MotionStatus(1, "MOVING", False, encode(BASE+.25+i/16),
                                          synthetic=synthetic)
                    self.assertFalse(mission.on_status(moving, received_at_s=moving.timestamp_s))
                    self.assertEqual(mission.state, MotionState.FAULT)
                    self.assertIsNone(mission.resume())
                    self.assertFalse(store.drain_commands())
                feedback = self.api(store, "mission/status")
                self.assertEqual(feedback["motion_state"], "FAULT")
                self.assertIn("ESTOP_ESCALATION", feedback["active_inhibits"])
                self.assertEqual(feedback["blockage_reason"], "cancelled_goal_still_moving")
                self.assertEqual(feedback["active_recheck_id"], "r")
                self.assertIsNone(self.api(store, "rechecks/r")["result"])

    def test_ordinary_patrol_associates_reviewed_hazard_after_restart(self):
        cases = ((Detection("通道占用"), True), (Detection("杂物堆放"), True),
                 (Detection("设施外观异常"), False), (Detection("通道占用", (.7, .4, .9, .6)), False),
                 (Detection("通道占用", needs_closeup=True), False))
        for synthetic in (False, True):
            with tempfile.TemporaryDirectory() as tmp, ThreadPoolExecutor(1) as executor:
                store = EventStore(Path(tmp) / "ledger.json")
                event = self.reviewed_event(store, synthetic)
                history = EventStore(store.path).events()
                self.assertEqual(history, (event,))
                for asynchronous, (row, merge) in product((False, True), cases):
                    with self.subTest(synthetic=synthetic, asynchronous=asynchronous, row=row):
                        shot = replace(event.original_capture, capture_id="next", image_ref="next.jpg",
                                       timestamp_s=BASE+10.)
                        detector = ReplayDetector({"next": [row]}, synthetic=synthetic)
                        pipe = VisionPipeline(detector, calibration=None if synthetic else chest_d435().matrix)
                        if asynchronous:
                            pending = pipe.submit(executor, shot, depth_m=self.depth)
                            result = pending.result(existing_events=history)
                        else:
                            result = pipe.process(shot, depth_m=self.depth, existing_events=history)
                        self.assertIsNone(result.recheck_result)
                        self.assertEqual(result.merged_event_ids, ("M02",) if merge else ())
                        self.assertEqual(len(result.events), int(not merge))

    def test_association_is_symmetric_and_preserves_scope_and_time_limits(self):
        with tempfile.TemporaryDirectory() as tmp:
            event = self.reviewed_event(EventStore(Path(tmp) / "ledger.json"), True)
            raw = replace(event, category="通道占用", review=None, work_order=None)
            other = replace(raw, category="设施外观异常",
                            review=replace(event.review, category="设施外观异常"))
            for candidate in (raw, other):
                self.assertTrue(associated(event, candidate))
                self.assertTrue(associated(candidate, event))
                for change in (dict(map_epoch=2), dict(timestamp_s=BASE+121.)):
                    outside = replace(candidate.original_capture, **change)
                    self.assertFalse(associated(event, replace(candidate, original_capture=outside)))
