"""Round-7 regressions for depth, controller ordering and urgent notifications."""
from concurrent.futures import ThreadPoolExecutor
from ctypes import c_float
from dataclasses import replace
import importlib.util
from itertools import product
import math
from pathlib import Path
import sys
import threading
import unittest
from unittest.mock import patch

from patrol_vn.contracts import (CaptureBundle, MotionState, MotionStatus, ObservationPose,
                                 Pose2D, PoseSample)
from patrol_vn.depth_guard import DepthGuard, _Hit, native_intrinsics
from patrol_vn.geo import SE2, chest_d435
from patrol_vn.mission_fsm import MissionFSM
from patrol_vn.vision_pipeline import Detection, ReplayDetector, VisionPipeline

try:
    import numpy as np
except ImportError:
    np = None

GROUND = [(2., y, 0.) for y in (-.4, 0., .4)]
BACKENDS = (False, True) if np is not None else (False,)


class DepthClockV9Tests(unittest.TestCase):
    def test_reset_between_ticks_rejects_queued_captures(self):
        for backend, real in product(BACKENDS, (False, True)):
            with self.subTest(numpy=backend, real=real):
                guard = DepthGuard(use_numpy=backend, require_vectorized=backend, synthetic=not real,
                                   camera=replace(chest_d435(), calibrated=True))
                guard.watchdog(.000135)
                self.assertFalse(guard.process_points(
                    GROUND, timestamp_s=.000100, now_s=.005283).stop)
                if real:
                    with self.assertRaisesRegex(ValueError, "trusted reset timestamp required in real mode"):
                        guard.reset("radar_clear")
                    self.assertEqual(guard._last_s, .000100)
                    guard.reset("radar_clear", now_s=.007305)
                else:
                    guard.reset("radar_clear")
                cutoff = .007305 if real else .005283
                guard.reset("manual", now_s=.000200)
                for t in (.002214, .005283, cutoff):
                    self.assertEqual(guard.process_points(
                        GROUND, timestamp_s=t, now_s=.007306).status, "FAULT_STALE_DEPTH")
                self.assertFalse(guard.process_points(
                    GROUND, timestamp_s=.007307, now_s=.007307).stop)

    def test_rejected_reads_and_watchdog_advance_receipt_watermark(self):
        for backend in BACKENDS:
            guard = DepthGuard(use_numpy=backend)
            self.assertEqual(guard.process_points(
                GROUND, timestamp_s=1., now_s=1.5).status, "FAULT_STALE_DEPTH")
            self.assertEqual(guard._receipt_watermark_s, 1.5)
            self.assertEqual(guard.process(
                {}, timestamp_s=1.6, now_s=1.75).status, "FAULT_MALFORMED_DEPTH")
            guard.reset("manual")
            self.assertEqual(guard._reset_after_s, 1.75)
            with self.assertRaises(ValueError):
                guard.process_points(GROUND, timestamp_s=1.8, now_s=1.9, speed_mps=math.nan)
            self.assertEqual(guard._receipt_watermark_s, 1.9)
            tick = np.float32(2.) if np is not None else 2.
            guard.watchdog(tick)
            for stamp in (1., -1., math.nan, math.inf, True):
                guard.watchdog(stamp)
                guard.process_points(GROUND, timestamp_s=1., now_s=stamp)
            self.assertIs(type(guard._receipt_watermark_s), float)
            self.assertEqual(guard._receipt_watermark_s, 2.)
            guard.reset("manual")
            self.assertTrue(guard.process_points(GROUND, timestamp_s=2., now_s=2.).stop)

    def test_untimed_reset_in_flight_captures_receipt_before_measurement(self):
        for backend in BACKENDS:
            guard = DepthGuard(use_numpy=backend)
            entered, release = threading.Event(), threading.Event()

            def delayed():
                entered.set()
                if not release.wait(2):
                    raise TimeoutError
                yield from GROUND

            with ThreadPoolExecutor(1) as pool:
                pending = pool.submit(guard.process_points, delayed(), timestamp_s=1., now_s=1.125)
                try:
                    self.assertTrue(entered.wait(2))
                    guard.reset("reverse_verified")
                finally:
                    release.set()
                self.assertEqual(pending.result().status, "FAULT_STALE_DEPTH")
            self.assertEqual(guard.process_points(
                GROUND, timestamp_s=1.10, now_s=1.14).status, "FAULT_STALE_DEPTH")
            self.assertFalse(guard.process_points(GROUND, timestamp_s=1.15, now_s=1.15).stop)


class LateralV9Tests(unittest.TestCase):
    def test_short_occlusion_preserves_only_measured_inward_steps(self):
        for backend, posed in product(BACKENDS, (False, True)):
            guard = DepthGuard(use_numpy=backend)
            for i in range(8):
                t = i/30
                pose = Pose2D(.25*t, 0., 0.) if posed else None
                x = .953-.25*t
                points = [(x+.011, .570+.008*j, .35) for j in range(12)]
                if i not in (3, 4, 7):
                    points.append((x, .642-.25*t, .35))
                d = guard.process_points(GROUND+points, timestamp_s=t, now_s=t,
                                         speed_mps=.25, pose=pose)
                self.assertEqual(d.status, "STOP_BLIND_LATCHED" if i == 7 else "CLEAR")
                tr, = guard._tracks.approaches
                if i in (3, 4):
                    self.assertEqual(tr.inward_steps, 2)
                    self.assertFalse(tr.approaching)
                if i == 5:
                    self.assertTrue(tr.approaching)
                    self.assertEqual(tr.inward_steps, 3)

    def test_merged_from_first_frame_tracks_motion_past_the_static_minimum(self):
        for backend, posed, side, speed in product(BACKENDS, (False, True), (-1, 1), (.15, .25, .70)):
            with self.subTest(numpy=backend, posed=posed, side=side, speed=speed):
                guard = DepthGuard(use_numpy=backend)
                last = math.ceil(.045*30/speed)
                for i in range(last+2):
                    t = i/30
                    x = .985-.25*t
                    pose = Pose2D(.25*t, 0., 0.) if posed else None
                    points = [(x+.011, side*(.570+.008*j), .35) for j in range(12)]
                    if i <= last:
                        points.append((x, side*(.590+speed*(last-i)/30), .35))
                    d = guard.process_points(GROUND+points, timestamp_s=t, now_s=t,
                                             speed_mps=.25, pose=pose)
                    self.assertEqual(d.status, "STOP_BLIND_LATCHED" if i > last else "CLEAR")
                    if i <= last:
                        tr, = guard._tracks.approaches
                        self.assertAlmostEqual(abs(tr.cluster.edge.y), .570)
                        if i:
                            self.assertAlmostEqual(tr.moving_edge.x, x)
                            self.assertEqual(tr.inward_steps, i)
                        if i == last:
                            self.assertTrue(tr.approaching)

    def test_recovered_parent_cannot_continue_on_an_already_visible_neighbor(self):
        for backend, posed, side in product(BACKENDS, (False, True), (-1, 1)):
            with self.subTest(numpy=backend, posed=posed, side=side):
                guard = DepthGuard(use_numpy=backend)
                for i in range(4):
                    t = i/30
                    x = .920-.25*t
                    # Separate surfaces throughout. At loss only the neighbour
                    # lies inside the old edge's 15 x 40 x 40 mm recovery box.
                    points = [(x+.012, side*.570, .35)]
                    if i < 3:
                        points.append((x, side*(.639-.020*i), .35))
                    pose = Pose2D(.25*t, 0., 0.) if posed else None
                    d = guard.process_points(GROUND+points, timestamp_s=t, now_s=t,
                                             speed_mps=.25, pose=pose)
                    if i == 2:
                        tr, = [tr for tr in guard._tracks.approaches if tr.approaching]
                        self.assertIsNone(tr.moving_edge)
                    self.assertEqual(d.status, "STOP_BLIND_LATCHED" if i == 3 else "CLEAR")

    def test_static_projection_respects_two_mm_progress_in_either_axis(self):
        for backend, side, posed in product(BACKENDS, (-1, 1), (True, False)):
            guard = DepthGuard(use_numpy=backend)
            guard.process_points(GROUND + [(.96, side*.620, .35)], timestamp_s=0., now_s=0.)
            delta = SE2(-.013, .004, side*.01) if posed else None
            static = guard._static_surface(guard._tracks.approaches, delta, .013)
            x, y = delta.apply((.96, side*.620)) if posed else (.947, side*.620)
            for dx, dy, dz, expected in ((.007, .007, .007, True), (-.0019, -.0019, 0., True),
                                         (-.0021, 0., 0., False), (0., -.0021, 0., False),
                                         (0., 0., .0081, False)):
                self.assertEqual(static(_Hit(x+dx, y+side*dy, .35+dz, 0., 0.)), expected)


class MissionV9Tests(unittest.TestCase):
    base = 1_000_000.
    stop = ObservationPose("P", "mall", 1., 2., 0., settle_time_s=0.)
    terminals = ("STOPPED", "CANCELLED", "ABORTED")

    def clocks(self):
        # The older stop and later motion alias at binary32 precision. Also
        # exercise an exact tie and a genuinely older stop on a binary64 clock.
        old, moving = self.base + .040, self.base + .060
        self.assertEqual(c_float(old).value, c_float(moving).value)
        return (("float32", c_float(old).value, c_float(moving).value),
                ("float64", old, moving), ("float64 tie", moving, moving))

    def start_goal(self):
        mission = MissionFSM([self.stop, replace(self.stop, waypoint_id="Q")])
        goal = mission.start(self.base).goal_id
        mission.drain_commands()
        return mission, goal

    def test_cancel_rejects_older_and_tied_stops_after_nonterminal_or_unverified_status(self):
        vetoes = (("MOVING", False), ("MOVING", True), ("ACK", False), ("SUCCEEDED", True),
                  ("STOPPED", False), ("CANCELLED", False), ("ABORTED", False))
        for (clock, older, tick), (state, verified), terminal in product(
                self.clocks(), vetoes, self.terminals):
            with self.subTest(clock=clock, state=state, verified=verified, terminal=terminal):
                mission, goal = self.start_goal()
                mission.replan(mapped=True, now_s=self.base)
                veto = MotionStatus(goal, state, verified, tick)
                self.assertFalse(mission.on_status(veto, received_at_s=tick))
                self.assertFalse(mission.on_status(replace(veto, timestamp_s=self.base)))
                stop = MotionStatus(goal, terminal, True, older)
                self.assertFalse(mission.on_status(stop, received_at_s=tick))
                self.assertEqual(mission.cancel_pending_goal_id, goal)
                self.assertEqual(mission.state, MotionState.CANCEL_PENDING)
                self.assertEqual([c.command_type for c in mission.drain_commands()], ["CANCEL"])
                fresh = self.base + .1875
                self.assertTrue(mission.on_status(replace(stop, timestamp_s=fresh), received_at_s=fresh))
                self.assertEqual([c.goal_id for c in mission.drain_commands()], [goal + 1])

    def test_delayed_verified_standstill_replay_cannot_release_or_settle(self):
        for (clock, _, tick), cancelling in product(self.clocks(), (True, False)):
            with self.subTest(clock=clock, cancelling=cancelling):
                mission, goal = self.start_goal()
                if cancelling:
                    mission.replan(mapped=True, now_s=self.base)
                now = tick + .01
                mission.watchdog(now, camera_s=now, localization_s=now, network_s=now)
                stop = MotionStatus(goal, "STOPPED" if cancelling else "SUCCEEDED", True, tick)
                self.assertFalse(mission.on_status(stop, received_at_s=tick))
                self.assertFalse(mission.on_status(stop, received_at_s=now))
                self.assertEqual(mission.state, MotionState.CANCEL_PENDING if cancelling else MotionState.MOVING)
                self.assertFalse(mission.complete_observation())
                fresh = self.base + .1875
                self.assertTrue(mission.on_status(replace(stop, timestamp_s=fresh), received_at_s=fresh))

    def test_fresh_cancel_ack_can_share_issue_tick(self):
        mission, goal = self.start_goal()
        tick = self.base + .01  # An unambiguous binary64 tick.
        mission.replan(mapped=True, now_s=tick)
        self.assertTrue(mission.on_status(MotionStatus(goal, "STOPPED", True, tick)))
        self.assertEqual([c.command_type for c in mission.drain_commands()], ["CANCEL", "GOTO"])

    def test_motion_vetoes_seen_and_unseen_success_or_stop_in_both_orders(self):
        for (clock, older, tick), first, state in product(
                self.clocks(), (False, True), ("SUCCEEDED", "STOPPED")):
            with self.subTest(clock=clock, prior_success=first, state=state):
                mission, goal = self.start_goal()
                if first:
                    success = MotionStatus(goal, "SUCCEEDED", True, older)
                    self.assertTrue(mission.on_status(success, received_at_s=tick))
                    self.assertTrue(mission.observe_pose(PoseSample(tick, 1., 2., 0., 1)))
                self.assertTrue(mission.on_status(MotionStatus(goal, "MOVING", False, tick),
                                                  received_at_s=tick))
                self.assertFalse(mission.on_status(MotionStatus(goal, state, True, older)))
                self.assertFalse(mission.observe_pose(PoseSample(tick + .01, 1., 2., 0., 1),
                                                      received_at_s=tick + .01))
                self.assertFalse(mission.complete_observation())
                self.assertEqual(mission.state, MotionState.MOVING)
                self.assertFalse(mission.drain_commands())
                fresh = self.base + .1875
                self.assertTrue(mission.on_status(MotionStatus(goal, "SUCCEEDED", True, fresh),
                                                  received_at_s=fresh))
                self.assertTrue(mission.observe_pose(PoseSample(fresh, 1., 2., 0., 1)))
                self.assertTrue(mission.complete_observation())
                self.assertEqual([c.goal_id for c in mission.drain_commands()], [goal + 1])

    def test_unverified_arrival_requires_newer_verified_standstill(self):
        for state in ("ACK", "SUCCEEDED", "STOPPED"):
            with self.subTest(state=state):
                mission, goal = self.start_goal()
                self.assertTrue(mission.on_status(MotionStatus(goal, state, False, self.base)))
                self.assertFalse(mission.on_status(MotionStatus(goal, "STOPPED", True, self.base)))
                self.assertFalse(mission.on_status(MotionStatus(goal, "SUCCEEDED", True, self.base)))
                fresh = self.base + .125
                self.assertTrue(mission.on_status(MotionStatus(goal, "STOPPED", True, fresh),
                                                  received_at_s=fresh))
                if state == "SUCCEEDED":
                    self.assertEqual(mission.state, MotionState.SETTLING)


class VisionV9Tests(unittest.TestCase):
    def test_urgent_notifier_failures_preserve_all_events_and_callbacks(self):
        frame = CaptureBundle("c", 1., "river", "P", 0, "shot.png", None, Pose2D(0, 0, 0),
                              1, 1, "v1", True, .6, intrinsics=native_intrinsics(64, 48))
        rows = [Detection("包裹占道"), Detection("落水", (.1, .2, .3, .4)),
                Detection("落水", (.7, .2, .9, .4))]
        expected = VisionPipeline().process(frame, rows)
        self.assertEqual([event.urgent for event in expected.events], [True, True, False])
        with ThreadPoolExecutor(max_workers=1) as executor:
            for threaded, failures in product((False, True), (1, 2)):
                with self.subTest(threaded=threaded, failures=failures):
                    calls = []

                    def notify(event):
                        calls.append(event)
                        if len(calls) <= failures:
                            raise RuntimeError("notifier offline")

                    pipe = VisionPipeline(ReplayDetector({"c": rows}), on_urgent=notify)
                    self.assertEqual(pipe.urgent_callback_failures, 0)
                    with self.assertLogs("patrol_vn.vision_pipeline", level="ERROR") as logs:
                        if threaded:
                            result = pipe.submit(executor, frame).result()
                        else:
                            result = pipe.process(frame)
                    self.assertEqual(result, expected)
                    self.assertEqual(tuple(calls), result.events[:2])
                    self.assertEqual(pipe.urgent_callback_failures, failures)
                    self.assertEqual(len(logs.records), failures)
                    self.assertTrue(all(record.exc_info for record in logs.records))


class WallGeometryV9Tests(unittest.TestCase):
    def test_connected_trace_can_exit_either_border_but_cannot_cross_a_void(self):
        intr = native_intrinsics(32, 32)
        for backend in BACKENDS:
            guard = DepthGuard(intrinsics=intr, use_numpy=backend)
            for side in (-1, 1):
                for start, steps, connected in ((0, 0, False), (0, 1, True), (3, 2, False),
                                                (3, 3, True), (9, 4, False)):
                    with self.subTest(backend=backend, side=side, start=start, steps=steps):
                        # A diagonal silhouette ends either at the image edge
                        # or on a foreground/background jump inside the image.
                        depth = [[1.5]*32 for _ in range(32)]
                        col = start if side < 0 else 31-start
                        for i in range(steps+1):
                            depth[31-i][col+side*min(i, start)] = .8+.001*i
                        if backend:
                            depth = np.array(depth, dtype=np.float32)
                        hit = _Hit(.8, side*.55, .45, col+.5, 31.5)
                        faces = guard._continuous_faces(depth, intr, {}, [hit], False)
                        self.assertEqual(hit in faces, connected)

    def test_tls_suppresses_endpoint_noise_and_rejects_nonplanar_faces(self):
        intr = native_intrinsics(640, 480)
        guard = DepthGuard(intrinsics=intr, use_numpy=False)

        def wall(angle, offset):
            c, s = math.cos(angle), math.sin(angle)
            samples = []
            for row in range(8):
                for i in range(-20, 21):
                    d, a = .9 + offset(i), .004*i
                    samples.append(_Hit(c*d-s*a, s*d+c*a, .5+.02*row, 320+i, 460-8*row))
            return guard._wall_patch(samples, intr)

        for side in (-1, 1):
            theta = side*math.radians(73)
            turn = side*math.radians(3)
            # Opposite half-millimetre errors at the two ends bias a
            # two-point estimate by 6.25 mrad across this 16 cm span.
            before = wall(theta, lambda i: .0005*i/20 if abs(i) == 20 else 0.)
            after = wall(theta+turn, lambda i: -.0005*i/20 if abs(i) == 20 else 0.)
            self.assertAlmostEqual(before.normal, theta, delta=.001)
            self.assertAlmostEqual(after.distance, .9, delta=.0001)
            ok, inferred = guard._patch_turn(before, after, intr, None, False)
            self.assertTrue(ok)
            self.assertAlmostEqual(inferred.yaw_rad, turn, delta=.002)
            for motion, expected in ((SE2(0., 0., turn), True), (SE2(.002, 0., turn), False),
                                     (SE2(0., 0., -turn), False)):
                self.assertEqual(guard._patch_turn(before, after, intr, motion, False)[0], expected)
            near = wall(theta, lambda i: 0.)
            shifted = wall(theta+turn, lambda i: .002)
            self.assertFalse(guard._patch_turn(near, shifted, intr, None, False)[0])
            self.assertIsNone(wall(theta, lambda i: .015*(i/20)**2))
            self.assertIsNone(wall(theta, lambda i: .02 if i > 0 else 0.))


@unittest.skipUnless(np is not None and importlib.util.find_spec("mujoco"), "optional MuJoCo and NumPy")
class SimulatorV9Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root = Path(__file__).resolve().parents[1]
        with patch.object(sys, "path", [str(root), *sys.path]):
            from scripts import verify_mujoco_acceptance
        cls.sim = verify_mujoco_acceptance

    def test_bottom_corner_and_quantized_post_exits(self):
        # Reproduce both lateral exits and the last-pixel reprojection
        # of an interior post corner on the return sweep.
        for y, angles in ((-.72, (-85, -90, -95, -100, -105, -110)),
                          (-.71, (-9, -6)), (.70, (10, 9)), (-.72, (-52, -51)),
                          (-.705, (-9, -6)), (.701, (10, 9))):
            world = self.sim.World(wall=(1.6, 1.), post=(.65, y, .4))
            guards = {(backend, quantized, odometry): DepthGuard(
                intrinsics=world.intr, use_numpy=backend)
                for backend in BACKENDS for quantized in (False, True) for odometry in (False, True)}
            for i, angle in enumerate(angles):
                yaw, t = math.radians(angle), i/30
                self.assertEqual(world.place(0., yaw=yaw)[0], 0)
                depth = world.depth()
                for quantized, raster in ((False, depth), (True, self.sim.depth_mm(depth))):
                    for backend in BACKENDS:
                        sensor = guards[backend, quantized, False]
                        measure = sensor._vector_hits if backend else sensor._scalar_hits
                        reading = measure(raster if backend else raster.tolist(), .65, world.intr)
                        for odometry in (False, True):
                            with self.subTest(y=y, angle=angle, mm=quantized, pose=odometry,
                                              numpy=backend):
                                guard = guards[backend, quantized, odometry]
                                pose = Pose2D(0., 0., yaw) if odometry else None
                                result = guard._update(t, t, 0., None, False, pose,
                                                       lambda _: (reading, world.intr))
                                self.assertFalse(result.latched)
                                self.assertIn(result.status, ("STOP_OBSTACLE", "CLEAR"))
                                if angle == -110:
                                    self.assertEqual(result.status, "CLEAR")
                                    self.assertFalse(guard._tracks.occluded)

    def test_quantized_plate_and_detached_strip_loss(self):
        plate = self.sim.v8_descent(.0005, .445, 5, quantized=True)
        strip = self.sim.v6_turning_loss(False, quantized=True)
        for case, loss_frame in ((plate, 5), (strip, 1)):
            self.assertEqual(case["wheel_contacts"], 0)
            self.assertEqual(case["disappeared_s"], loss_frame/30)
            self.assertEqual(case["statuses"], {
                prefix+mode: "STOP_BLIND_LATCHED"
                for prefix in ("", "scalar_") for mode in ("with_pose", "without_pose")
            })

    def test_stationary_neighbor_cannot_hide_the_last_pixel(self):
        self.assertIn("test_v9_closure", self.sim.CLOSURE_MODULES)
        for side in (-1, 1):
            world = self.sim.World(oblique_deg=45*side, oblique_height_m=.35,
                                   upper_box=(1.245, side*.610, .175), upper_size=(.21, .04, .175))
            camera = replace(chest_d435(), calibrated=True)
            guards = {(backend, mm, posed): DepthGuard(
                camera=camera, synthetic=False, use_numpy=backend,
                require_vectorized=backend, intrinsics=world.intr)
                for backend, mm, posed in product(BACKENDS, (False, True), (False, True))}
            # Start just before the first slider sample. In the mirror
            # view the first visible samples already share the static cluster.
            for frame in range(10, 17):
                t = frame/30
                world.data.mocap_pos[0] = (.833, side*(.775-.70*t), .175)
                self.assertEqual(world.place(.25*t)[1], 0)
                depth = world.depth()
                for mm, raster in ((False, depth), (True, self.sim.depth_mm(depth))):
                    for backend in BACKENDS:
                        sensor = guards[backend, mm, False]
                        measure = sensor._vector_hits if backend else sensor._scalar_hits
                        reading = measure(raster if backend else raster.tolist(), .65, world.intr)
                        for posed in (False, True):
                            with self.subTest(side=side, mm=mm, numpy=backend, pose=posed, frame=frame):
                                guard = guards[backend, mm, posed]
                                pose = Pose2D(.25*t, 0., 0.) if posed else None
                                d = guard._update(t, t, .25, None, False, pose,
                                                  lambda _: (reading, world.intr))
                                self.assertEqual(d.status, "STOP_BLIND_LATCHED" if frame == 16 else "CLEAR")
                                if frame == 15:
                                    tr, = guard._tracks.approaches
                                    self.assertTrue(tr.approaching)
                                    self.assertLess(tr.moving_edge.x + .25*t, 1.024)
                                    self.assertAlmostEqual(abs(tr.cluster.edge.y), .570, delta=.001)
