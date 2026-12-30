"""Round-11 regressions for blind crossings, silhouette pauses and controller timing."""
from concurrent.futures import ThreadPoolExecutor
from ctypes import c_float
from dataclasses import replace
import importlib.util
from itertools import permutations, product
import math
from pathlib import Path
import sys
import tempfile
from threading import Event
import unittest
from unittest.mock import Mock, patch

from patrol_vn.contracts import (CaptureBundle, MotionState, MotionStatus, ObservationPose,
                                 PatrolEvent, Pose2D, PoseSample, RecheckRequest)
from patrol_vn.event_store import EventStore
from patrol_vn.depth_guard import DepthGuard, _Hit, _Tracks, native_intrinsics
from patrol_vn.mission_fsm import MissionFSM


BASE = 1_000_000.
HAS_NUMPY = importlib.util.find_spec("numpy") is not None
BACKENDS = (False, True) if HAS_NUMPY else (False,)
GROUND = [(2., y, 0.) for y in (-.4, 0., .4)]


def float32(value):
    """A binary32 sample widened to a Python float, as on the wire."""
    return c_float(value).value


class MissionV13Tests(unittest.TestCase):
    target = ObservationPose("P", "mall", 1., 2., 0.)
    request = RecheckRequest("r", "M02", "mall", 1, target, (2., 2.), "通道占用", map_epoch=1)

    def command(self, source, kind, goal):
        commands = source.drain_commands()
        self.assertEqual([(c.command_type, c.goal_id) for c in commands], [(kind, goal)])
        return commands[0]

    def started(self, start, synthetic=True):
        target = replace(self.target, synthetic=synthetic)
        mission = MissionFSM([target, replace(target, waypoint_id="Q")], synthetic=synthetic)
        mission.start(start)
        self.command(mission, "GOTO", 1)
        return mission

    def test_historical_callback_preserves_live_dispatch_clock(self):
        with patch("time.monotonic", return_value=10.) as clock:
            mission = self.started(10.)
            for stamp in (10.125, 11.25):
                clock.return_value = stamp
                moving = MotionStatus(1, "MOVING", False, stamp)
                self.assertTrue(mission.on_status(moving, received_at_s=stamp))
            # A callback queued for over a second would trip the usual
            # divergence check and leave the mission frozen at 11.25.
            clock.return_value = 11.28
            old = MotionStatus(1, "MOVING", False, 10.125)
            self.assertFalse(mission.on_status(old, received_at_s=10.125))
            self.assertTrue(mission._monotonic_aligned)
            self.assertEqual(mission.request_recheck(self.request), "active")
            self.assertEqual(self.command(mission, "CANCEL", 1).issued_at_s, 11.28)
            clock.return_value = 11.30
            self.assertFalse(mission.on_status(MotionStatus(1, "STOPPED", True, 11.26)))
            self.assertFalse(mission.drain_commands())
            self.assertTrue(mission.on_status(MotionStatus(1, "STOPPED", True, 11.29)))
            self.command(mission, "GOTO", 2)

    def test_historical_receipt_cannot_switch_replay_to_monotonic(self):
        with patch("time.monotonic", return_value=10.):
            mission = self.started(20.)
            mission.on_status(MotionStatus(1, "MOVING", False, 10.), received_at_s=10.)
            self.assertFalse(mission._monotonic_aligned)

    def test_committed_dispatch_after_lock_and_directory_sync(self):
        for source, later_caller in product(("monotonic", "store", "caller"), (False, True)):
            with self.subTest(source=source, later_caller=later_caller), \
                    tempfile.TemporaryDirectory() as tmp, patch("time.monotonic", return_value=10.) as wall:
                live = wall if source == "monotonic" else Mock(return_value=10.)
                if live is not wall:
                    wall.return_value = 500.  # No automatic monotonic alignment.
                mission = self.started(10.)
                store = EventStore(Path(tmp) / "ledger.json", mission=mission,
                                   clock=live if source == "store" else None)
                capture = CaptureBundle("c", 1., "mall", "P", 0, "c.jpg", None,
                                        Pose2D(1., 2., 0.), 1, 1, "v1", True, .6)
                store.add(PatrolEvent("M02", capture, "通道占用", target_xy_m=(2., 2.),
                                      loc_status="verified", recheck_pose=self.target))
                store.review("mall", "M02", "确认")
                submitted = Event()
                sync = store._sync_directory

                def submit():
                    tick = 10.070 if later_caller else live()
                    submitted.set()
                    return store.request_recheck(self.request, now_s=tick,
                                                 clock=live if source == "caller" else None)

                def delayed_sync():
                    sync()
                    live.return_value = 10.055  # A further 25 ms to persist.

                with patch.object(store, "_sync_directory", delayed_sync), ThreadPoolExecutor(1) as pool:
                    with store._io_lock:
                        future = pool.submit(submit)
                        self.assertTrue(submitted.wait(5.))
                        live.return_value = 10.030
                        self.assertFalse(store.drain_commands())
                    self.assertEqual(future.result(timeout=5.), "active")
                issued = 10.070 if later_caller else 10.055
                self.assertEqual(self.command(store, "CANCEL", 1).issued_at_s, issued)
                queued = MotionStatus(1, "STOPPED", True, issued-.010)
                self.assertFalse(mission.on_status(queued, received_at_s=10.080))
                self.assertEqual(mission.state, MotionState.CANCEL_PENDING)
                self.assertFalse(store.drain_commands())
                self.assertTrue(mission.on_status(replace(queued, timestamp_s=10.090),
                                                  received_at_s=10.090))
                self.command(store, "GOTO", 2)

    def test_rounded_pre_cancel_standstill_cannot_authorize_handover(self):
        encoders = [float32]
        if HAS_NUMPY:
            import numpy as np
            encoders.append(np.float32)
        for encode, state, synthetic in product(encoders, ("STOPPED", "CANCELLED", "ABORTED"),
                                                (False, True)):
            with self.subTest(encode=encode, state=state, synthetic=synthetic):
                mission = self.started(BASE, synthetic)
                queued = MotionStatus(1, state, True, encode(BASE+.040), synthetic=synthetic)
                self.assertEqual(queued.timestamp_s, BASE+.0625)
                mission.replan(mapped=True, now_s=BASE+.055)
                self.assertEqual(self.command(mission, "CANCEL", 1).issued_at_s, BASE+.055)
                self.assertFalse(mission.on_status(queued, received_at_s=BASE+.075))
                self.assertEqual(mission.cancel_pending_goal_id, 1)
                self.assertFalse(mission.drain_commands())
                fresh = replace(queued, timestamp_s=encode(BASE+.125))
                self.assertTrue(mission.on_status(fresh, received_at_s=BASE+.125))
                self.command(mission, "GOTO", 2)

    def test_cancel_precision_boundary_and_exact_float64_ticks(self):
        cases = [(1., 1., False), (1023.5, 1023.5, False), (1024., 1024., False),
                 (BASE, BASE, False), (BASE, BASE+.020, True),
                 (BASE+.03125, BASE+.0625, True), (BASE+.031251, BASE+.0625, False)]
        if HAS_NUMPY:
            import numpy as np
            cases.extend([(1., np.float32(1.), False), (1., np.float64(1.), True),
                          (BASE, np.float64(BASE+.020), True)])
        for issue, stamp, accepted in cases:
            with self.subTest(issue=issue, stamp=stamp, dtype=type(stamp)):
                mission = self.started(issue-.25)
                mission.replan(mapped=True, now_s=issue)
                self.command(mission, "CANCEL", 1)
                report = MotionStatus(1, "STOPPED", True, stamp)
                self.assertEqual(mission.on_status(report, received_at_s=float(stamp)), accepted)
                if accepted:
                    self.command(mission, "GOTO", 2)
                else:
                    self.assertEqual(mission.state, MotionState.CANCEL_PENDING)
                    self.assertFalse(mission.drain_commands())

    def test_terminal_failure_halts_every_arrival_order(self):
        for synthetic, encode, failure, verified in product(
                (False, True), (float, float32), ("ABORTED", "CANCELLED"), (False, True)):
            samples = (("SUCCEEDED", True, 0.), ("MOVING", False, .375),
                       ("STOPPED", True, .5), (failure, verified, .4375))
            for order in permutations(samples):
                with self.subTest(synthetic=synthetic, encode=encode, order=order):
                    mission = self.started(BASE, synthetic)
                    receipt = BASE
                    for state, stopped, offset in order:
                        receipt = max(receipt, BASE+offset)
                        report = MotionStatus(1, state, stopped, encode(BASE+offset), synthetic=synthetic)
                        mission.on_status(report, received_at_s=receipt)
                    self.assertEqual(mission.active_inhibits.get("CONTROLLER_FAULT"), failure)
                    self.assertEqual(mission.state, MotionState.BLOCKED_HOLD)
                    self.command(mission, "CANCEL", 1)
                    for offset in (.5625, .75, .9375, 1.0625):
                        pose = PoseSample(encode(BASE+offset), 1., 2., 0., 1, synthetic=synthetic)
                        self.assertFalse(mission.observe_pose(pose, received_at_s=BASE+offset))
                    self.assertFalse(mission.complete_observation(BASE+1.065))
                    self.assertFalse(mission.completed)
                    self.assertFalse(mission.drain_commands())

    def test_delayed_failure_before_first_standstill_stays_out_of_scope(self):
        for state in ("ABORTED", "CANCELLED"):
            mission = self.started(0.)
            self.assertTrue(mission.on_status(MotionStatus(1, "SUCCEEDED", True, .2), received_at_s=.2))
            self.assertTrue(mission.on_status(MotionStatus(1, "MOVING", False, .375), received_at_s=.375))
            self.assertTrue(mission.on_status(MotionStatus(1, "STOPPED", True, .5), received_at_s=.5))
            self.assertFalse(mission.on_status(MotionStatus(1, state, False, .19), received_at_s=.51))
            self.assertFalse(mission.safety_latched)
            self.assertFalse(mission.drain_commands())

    def test_previous_goal_standstill_does_not_extend_replacement_window(self):
        mission = self.started(0.)
        self.assertTrue(mission.on_status(MotionStatus(1, "SUCCEEDED", True, .1), received_at_s=.1))
        self.assertEqual(mission.request_recheck(self.request, now_s=.2), "active")
        self.command(mission, "CANCEL", 1)
        self.assertTrue(mission.on_status(MotionStatus(1, "STOPPED", True, .25), received_at_s=.25))
        self.command(mission, "GOTO", 2)
        self.assertTrue(mission.on_status(MotionStatus(2, "SUCCEEDED", True, .5), received_at_s=.5))
        self.assertFalse(mission.on_status(MotionStatus(2, "CANCELLED", False, .44), received_at_s=.51))
        self.assertEqual(mission.state, MotionState.SETTLING)
        self.assertFalse(mission.safety_latched)
        self.assertFalse(mission.drain_commands())


class DepthV13Tests(unittest.TestCase):
    def test_six_clipped_steps_short_of_twelve_mm_and_visible_controls(self):
        # The 1 mm optical-Z encoding of the +45 degree crossing produces
        # 11.98693 mm total apparent travel. Two steps already suffice.
        step = .01198693/6
        cases = ((.895, .621304, step, True), (.895, .621304, .0016, False),
                 (.895, .700, step, False), (.910, .621304, step, False),
                 (.910, .621304, .0041, False), (.910, .621304, .0043, True))
        for backend, encode, side, posed, case in product(
                BACKENDS, (float, float32), (-1, 1), (False, True), cases):
            x, start, dy, confirm = case
            with self.subTest(backend=backend, encode=encode, side=side, posed=posed, case=case):
                guard = DepthGuard(use_numpy=backend)
                for i in range(8):
                    t = encode(i/30)
                    point = tuple(map(encode, (x, side*(start-i*dy), .35)))
                    pose = Pose2D(.25*t, 0., 0.) if posed else None
                    d = guard.process_points(GROUND+([point] if i < 7 else []), timestamp_s=t,
                                             now_s=t, speed_mps=.25, pose=pose)
                    self.assertEqual(d.status, "STOP_BLIND_LATCHED" if i == 7 and confirm else "CLEAR")
                    if i < 7:
                        tr, = guard._tracks.approaches
                        self.assertEqual(tr.inward_steps, i)
                        self.assertEqual(tr.approaching, confirm and i >= (2 if x == .895 else 6))

    def test_urgent_step_is_independent_of_merge_and_survives_loss(self):
        # Identical optical edge motion with a separate, newly joined or
        # already joined stationary neighbour. Pose isolates the lateral step.
        for backend, encode, side, merge, dy, lost in product(
                BACKENDS, (float, float32), (-1, 1), ("none", "new", "already"),
                (.0041, .00799129, .00999), (False, True)):
            with self.subTest(backend=backend, encode=encode, side=side, merge=merge, dy=dy, lost=lost):
                guard = DepthGuard(use_numpy=backend)
                for i in range(4):
                    cloud = list(GROUND)
                    if merge != "none":
                        x = .925 if merge == "new" and not i else .906
                        cloud.extend((x, side*(.57+j*.008), .35) for j in range(11))
                    if i < (2 if lost else 3):
                        cloud.append((.895, side*(.62-dy*i), .35))
                    t = encode(i/30)
                    d = guard.process_points([tuple(map(encode, p)) for p in cloud],
                                             timestamp_s=t, now_s=t, speed_mps=.50,
                                             pose=Pose2D(0., 0., 0.))
                    expected = ("CLEAR", "STOP_OBSTACLE", "STOP_BLIND_LATCHED" if lost else
                                "STOP_BLIND_APPROACH", "STOP_BLIND_LATCHED")
                    self.assertEqual(d.status, expected[i])
                    self.assertEqual(d.latched, i >= 2)
                    self.assertIsNone(d.nearest_m)
                    if i == 1:
                        tr, = guard._tracks.approaches
                        self.assertTrue(tr.provisional)
                        self.assertEqual(tr.inward_steps, 1)
                        self.assertFalse(tr.approaching)

    def test_urgent_step_still_requires_rate_bottom_margin_and_horizon(self):
        for backend, (x, y, dy, dt, speed) in product(BACKENDS, (
                (.895, .62, .0039, 1/30, .5), (.895, .62, .0079, 2/30, .5),
                (.895, .62, .0009, .005, .5), (.910, .62, .009, 1/30, .5),
                (.895, .62, .009, 1/30, .47), (.895, .80, .005, 1/30, .5))):
            with self.subTest(backend=backend, x=x, y=y, dy=dy, dt=dt, speed=speed):
                guard = DepthGuard(use_numpy=backend)
                for i in range(3):
                    points = [(x, y-i*dy, .35)] if i < 2 else []
                    d = guard.process_points(GROUND+points, timestamp_s=i*dt, now_s=i*dt,
                                             speed_mps=speed)
                    self.assertEqual(d.status, "CLEAR")

    def test_forward_and_inward_tip_and_neighbour_after_loss(self):
        for backend, joined in product(BACKENDS, (False, True)):
            with self.subTest(backend=backend, joined=joined):
                guard = DepthGuard(use_numpy=backend)
                for i, tip in enumerate(((.901, .620, .35), (.895, .611, .35), None)):
                    points = GROUND + ([tip] if tip else [])
                    if joined:
                        points.extend((.906, .57+.008*j, .35) for j in range(11))
                    elif i == 2:
                        # The centre matcher can associate this other object
                        # to the lost moving parent, outside its support gate.
                        points.append((.94, .642, .35))
                    d = guard.process_points(points, timestamp_s=i/30, now_s=i/30,
                                             speed_mps=.50, pose=Pose2D(0., 0., 0.))
                    self.assertEqual(d.status, ("CLEAR", "STOP_OBSTACLE", "STOP_BLIND_LATCHED")[i])

    def test_foreground_occlusion_needs_adjacent_unreduced_evidence(self):
        intr = native_intrinsics(32, 32)
        old = _Hit(.95, .1, .30, 12.5, 30.5)
        guard = DepthGuard(use_numpy=False)
        for dr, dc in product((-1, 0, 1), repeat=2):
            if not dr and not dc:
                continue
            for current, distance, descending, accept in (
                    (.89, 1, False, True), (.89, 2, False, False), (.89, 1, True, False),
                    (2., 1, False, False), (0., 1, False, False), (math.nan, 1, False, False)):
                depth = [[2.]*32 for _ in range(32)]
                depth[16][12] = current
                depth[16+dr*distance][12+dc*distance] = 1.599
                prior = _Tracks(descending={old} if descending else set())
                self.assertEqual(guard._pause_depth_matches(
                    depth, 12.5, 16.5, 1.59849, intr, old, prior), accept)

        # Even a known wall behind a foreground tip cannot replace that
        # tip when no adjacent ray observes the original depth.
        prior = _Tracks(silhouettes={old: [(0, -1, .943, 0, 1, 2.)]})
        depth = [[2.]*32 for _ in range(32)]
        depth[30][11] = .943
        self.assertFalse(guard._pause_depth_matches(depth, 12.5, 30.5, .935, intr, old, prior))

    def test_pause_does_not_hide_loss_descent_or_translation(self):
        for backend, cause in product(BACKENDS, ("silhouette", "lost", "descending", "shift", "hole")):
            with self.subTest(backend=backend, cause=cause):
                guard = DepthGuard(use_numpy=backend)
                depth = [[2.]*160 for _ in range(120)]
                for row in depth[-20:]:
                    row[80] = .935
                initial = guard.process(depth, timestamp_s=0., now_s=0., pose=Pose2D(0., 0., 0.))
                self.assertEqual(initial.status, "STOP_OBSTACLE")
                hidden = _Hit(.70, -.25, .5, 120., 125.)
                guard._tracks.occluded[guard._cell(hidden.x, hidden.y, hidden.z)] = hidden
                if cause == "descending":
                    guard._tracks.descending.add(next(h for h in guard._near
                                                      if h.u == 80.5 and h.v == 119.5))
                depth[-1][80] = {"lost": 2., "hole": 0.}.get(cause, .7)
                depth[-2][81] = .935
                pose = Pose2D(.001 if cause == "shift" else 0., 0., 0.)
                d = guard.process(depth, timestamp_s=.1, now_s=.1, pose=pose)
                self.assertEqual(d.status, "STOP_OBSTACLE" if cause == "silhouette" else
                                 "STOP_BLIND_LATCHED")


@unittest.skipUnless(HAS_NUMPY and importlib.util.find_spec("mujoco"), "optional MuJoCo and NumPy")
class SimulatorV13Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with patch.object(sys, "path", [str(Path(__file__).resolve().parents[1]), *sys.path]):
            from scripts import verify_mujoco_acceptance
        cls.sim = verify_mujoco_acceptance

    def crossing(self, speed, lateral, phase=0.):
        self.assertIn("test_v13_closure", self.sim.CLOSURE_MODULES)
        # The acceptance sweep covers the complete mirrored scalar matrix.
        # Replay the original positive-side failures here on both backends.
        for side, backend in ((1, False), (1, True), (-1, True)):
            with self.subTest(ego=speed, lateral=lateral, phase=phase, side=side, numpy=backend):
                r = self.sim._neighbor_run(3, side, lateral, angled_y=.605 if speed == .25 else .630,
                                           ego_speed=speed, loss_frame=16 if speed == .25 else 8,
                                           contact_hz=300, phase_s=phase, vectorized=backend,
                                           share_reading=True)
                self.assertEqual(r["histories"], 8)
                self.assertEqual(r["contact_hz"], 300)
                self.assertGreater(r["unbraked_control_contact_frames"], 0)
                self.assertEqual(r["wheel_contacts"], 0)
                if speed == .25:
                    self.assertEqual(r["stop_counts"]["loss"], 8)
                    self.assertEqual(r["earliest_stop_frame"], 16)
                else:
                    self.assertEqual(r["stop_counts"]["provisional"], 8)
                    self.assertEqual(r["stop_counts"]["predictive"], 8)
                    self.assertEqual(r["latest_stop_frame"], 6 if side > 0 else 2)
                    self.assertEqual(r["latest_latch_frame"], r["latest_stop_frame"]+1)

    def test_short_clipped_crossings_at_300_hz(self):
        for lateral in (.29, .31):
            self.crossing(.25, lateral)

    def test_sub_voxel_and_phase_shifted_crossings_at_300_hz(self):
        self.crossing(.50, .79)
        self.crossing(.50, .80, 2/300)

    def test_mirrored_foreground_silhouettes_resume_turn(self):
        for side in (-1, 1):
            world = self.sim.World(wall=(1.60, 1.), post=(.65, side*.72, .40))
            for backend in BACKENDS:
                sensor = DepthGuard(intrinsics=world.intr, use_numpy=backend)
                views = {}
                for start, end in ((55., 54.995), (54.974, 54.971)):
                    guards = self.sim._depth_guards(world, vectorized=backend)
                    for i, angle in enumerate((54., start, end, 56.)):
                        yaw = math.radians(side*angle)
                        if angle not in views:
                            self.assertEqual(world.place(0., yaw=yaw)[0], 0)
                            depth = world.depth()
                            views[angle] = dict(zip(self.sim.DEPTH_ENCODINGS, (
                                self.sim._pause_reading(sensor, depth),
                                self.sim._pause_reading(sensor, self.sim.depth_mm(depth)))))
                        for key, guard in guards.items():
                            fmt, synthetic, posed = key
                            pose = Pose2D(0., 0., yaw) if posed else None
                            reading = views[angle][fmt]
                            d = guard._update(i/30, i/30, 0., None, False, pose,
                                              lambda _: (reading, world.intr))
                            with self.subTest(side=side, angle=angle, backend=backend, mode=key):
                                self.assertEqual(d.synthetic, synthetic)
                                self.assertEqual(d.status, "STOP_OBSTACLE")
                                self.assertFalse(d.latched)
                                if i == 3:
                                    self.assertTrue(guard._tracks.turning)
