"""Round-13 regressions for depth evidence, callback ordering and recheck provenance."""
from concurrent.futures import ThreadPoolExecutor
from ctypes import c_float
from dataclasses import asdict, replace
import http.client
import importlib.util
from itertools import permutations, product
import json
from pathlib import Path
import socket
import tempfile
from threading import Event
import unittest
from unittest.mock import Mock, patch

from patrol_vn.console import ConsoleHandler, make_server
from patrol_vn.contracts import (CaptureBundle, Intrinsics, MotionState, MotionStatus, ObservationPose,
                                 PatrolEvent, Pose2D, PoseSample, RecheckRequest, RecheckResult)
from patrol_vn.depth_guard import DepthGuard, _Hit, _Measurement, _Tracks, native_intrinsics
from patrol_vn.event_store import Conflict, EventStore
from patrol_vn.geo import chest_d435
from patrol_vn.mission_fsm import MissionFSM, RiverFence


BACKENDS = (False, True) if importlib.util.find_spec("numpy") else (False,)
GROUND = [(2., y, 0.) for y in (-.4, 0., .4)]


class DepthV15Tests(unittest.TestCase):
    def test_clearance_can_confirm_zero_or_subpixel_outward_steps(self):
        # The base moves forward, leaving four clear prior rays around the
        # reprojected bottom return. Apparent |y| alone cannot reach the corridor.
        intr = Intrinsics(650., 12., 512., 8.86215, 1024, 16)
        for backend, side, step, posed in product(BACKENDS, (-1, 1), (0, 1), (False, True)):
            guard = DepthGuard(intrinsics=intr, use_numpy=backend, bottom_edge_rows=2)
            col = int(intr.cx-intr.fx*(side*.645+.017)/.866)
            expected = ("CLEAR", "STOP_OBSTACLE", "STOP_BLIND_APPROACH", "STOP_BLIND_LATCHED")
            for i, status in enumerate(expected):
                t = i/30
                depth = [[2.]*intr.width for _ in range(intr.height)]
                if i < 3:
                    depth[-1][col-side*step*i] = .866
                d = guard.process(depth, timestamp_s=t, now_s=t, speed_mps=.50,
                                  pose=Pose2D(.50*t, 0., 0.) if posed else None)
                self.assertEqual(d.status, status)
                if i in (1, 2):
                    track, = guard._tracks.approaches
                    self.assertEqual(track.inward_steps, i)
                    self.assertTrue(track.free_space and track.guard_loss)
                    self.assertIsNotNone(track.moving_edge)
                    self.assertLessEqual(track.inward_mps, 0.)

    def test_four_clear_rays_are_required_for_zero_step(self):
        intr = Intrinsics(650., 12., 512., 8.86215, 1024, 16)
        guard = DepthGuard(intrinsics=intr, use_numpy=False, bottom_edge_rows=2)
        depth = [[2.]*intr.width for _ in range(intr.height)]
        depth[-1][18] = .866
        frame = guard._scalar_hits(depth, .8, intr)
        edge = frame.lateral[0].edge
        xo, yo, zo = guard._optical.apply((edge.x+.5/30, edge.y, edge.z))
        col = int(intr.cx+intr.fx*xo/zo-.5)
        row = int(intr.cy+intr.fy*yo/zo-.5)
        for dr, dc, obstruction in product((0, 1), (0, 1), (0., zo-.01, zo+.003)):
            guard = DepthGuard(intrinsics=intr, use_numpy=False, bottom_edge_rows=2)
            first = [line[:] for line in depth]
            first[row+dr][col+dc] = obstruction
            # Hold voxel support constant to isolate the raw prior-ray test.
            initial = replace(frame, depth_m=first)
            for i, reading in enumerate((initial, frame)):
                d = guard._update(i/30, i/30, .5, None, False, None, lambda _: (reading, intr))
                self.assertEqual(d.status, "CLEAR")
            track, = guard._tracks.approaches
            self.assertFalse(track.guard_loss)
            self.assertEqual(track.inward_steps, 0)

    def test_flush_face_needs_both_cumulative_and_detached_descent(self):
        intr = native_intrinsics(32, 480)
        guard = DepthGuard(intrinsics=intr, use_numpy=False)
        # Top samples from a 1 mm raster. Frame zero is connected to a
        # panel and so has no independent tracked top.
        for anchor, samples, falls in (
                (.446648, ((476, .751), (477, .750), (479, .747)), True),
                (.449, ((476, .751), (477, .750), (477, .750)), False),
                (.4458, ((476, .751), (477, .750), (479, .747)), False)):
            old = _Hit(.802, 0., anchor, 16.5, 475.5)
            prior = _Tracks(near=[old], faces=frozenset([old]))
            for i, (row, depth) in enumerate(samples, 2):
                data = [[0.]*intr.width for _ in range(intr.height)]
                data[row][16] = depth
                h = _Hit(.802, 0., .444, 16.5, row+.5)
                frame = _Measurement(True, {}, solid=False, depth_m=data)
                tracks = _Tracks(near=[h])
                guard._falling_points(None, intr, frame, tracks, prior)
                if i == 2:
                    detached = tracks.z_top[h]
                self.assertEqual(tracks.z_detach_top[h], detached)
                self.assertEqual(tracks.z_anchor[h], max(anchor, detached))
                self.assertEqual(tracks.z_frames[h], i)
                self.assertEqual(h in tracks.descending, falls and i == 4)
                prior = tracks

    def test_all_silhouette_axes_need_unchanged_flanks(self):
        intr = native_intrinsics(32, 32)
        guard = DepthGuard(use_numpy=False)
        for dr, dc in ((0, 1), (1, 0), (1, -1), (1, 1)):
            old = _Hit(.95, .1, .8, 12.5, 16.5)
            depth = [[2.]*intr.width for _ in range(intr.height)]
            depth[16][12] = depth[16+dr][12+dc] = .87
            tracks = _Tracks(near=[old])
            guard._remember_silhouettes(depth, intr, tracks)
            depth[16][12] = 2.

            def matches():
                return guard._pause_depth_matches(depth, old.u, old.v, .87, intr, old, tracks)

            self.assertTrue(matches())
            tracks.descending.add(old)
            self.assertFalse(matches())
            tracks.descending.clear()
            depth[16-dr][12-dc] = 1.5
            self.assertFalse(matches())
            depth[16-dr][12-dc] = depth[16+dr][12+dc] = 2.
            self.assertFalse(matches())

        bottom = replace(old, v=31.5)
        depth[-1][12] = .87
        depth[-2][11:14] = [.87]*3
        tracks = _Tracks(near=[bottom])
        guard._remember_silhouettes(depth, intr, tracks)
        self.assertNotIn(bottom, tracks.silhouettes)

    def test_horizontal_top_at_grazing_angle_remains_on_its_own_ray(self):
        intr = native_intrinsics(640, 480)
        guard = DepthGuard(use_numpy=False)
        old = _Hit(1.02243, -.08849, .80, 355.5, 245.5)
        data = [[1.349]*640 for _ in range(480)]
        data[245][355], data[246][355] = .872, .865
        prior = _Tracks(near=[old])
        guard._remember_silhouettes(data, intr, prior)
        data[245][355] = 1.350
        self.assertTrue(guard._pause_depth_matches(data, old.u, old.v, .872, intr, old, prior))
        data[246][355] = 1.350
        self.assertFalse(guard._pause_depth_matches(data, old.u, old.v, .872, intr, old, prior))

    def test_overlapping_obstacle_and_clear_in_both_completion_orders(self):
        obstacle = GROUND + [(.8, 0., .45)]
        for backend, synthetic, obstacle_newer, obstacle_first in product(
                BACKENDS, (False, True), (False, True), (False, True)):
            guard = DepthGuard(use_numpy=backend, synthetic=synthetic, require_vectorized=backend,
                               camera=replace(chest_d435(), calibrated=True))
            guard.process_points(GROUND, timestamp_s=1., now_s=1.)
            entered, release = Event(), Event()
            first_s, pending_s = (1.06, 1.03) if obstacle_newer == obstacle_first else (1.03, 1.06)

            def stalled():
                entered.set()
                if not release.wait(3.):
                    raise TimeoutError
                yield from GROUND if obstacle_first else obstacle

            with ThreadPoolExecutor(1) as pool:
                pending = pool.submit(guard.process_points, stalled(), timestamp_s=pending_s, now_s=pending_s)
                try:
                    self.assertTrue(entered.wait(2.))
                    first = guard.process_points(obstacle if obstacle_first else GROUND,
                                                 timestamp_s=first_s, now_s=first_s)
                    self.assertEqual(first.status, "STOP_OBSTACLE" if obstacle_first else "CLEAR")
                finally:
                    release.set()
                second = pending.result(timeout=2.)
            expected = "STOP_OBSTACLE" if obstacle_newer else "STOP_BLIND_LATCHED"
            if obstacle_newer and obstacle_first:
                self.assertEqual(second.status, "FAULT_STALE_DEPTH")
            else:
                self.assertEqual(second.status, expected)
            self.assertEqual(guard._last_s, 1.06)
            self.assertEqual(guard.watchdog(1.07).status, expected)
            d = guard.process_points(GROUND, timestamp_s=1.09, now_s=1.09)
            self.assertEqual(d.status, "STOP_BLIND_LATCHED")

    def test_older_invalid_or_near_read_cannot_lose_evidence(self):
        intr = native_intrinsics(32, 32)
        near = _Hit(1.5, .1, .3, 4., 30.)
        for frame in (_Measurement(False, {}), _Measurement(True, {}, clipped=True),
                      _Measurement(True, {}, approach=True), _Measurement(True, {}, lower_edges=(near,)),
                      _Measurement(True, {(0, 0, 0): near})):
            guard = DepthGuard(use_numpy=False)

            def overlap(required):
                self.assertFalse(guard.process_points(GROUND, timestamp_s=1.06, now_s=1.06).stop)
                return frame, intr

            decision = guard._update(1.03, 1.03, .5, None, False, None, overlap)
            self.assertEqual(decision.status, "STOP_BLIND_LATCHED")
            self.assertEqual(guard.watchdog(1.07), decision)
            self.assertEqual(guard._watermark_s, 1.06)

    def test_older_crossing_detected_only_by_association_still_latches(self):
        intr = Intrinsics(650., 12., 512., 8.86215, 1024, 16)
        guard = DepthGuard(intrinsics=intr, use_numpy=False, bottom_edge_rows=2)
        depth = [[2.]*intr.width for _ in range(intr.height)]
        depth[-1][18] = .866
        frame = guard._scalar_hits(depth, .8, intr)
        self.assertFalse(frame.approach or frame.clipped)
        self.assertFalse(guard.process(depth, timestamp_s=1., now_s=1., speed_mps=.5).stop)

        def overlap(required):
            self.assertFalse(guard.process_points(GROUND, timestamp_s=1.06, now_s=1.06).stop)
            return frame, intr

        d = guard._update(1.03, 1.03, .5, None, False, None, overlap)
        self.assertEqual(d.status, "STOP_BLIND_LATCHED")
        self.assertEqual(guard.watchdog(1.07), d)

    def test_expired_older_read_cannot_overwrite_newer_valid_lease(self):
        guard = DepthGuard(use_numpy=False)
        with patch("patrol_vn.depth_guard.time.monotonic", return_value=1.03) as clock:
            def stalled():
                clock.return_value = 1.06
                guard.process_points(GROUND, timestamp_s=1.06, now_s=1.06)
                clock.return_value = 1.29
                yield from GROUND

            d = guard.process_points(stalled(), timestamp_s=1.03, now_s=1.03)
            self.assertEqual(d.status, "FAULT_STALE_DEPTH")
            self.assertEqual(guard.watchdog(1.29).status, "CLEAR")

    def test_multiple_intervening_publications_decode_once(self):
        guard = DepthGuard(use_numpy=False)
        guard.process_points(GROUND, timestamp_s=1., now_s=1.)
        associate = guard._associate
        snapshots = []

        def race(frame, intr, prior, pose, t, required, speed):
            if t == 1.09:
                snapshots.append(prior.timestamp_s)
                if len(snapshots) < 3:
                    stamp = (1.03, 1.06)[len(snapshots)-1]
                    points = GROUND + ([(1.5, 0., .3)] if stamp == 1.06 else [])
                    guard.process_points(points, timestamp_s=stamp, now_s=stamp)
            return associate(frame, intr, prior, pose, t, required, speed)

        measure = Mock(return_value=(guard._scalar_hits(GROUND, .65), native_intrinsics(640, 480)))
        with patch.object(guard, "_associate", race):
            d = guard._update(1.09, 1.09, 0., None, False, None, measure)
        measure.assert_called_once()
        self.assertEqual(snapshots, [1., 1.03, 1.06])
        self.assertEqual(d.status, "STOP_BLIND_LATCHED")
        self.assertEqual(guard._last_s, 1.09)


class MissionV15Tests(unittest.TestCase):
    target = ObservationPose("P", "mall", 1., 2., 0.)

    def commands(self, mission):
        return [(cmd.command_type, cmd.goal_id, cmd.issued_at_s) for cmd in mission.drain_commands()]

    def test_explicit_receipt_cannot_hide_live_deadlines(self):
        for synthetic, aligned in product((False, True), repeat=2):
            with self.subTest(synthetic=synthetic, aligned=aligned), \
                    patch("time.monotonic", return_value=1000.) as live:
                options = dict(synthetic=synthetic, clock=None if aligned else live)
                pose = replace(self.target, synthetic=synthetic, settle_time_s=0.)
                mission = MissionFSM([pose], **options)
                request = RecheckRequest("r", "M02", "mall", 1, pose, None, "通道占用",
                                         synthetic=synthetic)
                mission.request_recheck(request, now_s=1000.)
                self.assertEqual(self.commands(mission), [("GOTO", 1, 1000.)])
                status = MotionStatus(1, "SUCCEEDED", True, 1000., synthetic=synthetic)
                sample = PoseSample(1000., 1., 2., 0., 1, synthetic=synthetic)
                self.assertTrue(mission.on_status(status, received_at_s=1000.))
                self.assertTrue(mission.observe_pose(sample, received_at_s=1000.))
                live.return_value = 1002.005
                delayed = replace(status, timestamp_s=1001.990)
                self.assertFalse(mission.on_status(delayed, received_at_s=1001.990))
                self.assertEqual(mission.state, MotionState.FAULT)
                self.assertEqual(mission.blockage_reason, "status_timeout")
                self.assertEqual(self.commands(mission), [("CANCEL", 1, 1002.005)])

                live.return_value = 1000.
                mission = MissionFSM([pose], cancel_timeout_s=2., **options)
                mission.start(1000.)
                mission.replan(mapped=True, now_s=1000.)
                live.return_value = 1002.005
                stop = replace(delayed, state="STOPPED")
                self.assertFalse(mission.on_status(stop, received_at_s=1001.990))
                self.assertEqual(mission.state, MotionState.FAULT)
                self.assertEqual(mission.blockage_reason, "cancel_timeout")
                self.assertEqual(self.commands(mission), [("CANCEL", 1, 1000.)])

                live.return_value = 1000.
                mission = MissionFSM([replace(pose, scene="river")], river_approved=True,
                                     river_fence=RiverFence((0., 0.), 0., .5), **options)
                mission.observe_pose(sample, received_at_s=1000.)
                mission.start(1000.)
                mission.replan(mapped=True, now_s=1000.)
                live.return_value = 1000.260
                stop = replace(stop, timestamp_s=1000.245)
                self.assertFalse(mission.on_status(stop, received_at_s=1000.245))
                self.assertEqual(mission.state, MotionState.CANCEL_PENDING)
                self.assertTrue(mission.on_status(replace(stop, timestamp_s=1000.260)))
                self.assertEqual(mission.blockage_reason, "river_geofence")
                self.assertEqual(self.commands(mission), [("CANCEL", 1, 1000.)])

    def test_replay_does_not_align_when_crossing_host_uptime(self):
        for uptime in (.48, .51, .56):
            with self.subTest(uptime=uptime), patch("time.monotonic", return_value=uptime):
                mission = MissionFSM([self.target])
                mission.start()
                mission.on_status(MotionStatus(1, "SUCCEEDED", True, 0.))
                for t in (0., .25, .5):
                    mission.observe_pose(PoseSample(t, 1., 2., 0., 1), received_at_s=t)
                self.assertEqual(mission.state, MotionState.INSPECTING)
                mission.inhibit("obstacle")
                self.assertFalse(mission._monotonic_aligned)
                self.assertEqual(self.commands(mission), [("CANCEL", 1, .5)])
                self.assertTrue(mission.on_status(MotionStatus(1, "STOPPED", True, .51),
                                                  received_at_s=.51))

    def test_json_binary32_stop_uses_earliest_possible_sample_at_all_origins(self):
        timings = ((1.00000008, 1.00000009), (10.0000006, 10.0000008),
                   (100.000005, 100.000006), (1000.000040, 1000.000050))
        for synthetic, (sample, issue) in product((False, True), timings):
            with self.subTest(synthetic=synthetic, sample=sample):
                pose = replace(self.target, synthetic=synthetic)
                mission = MissionFSM([pose], synthetic=synthetic, clock=lambda: sample)
                mission.start()
                stamp = c_float(sample).value
                self.assertGreater(stamp, issue)
                mission.replan(mapped=True, now_s=issue)
                self.assertEqual(self.commands(mission), [("CANCEL", 1, issue)])
                report = MotionStatus(1, "STOPPED", True, stamp, synthetic=synthetic)
                wire = MotionStatus(**json.loads(json.dumps(asdict(report))))
                self.assertFalse(mission.on_status(wire, received_at_s=stamp))
                self.assertEqual(mission.cancel_pending_goal_id, 1)
                self.assertFalse(mission.drain_commands())
                self.assertTrue(mission.on_status(replace(report, timestamp_s=issue),
                                                  received_at_s=stamp))
                self.assertEqual(self.commands(mission), [("GOTO", 2, stamp)])

    def test_zero_and_explicit_float64_ticks_keep_exact_causality(self):
        ticks = [0., 1000.000050]
        if importlib.util.find_spec("numpy"):
            import numpy as np
            ticks.extend((np.float32(0.), np.float64(1.)))
        for tick in ticks:
            with self.subTest(tick=tick, dtype=type(tick)):
                mission = MissionFSM([self.target], clock=lambda: float(tick))
                mission.start()
                mission.replan(mapped=True)
                self.assertTrue(mission.on_status(MotionStatus(1, "STOPPED", True, tick)))
                self.assertEqual(mission.active_goal_id, 2)

    def test_terminal_failure_with_intervening_motion_all_1920_orders(self):
        for synthetic, encode, state, verified in product(
                (False, True), (float, lambda t: c_float(t).value), ("ABORTED", "CANCELLED"), (False, True)):
            target = replace(self.target, synthetic=synthetic)
            receipt = encode(.210)
            samples = (MotionStatus(1, "SUCCEEDED", True, encode(.250), synthetic=synthetic),
                       MotionStatus(1, "MOVING", False, encode(.255), synthetic=synthetic),
                       MotionStatus(1, state, verified, encode(.220), synthetic=synthetic),
                       PoseSample(receipt, 1., 2., 0., 1, synthetic=synthetic),
                       PoseSample(encode(.230), 1., 2., 0., 1, synthetic=synthetic))
            for order in permutations(samples):
                with self.subTest(order=order):
                    mission = MissionFSM([target, replace(target, waypoint_id="Q")],
                                         synthetic=synthetic, clock=lambda: 0.)
                    mission.start(0.)
                    self.assertEqual(self.commands(mission), [("GOTO", 1, 0.)])
                    for sample in order:
                        callback = mission.observe_pose if isinstance(sample, PoseSample) else mission.on_status
                        callback(sample, received_at_s=receipt)
                    mission.on_status(replace(samples[0], timestamp_s=.300), received_at_s=.300)
                    for t in (.300, .500, .700, .820):
                        mission.observe_pose(replace(samples[-1], timestamp_s=t), received_at_s=t)
                    self.assertFalse(mission.complete_observation())
                    self.assertEqual(mission.active_inhibits.get("CONTROLLER_FAULT"), state)
                    self.assertEqual(mission.state, MotionState.BLOCKED_HOLD)
                    self.assertEqual(self.commands(mission), [("CANCEL", 1, receipt)])

    def test_delayed_stop_receipt_can_extend_failure_window(self):
        mission = MissionFSM([self.target], clock=lambda: 0.)
        mission.start()
        mission.on_status(MotionStatus(1, "MOVING", False, .255), received_at_s=.235)
        mission.on_status(MotionStatus(1, "ABORTED", False, .220), received_at_s=.235)
        mission.observe_pose(PoseSample(.210, 1., 2., 0., 1), received_at_s=.235)
        mission.on_status(MotionStatus(1, "SUCCEEDED", True, .250), received_at_s=.235)
        self.assertFalse(mission.safety_latched)
        mission.on_status(MotionStatus(1, "SUCCEEDED", True, .245), received_at_s=.210)
        self.assertEqual(mission.active_inhibits["CONTROLLER_FAULT"], "ABORTED")

    def test_full_dwell_after_motion_in_both_callback_orders(self):
        for synthetic, pose_first in product((False, True), repeat=2):
            with self.subTest(synthetic=synthetic, pose_first=pose_first):
                target = replace(self.target, synthetic=synthetic)
                mission = MissionFSM([target], synthetic=synthetic, clock=lambda: 0.)
                mission.start()
                stopped = MotionStatus(1, "SUCCEEDED", True, .250, synthetic=synthetic)
                self.assertTrue(mission.on_status(stopped, received_at_s=.210))
                pose = PoseSample(.211, 1., 2., 0., 1, synthetic=synthetic)
                moving = MotionStatus(1, "MOVING", False, .245, synthetic=synthetic)
                for sample in ((pose, moving) if pose_first else (moving, pose)):
                    callback = mission.observe_pose if isinstance(sample, PoseSample) else mission.on_status
                    self.assertFalse(callback(sample, received_at_s=.211))
                for t in (.263, .405, .601, .712, .762):
                    self.assertFalse(mission.observe_pose(replace(pose, timestamp_s=t), received_at_s=t))
                    self.assertEqual(mission.state, MotionState.SETTLING)
                self.assertTrue(mission.observe_pose(replace(pose, timestamp_s=.763), received_at_s=.763))

    def test_external_results_require_dispatch_and_activation(self):
        for synthetic in (False, True):
            pose = replace(self.target, synthetic=synthetic)
            mission = MissionFSM(synthetic=synthetic, clock=lambda: 100.)
            request = RecheckRequest("r", "M02", "mall", 1, pose, None, "通道占用", synthetic=synthetic)
            self.assertEqual(mission.request_recheck(request), "active")
            self.assertEqual(mission.request_recheck(replace(request, request_id="q")), "queued")
            result = RecheckResult("r", "M02", 1, "after", "after.jpg", "cleared", "verified", 21.,
                                   synthetic=synthetic)
            self.assertFalse(mission.finish_recheck(result))
            self.assertTrue(mission.finish_recheck(replace(result, time_s=100.001), now_s=120.))
            self.assertFalse(mission.finish_recheck(replace(result, request_id="q", time_s=119.)))
            self.assertTrue(mission.finish_recheck(replace(result, request_id="q", time_s=120.001)))


class StoreV15Tests(unittest.TestCase):
    def observation(self, synthetic, key="M02", image_ref="orig.jpg"):
        pose = ObservationPose("P", "mall", 1., 2., 0., synthetic=synthetic)
        cap = CaptureBundle(key, 1., "mall", "P", 0, image_ref, None,
                            Pose2D(1., 2., 0.), 1, 1, "v1", True, .6, synthetic=synthetic)
        return PatrolEvent(key, cap, "通道占用", target_xy_m=(2., 2.), loc_status="verified",
                           recheck_pose=pose, synthetic=synthetic)

    def request(self, store, synthetic, key="M02", image_ref="orig.jpg"):
        store.add(self.observation(synthetic, key, image_ref))
        event = store.review("mall", key, "确认")
        return RecheckRequest(key + "-1", key, "mall", 1, event.recheck_pose, event.target_xy_m,
                              event.category, synthetic=synthetic, map_epoch=1)

    def result(self, req, stamp, image="after.jpg", outcome="cleared"):
        return RecheckResult(req.request_id, req.event_id, req.attempt_no, req.request_id, image,
                             outcome, "verified", stamp, synthetic=req.synthetic)

    def test_store_clock_at_persistence_failure_and_recovery(self):
        for synthetic, failure in product((False, True), ("save", "sync", "committed")):
            with self.subTest(synthetic=synthetic, failure=failure), tempfile.TemporaryDirectory() as tmp:
                event = self.observation(synthetic)
                live = Mock(return_value=1000.)
                mission = MissionFSM([event.recheck_pose], synthetic=synthetic)
                store = EventStore(Path(tmp) / "ledger.json", mission=mission, clock=live)
                mission.start(1000.)
                store.drain_commands()

                def disk_error():
                    live.return_value = 1000.045
                    raise OSError("disk full")

                operation = "_sync_directory" if failure == "sync" else "_save"
                with patch.object(store, operation, disk_error), self.assertRaises(OSError):
                    if failure == "committed":
                        # A different map leaves the mall goal active until the save fails.
                        store.invalidate_map("river", 2, synthetic=synthetic)
                    else:
                        store.add(event)
                cancel, = store.drain_commands()
                self.assertEqual((cancel.command_type, cancel.goal_id, cancel.issued_at_s),
                                 ("CANCEL", 1, 1000.045))
                stopped = MotionStatus(1, "STOPPED", True, 1000.035, synthetic=synthetic)
                self.assertFalse(mission.on_status(stopped, received_at_s=1000.050))
                self.assertTrue(store.clear_persistence_fault())
                self.assertIsNone(mission.resume(1000.050))
                self.assertFalse(store.drain_commands())
                self.assertTrue(mission.on_status(replace(stopped, timestamp_s=1000.055),
                                                  received_at_s=1000.055))
                mission.resume(1000.060)
                goto, = store.drain_commands()
                self.assertEqual((goto.command_type, goto.goal_id), ("GOTO", 2))

    def test_dispatch_and_queue_activation_survive_reload(self):
        for synthetic in (False, True):
            with self.subTest(synthetic=synthetic), tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "ledger.json"
                store = EventStore(path)
                a = self.request(store, synthetic)
                b = self.request(store, synthetic, "M01")
                # The request crosses the durable-write boundary at 100 s.
                clock = Mock(return_value=99.)
                sync = store._sync_directory

                def delayed_sync():
                    sync()
                    clock.return_value = 100.

                with patch.object(store, "_sync_directory", delayed_sync):
                    self.assertEqual(store.request_recheck(a, clock=clock), "active")
                self.assertEqual(store.request_recheck(b, now_s=101.), "queued")
                restarted = EventStore(path, clock=lambda: 110.)
                for view in (store, restarted):
                    for stamp in (21., 99.99):
                        with self.assertRaises(Conflict):
                            view.finish_recheck(self.result(a, stamp), now_s=110.)
                restarted.finish_recheck(self.result(a, 100.001))
                times = json.loads(path.read_text())["dispatched_s"]
                self.assertEqual(times, {a.request_id: 100., b.request_id: 110.})
                recovered = EventStore(path, clock=lambda: 120.)
                self.assertFalse(recovered.mission.can_finish_recheck(self.result(b, 109.)))
                with self.assertRaises(Conflict):
                    recovered.finish_recheck(self.result(b, 109.))
                recovered.finish_recheck(self.result(b, 110.001))

    def test_interrupted_dispatch_recovers_at_first_trusted_activation(self):
        for clock_on_load in (False, True):
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "ledger.json"
                clock = Mock(return_value=99.)
                store = EventStore(path, clock=clock)
                req = self.request(store, True)
                save = store._save

                def interrupted():
                    if clock() == 100.:
                        raise OSError("activation write failed")
                    save()
                    clock.return_value = 100.

                with patch.object(store, "_save", interrupted), self.assertRaises(OSError):
                    store.request_recheck(req)
                self.assertEqual(store.mission._recheck_since_s[req.request_id], 100.)
                clock.return_value = 110.
                recovered = EventStore(path, clock=clock if clock_on_load else None)
                with self.assertRaises(Conflict):
                    recovered.finish_recheck(self.result(req, 99.99), now_s=110.)
                self.assertEqual(json.loads(path.read_text())["dispatched_s"][req.request_id], 110.)
                recovered.finish_recheck(self.result(req, 110.001), now_s=110.)

    def test_recovery_activates_queued_request_at_live_tick(self):
        for reload in (False, True):
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "ledger.json"
                store = EventStore(path)
                req = self.request(store, True)
                store.mission.inhibit("disk", source="PERSISTENCE_FAULT")
                self.assertEqual(store.request_recheck(req, now_s=100.), "queued")
                if reload:
                    store = EventStore(path, clock=lambda: 110.)
                else:
                    with make_server(store, bind_and_activate=False, clock=lambda: 110.) as server:
                        handler = ConsoleHandler.__new__(ConsoleHandler)
                        handler.server = server
                        handler._post(["api", "system", "recover-persistence"], {})
                with self.assertRaises(Conflict):
                    store.finish_recheck(self.result(req, 105.), now_s=110.)
                store.finish_recheck(self.result(req, 110.001), now_s=110.)

    def post(self, store, path, body, expected):
        with make_server(store, bind_and_activate=False) as server:
            client, peer = socket.socketpair()
            with client, peer, patch.object(ConsoleHandler, "log_request"):
                conn = http.client.HTTPConnection("localhost")
                conn.sock = client
                conn.request("POST", "/api/rechecks" + path, json.dumps(asdict(body)).encode(),
                             {"Content-Type": "application/json"})
                server.finish_request(peer, ("127.0.0.1", 0))
                with conn.getresponse() as response:
                    self.assertEqual(response.status, expected, response.read())

    def test_external_dispatch_clock_and_evidence_aliases(self):
        for synthetic, http_api in product((False, True), repeat=2):
            with self.subTest(synthetic=synthetic, http=http_api), tempfile.TemporaryDirectory() as tmp, \
                    patch("patrol_vn.console.monotonic", return_value=100.):
                store = EventStore(Path(tmp) / "ledger.json")
                first = self.request(store, synthetic)
                second = replace(first, request_id="M02-2", attempt_no=2)

                def dispatch(req):
                    if http_api:
                        self.post(store, "", req, 200)
                    else:
                        store.request_recheck(req, now_s=100.)

                def submit(result, expected):
                    if http_api:
                        self.post(store, "/" + result.request_id + "/result", result, expected)
                    elif expected == 409:
                        with self.assertRaises(Conflict):
                            store.finish_recheck(result, now_s=100.)
                    else:
                        store.finish_recheck(result, now_s=100.)

                dispatch(first)
                submit(self.result(first, 21.), 409)
                submit(self.result(first, 100.001, "./orig.jpg"), 409)
                submit(self.result(first, 100.001, outcome="still_abnormal"), 200)
                dispatch(second)
                for reload in (False, True):
                    if reload:
                        store = EventStore(store.path)
                    for alias in ("./after.jpg", "sub/../after.jpg", ".//after.jpg",
                                  r"dir\..\after.jpg", "./orig.jpg"):
                        submit(self.result(second, 100.002, alias), 409)
                fresh = self.result(second, 100.002, "./fresh.jpg")
                submit(fresh, 200)
                submit(fresh, 200)
                self.assertEqual(store.recheck(second.request_id)["result"], fresh)

    def test_url_path_normalization_preserves_query(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = EventStore(Path(tmp) / "ledger.json")
            req = self.request(store, True, image_ref="https://host/photos/orig.jpg?v=1")
            store.request_recheck(req, now_s=100.)
            alias = "https://host/photos/unused/.././orig.jpg?v=1"
            with self.assertRaises(Conflict):
                store.finish_recheck(self.result(req, 100.001, alias))
            store.finish_recheck(self.result(req, 100.001, alias.replace("v=1", "v=2")))
