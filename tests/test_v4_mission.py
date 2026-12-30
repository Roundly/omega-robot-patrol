"""Round-2 controller, clock, safety hold and ledger counterexamples."""
import math
import tempfile
import threading
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from patrol_vn.contracts import (CaptureBundle, MotionState, MotionStatus, ObservationPose,
                                 PatrolEvent, Pose2D, PoseSample, RecheckRequest, RecheckResult)
from patrol_vn.event_store import Conflict, EventStore
from patrol_vn.mission_fsm import MissionFSM, RiverFence


STOP = ObservationPose("P1", "mall", 1., 2., 0., settle_time_s=0.)
FENCE = RiverFence((0., 0.), math.pi / 2, 1.)
REQUEST = RecheckRequest("r", "e", "mall", 1, STOP, (2., 2.), "通道占用", map_epoch=1)
RESULT = RecheckResult("r", "e", 1, "new", "after.jpg", "cleared", "visible", 1.001)


class MissionTests(unittest.TestCase):
    def test_cancel_standstill_must_follow_latest_motion_evidence(self):
        for terminal in ("STOPPED", "CANCELLED", "ABORTED"):
            with self.subTest(terminal=terminal):
                mission = MissionFSM([STOP])
                old = mission.start(1.).goal_id
                mission.replan(mapped=True, now_s=1.1)
                moving = MotionStatus(old, "MOVING", False, 1.3)
                self.assertFalse(mission.on_status(moving, received_at_s=1.3))
                # An old retransmission cannot roll the watermark back.
                self.assertFalse(mission.on_status(replace(moving, timestamp_s=1.15)))
                stale = MotionStatus(old, terminal, True, 1.2)
                self.assertFalse(mission.on_status(stale, received_at_s=1.35))
                self.assertEqual(mission.cancel_pending_goal_id, old)
                self.assertEqual([c.command_type for c in mission.drain_commands()], ["CANCEL"])
                self.assertTrue(mission.on_status(replace(stale, timestamp_s=1.4), received_at_s=1.4))
                self.assertEqual([c.goal_id for c in mission.drain_commands()], [old + 1])

    def test_future_pose_cancels_at_trusted_time_and_never_advances_clock(self):
        mission = MissionFSM([STOP])
        goal = mission.start(1.).goal_id
        self.assertTrue(mission.on_status(MotionStatus(goal, "ACK", False, 1.04)))
        self.assertFalse(mission.observe_pose(PoseSample(1.03, 1., 2., 0., 1)))
        self.assertEqual(mission._clock_s, 1.)
        self.assertFalse(mission.observe_pose(PoseSample(1e6, 1., 2., 0., 1)))
        self.assertEqual(mission._clock_s, 1.)
        self.assertEqual(mission.state, MotionState.FAULT)
        cancel, = mission.drain_commands()
        self.assertEqual((cancel.command_type, cancel.issued_at_s), ("CANCEL", 1.))

    def test_overdue_controller_deadline_precedes_callback(self):
        for fault in ("ack_timeout", "status_timeout", "goal_timeout"):
            with self.subTest(fault=fault):
                mission = MissionFSM([STOP], **{fault + "_s": .5})
                goal = mission.start().goal_id
                if fault != "ack_timeout":
                    self.assertTrue(mission.on_status(MotionStatus(goal, "ACK", False, 0.)))
                late = MotionStatus(goal, "ACK" if fault == "ack_timeout" else "MOVING", False, .6)
                self.assertFalse(mission.on_status(late, received_at_s=.6))
                self.assertEqual((mission.state, mission.blockage_reason), (MotionState.FAULT, fault))
                self.assertEqual([c.command_type for c in mission.drain_commands()], ["CANCEL"])

    def test_backlogged_moving_does_not_refresh_live_heartbeat(self):
        mission = MissionFSM([STOP], status_timeout_s=.5)
        goal = mission.start().goal_id
        self.assertTrue(mission.on_status(MotionStatus(goal, "ACK", False, .1), received_at_s=.45))
        self.assertFalse(mission.on_status(MotionStatus(goal, "MOVING", False, .2), received_at_s=.85))
        self.assertEqual(mission.state, MotionState.MOVING)
        self.assertFalse(mission.watchdog(.96, camera_s=.96, localization_s=.96, network_s=.96))
        self.assertEqual(mission.blockage_reason, "status_timeout")

    def test_inspection_does_not_allow_late_motion_to_reset_heartbeat(self):
        mission = MissionFSM([STOP], status_timeout_s=.5)
        goal = mission.start().goal_id
        self.assertTrue(mission.on_status(MotionStatus(goal, "SUCCEEDED", True, 0.)))
        self.assertTrue(mission.observe_pose(PoseSample(0., 1., 2., 0., 1)))
        self.assertFalse(mission.on_status(MotionStatus(goal, "MOVING", False, .6), received_at_s=.6))
        self.assertEqual((mission.state, mission.blockage_reason), (MotionState.FAULT, "status_timeout"))

    def test_delayed_river_safety_evidence_precedes_settlement_filter(self):
        sample = PoseSample(.9, 1., 2., 0., 1)
        # Emulate a bad frame delivered by an adapter bypassing PoseSample validation.
        wrong_frame = SimpleNamespace(**{**asdict(sample), "frame_id": "odom"})
        for unsafe, reason in ((replace(sample, y_m=.1), "river_geofence"),
                               (replace(sample, quality_ok=False), "localization_degraded"),
                               (wrong_frame, "localization_degraded"),
                               (replace(sample, localization_epoch=2), "localization_epoch_changed")):
            with self.subTest(reason=reason):
                mission = MissionFSM([replace(STOP, scene="river")], river_fence=FENCE)
                mission.observe_pose(replace(sample, timestamp_s=.8), received_at_s=.8)
                goal = mission.start(1.)
                self.assertFalse(mission.observe_pose(unsafe, received_at_s=1.1))
                self.assertEqual((mission.state, mission.blockage_reason), (MotionState.FAULT, reason))
                cancel, = mission.drain_commands()
                self.assertEqual((cancel.command_type, cancel.goal_id, cancel.issued_at_s),
                                 ("CANCEL", goal.goal_id, 1.1))

    def test_planner_veto_persists_after_river_hold_release(self):
        mission = MissionFSM([replace(STOP, scene="river")], river_fence=FENCE)
        self.assertIsNone(mission.start())
        self.assertIn("RIVER_GEOFENCE", mission.active_inhibits)
        mission.replan(failure="NO_PATH")
        mission.observe_pose(PoseSample(0., 0., 2., 0., 1))
        self.assertIsNone(mission.release_hold(source="RIVER_GEOFENCE"))
        self.assertEqual(mission.active_inhibits, {"MAP_BLOCKED": "NO_PATH"})
        self.assertFalse(mission.drain_commands())
        self.assertEqual(mission.release_hold().command_type, "GOTO")


class LedgerTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.mission = MissionFSM([STOP], map_epoch=1)
        self.store = EventStore(Path(directory.name) / "ledger.json", mission=self.mission)
        cap = CaptureBundle("initial", 0., "mall", "P1", 0, "before.jpg", None,
                            Pose2D(1., 2., 0.), 1, 1, "v1", True, .6)
        self.store.add(PatrolEvent("e", cap, "通道占用", target_xy_m=(2., 2.),
                                   loc_status="verified", recheck_pose=STOP))

    def inspect(self):
        self.store.review("mall", "e", "确认")
        self.store.request_recheck(REQUEST)
        goal = self.mission.active_goal_id
        self.assertTrue(self.mission.on_status(MotionStatus(goal, "SUCCEEDED", True, 1.),
                                               received_at_s=1.))
        self.assertTrue(self.mission.observe_pose(PoseSample(1., 1., 2., 0., 1)))

    def test_future_result_cannot_close_ledger_or_issue_future_goal(self):
        self.inspect()
        future = replace(RESULT, time_s=1e6)
        before = self.store.path.read_bytes()
        self.assertFalse(self.mission.finish_recheck(future))
        with self.assertRaises(Conflict):
            self.store.finish_recheck(future)
        self.assertEqual(self.store.path.read_bytes(), before)
        self.assertEqual(self.mission._clock_s, 1.)
        self.assertEqual(self.store.recheck("r")["status"], "active")
        self.store.finish_recheck(replace(RESULT, time_s=1.04))
        goto, = self.store.drain_commands()
        self.assertEqual((goto.command_type, goto.issued_at_s), ("GOTO", 1.))

    def test_cancel_delivery_during_300_ms_save(self):
        goal = self.mission.start()
        self.store.drain_commands()
        entered = threading.Event()
        save = self.store._save

        def stalled():
            entered.set()
            time.sleep(.300)
            save()

        with patch.object(self.store, "_save", stalled), ThreadPoolExecutor(1) as executor:
            change = executor.submit(self.store.invalidate_map, "mall", 2, now_s=.1)
            self.assertTrue(entered.wait(2.))
            start = time.perf_counter()
            cancel, = self.store.drain_commands()
            elapsed = time.perf_counter() - start
            self.assertEqual((cancel.command_type, cancel.goal_id), ("CANCEL", goal.goal_id))
            self.assertLess(elapsed, .020)
            self.assertIn("MAP_INVALIDATED", self.store.feedback().active_inhibits)
            self.assertFalse(change.done())
            change.result(timeout=2.)

    def test_map_invalidation_preempts_an_unrelated_save(self):
        self.store.review("mall", "e", "确认")
        goal = self.mission.start()
        self.store.drain_commands()
        entered, resume = threading.Event(), threading.Event()
        save = self.store._save

        def stalled():
            entered.set()
            self.assertTrue(resume.wait(2.))
            save()

        with patch.object(self.store, "_save", stalled), ThreadPoolExecutor(2) as executor:
            request = executor.submit(self.store.request_recheck, REQUEST)
            try:
                self.assertTrue(entered.wait(2.))
                change = executor.submit(self.store.invalidate_map, "mall", 2)
                deadline = time.monotonic() + 1.
                while not self.store.feedback().safety_latched and time.monotonic() < deadline:
                    time.sleep(.001)
                cancel, = self.store.drain_commands()
                self.assertEqual((cancel.command_type, cancel.goal_id), ("CANCEL", goal.goal_id))
                self.assertFalse(request.done())
            finally:
                resume.set()
            with self.assertRaises(Conflict):
                request.result(timeout=2.)
            change.result(timeout=2.)
        self.assertNotIn("PERSISTENCE_FAULT", self.store.feedback().active_inhibits)
        with self.assertRaises(KeyError):
            EventStore(self.store.path).recheck("r")

    def test_stop_after_acceptance_cancels_next_goal_without_erasing_evidence(self):
        self.inspect()
        save = self.store._save

        def interrupted():
            self.assertEqual(self.mission.get_recheck_result("r"), RESULT)
            save()
            with self.store.mission_lock:
                self.mission.inhibit("depth lost", source="DEPTH_BLIND")

        with patch.object(self.store, "_save", interrupted):
            self.store.finish_recheck(RESULT)
        self.assertEqual(self.store.get("mall", "e").work_order.status, "销项")
        self.assertEqual(EventStore(self.store.path).recheck("r")["result"], RESULT)
        self.assertIn("DEPTH_BLIND", self.store.feedback().active_inhibits)
        self.assertEqual([c.command_type for c in self.store.drain_commands()], ["CANCEL"])

    def test_recovery_requires_durable_write_and_preserves_independent_vetoes(self):
        self.mission.start()
        with patch.object(self.store, "_save", side_effect=OSError("disk full")):
            with self.assertRaises(OSError):
                self.store.review("mall", "e", "确认")
            with self.assertRaises(OSError):
                self.store.clear_persistence_fault()
        self.assertIn("PERSISTENCE_FAULT", self.store.feedback().active_inhibits)
        self.mission.inhibit("obstacle", source="DEPTH_BLIND")
        self.assertTrue(self.store.clear_persistence_fault())
        self.assertEqual(set(self.store.feedback().active_inhibits), {"CANCEL_PENDING", "DEPTH_BLIND"})
        self.assertEqual([c.command_type for c in self.store.drain_commands()], ["CANCEL"])
