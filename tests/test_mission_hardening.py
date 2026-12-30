"""Adversarial mission callbacks and ledger failures from safety spec v3 §2."""
import math
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from patrol_vn.contracts import (CaptureBundle, MotionState, MotionStatus, ObservationPose,
                                 PatrolEvent, Pose2D, PoseSample, RecheckRequest, RecheckResult)
from patrol_vn.event_store import EventStore
from patrol_vn.mission_fsm import MissionFSM, RiverFence


STOP = ObservationPose("P1", "mall", 1., 2., 0., settle_time_s=0.)
REQUEST = RecheckRequest("r", "e", "mall", 1, STOP, (2., 2.), "通道占用", map_epoch=1)
FENCE = RiverFence((0., 0.), math.pi / 2, 1.)


def tick(mission, t):
    return mission.watchdog(t, camera_s=t, localization_s=t, network_s=t)


class MissionSafetyTests(unittest.TestCase):
    def test_p0_04_hold_release_does_not_remove_depth_or_estop(self):
        m = MissionFSM([STOP])
        old = m.start()
        m.replan(mapped=True, failure="NO_PATH", now_s=.1)
        m.inhibit("blind zone", .2, source="DEPTH_BLIND")
        m.inhibit("external stop", .2, source="ESTOP_ACTIVE")
        self.assertEqual(m.state, MotionState.BLOCKED_HOLD)
        self.assertTrue(m.on_status(MotionStatus(old.goal_id, "STOPPED", True, .2)))
        self.assertIsNone(m.release_hold(.3))
        self.assertEqual(m.feedback().active_inhibits, ("DEPTH_BLIND", "ESTOP_ACTIVE"))
        self.assertEqual(m.request_recheck(REQUEST), "queued")
        m.replan(mapped=True)
        self.assertIsNone(m.resume())
        self.assertIsNone(m.start())
        self.assertEqual([c.command_type for c in m.drain_commands()], ["CANCEL"])
        self.assertTrue(m.clear_inhibit("ESTOP_ACTIVE"))
        self.assertIsNone(m.resume())
        self.assertTrue(m.clear_inhibit("DEPTH_BLIND"))
        self.assertGreater(m.resume().goal_id, old.goal_id)
        with self.assertRaises(AttributeError):
            m.safety_latched = False

    def test_p0_04_fault_preserves_other_sources_and_records_later_faults(self):
        m = MissionFSM([STOP])
        m.start()
        m.replan(failure="NO_PATH")
        self.assertFalse(m.watchdog(.1))
        m.inhibit("blind", .2, source="DEPTH_BLIND")
        m.release_hold(.2)
        self.assertEqual(m.state, MotionState.FAULT)
        self.assertEqual(set(m.feedback().active_inhibits), {
            "CAMERA_STALE", "LOCALIZATION_STALE", "NETWORK_STALE", "CANCEL_PENDING", "DEPTH_BLIND"})
        self.assertIsNone(m.resume())
        self.assertIsNone(m.active_goal_id)

    def test_p0_05_cancel_only_accepts_matching_fresh_verified_terminal_ack(self):
        for state in ("STOPPED", "ABORTED", "CANCELLED"):
            with self.subTest(state=state):
                m = MissionFSM([STOP])
                old = m.start().goal_id
                m.inhibit("pause", .1)
                m.clear_inhibit("EXTERNAL")
                self.assertFalse(m.clear_inhibit("CANCEL_PENDING"))
                ack = MotionStatus(old, state, True, .2)
                for invalid in (replace(ack, state="SUCCEEDED"), replace(ack, standstill_verified=False),
                                replace(ack, goal_id=old+1), replace(ack, synthetic=False),
                                replace(ack, timestamp_s=.09), replace(ack, timestamp_s=1000)):
                    self.assertFalse(m.on_status(invalid, received_at_s=.2))
                    self.assertIsNone(m.resume(.2))
                    self.assertEqual((m.state, m.cancel_pending_goal_id), (MotionState.CANCEL_PENDING, old))
                # The rejected unverified stop above shares this clock tick.
                self.assertFalse(m.on_status(ack, received_at_s=.2))
                self.assertTrue(m.on_status(replace(ack, timestamp_s=.21), received_at_s=.21))
                self.assertIsNone(m.cancel_pending_goal_id)
                self.assertFalse(m.safety_latched)
                self.assertGreater(m.resume(.3).goal_id, old)
                self.assertFalse(m.on_status(replace(ack, state="SUCCEEDED", timestamp_s=.3)))

    def test_p0_05_recheck_handover_disarmed_by_independent_stop(self):
        m = MissionFSM([STOP])
        old = m.start().goal_id
        self.assertEqual(m.request_recheck(REQUEST, .1), "active")
        self.assertIsNone(m.active_goal_id)
        m.inhibit("camera stale", .2, source="CAMERA_STALE")
        self.assertTrue(m.on_status(MotionStatus(old, "STOPPED", True, .2)))
        self.assertEqual([c.command_type for c in m.drain_commands()], ["CANCEL"])
        self.assertIsNone(m.resume())
        m.clear_inhibit("CAMERA_STALE")
        self.assertEqual(m.resume().target_pose, REQUEST.recheck_pose)

    def test_p0_05_cancel_timeout_escalates_even_with_late_standstill(self):
        for watchdog_first in (True, False):
            with self.subTest(watchdog_first=watchdog_first):
                m = MissionFSM([STOP], cancel_timeout_s=.25)
                old = m.start().goal_id
                m.replan(((0., 0.), (1., 2.)), mapped=True, now_s=.1)
                if watchdog_first:
                    self.assertFalse(tick(m, .4))
                    self.assertEqual(m.cancel_pending_goal_id, old)
                self.assertFalse(m.on_status(MotionStatus(old, "STOPPED", True, .4), received_at_s=.4))
                self.assertEqual(m.cancel_pending_goal_id, old)
                self.assertEqual(m.state, MotionState.FAULT)
                self.assertIn("ESTOP_ESCALATION", m.active_inhibits)
                self.assertIsNone(m.resume())
                self.assertEqual([c.command_type for c in m.drain_commands()], ["CANCEL"])

    def test_p0_05_future_ack_cannot_advance_clock_or_suppress_heartbeat_timeout(self):
        m = MissionFSM([STOP], ack_timeout_s=.5, status_timeout_s=.5)
        goal = m.start().goal_id
        self.assertFalse(m.on_status(MotionStatus(goal, "ACK", False, 1e6)))
        self.assertFalse(m.on_status(MotionStatus(goal, "ACK", False, .16), received_at_s=.1))
        self.assertFalse(tick(m, .51))
        self.assertEqual(m.blockage_reason, "ack_timeout")
        m = MissionFSM([STOP], status_timeout_s=.5)
        goal = m.start().goal_id
        self.assertTrue(m.on_status(MotionStatus(goal, "ACK", False, .14), received_at_s=.1))
        self.assertTrue(tick(m, .59))
        m.on_status(MotionStatus(goal, "ACK", False, .14), received_at_s=.6)
        self.assertFalse(tick(m, .61))
        self.assertEqual(m.blockage_reason, "status_timeout")

    def test_p0_09_unknown_stale_or_unsafe_river_endpoint_cannot_dispatch(self):
        target = replace(STOP, scene="river", synthetic=False)
        for start_y, goal_y, now in ((None, 2., 0.), (2., 2., .5), (.1, 2., 0.), (2., .1, 0.)):
            with self.subTest(start_y=start_y, goal_y=goal_y, now=now):
                m = MissionFSM([replace(target, y_m=goal_y)], synthetic=False,
                               river_fence=FENCE, river_approved=True)
                if start_y is not None:
                    m.observe_pose(PoseSample(0., 0., start_y, 0., 1, synthetic=False))
                self.assertIsNone(m.start(now))
                self.assertIsNone(m.release_hold(now))
                self.assertIn("RIVER_GEOFENCE", m.active_inhibits)
                self.assertFalse(m.drain_commands())
        self.assertIsNone(MissionFSM([replace(STOP, scene="river")]).start())

    def test_p0_09_straight_segment_checked_again_for_rechecks(self):
        goal = replace(STOP, scene="river")
        m = MissionFSM([goal], river_fence=FENCE, river_approved=True)
        m.observe_pose(PoseSample(0., 0., 2., 0., 1))
        cmd = m.start()
        self.assertEqual(cmd.path_xy, ((0., 2.), (1., 2.)))
        req = replace(REQUEST, scene="river", expected_category="包裹占道",
                      recheck_pose=replace(goal, y_m=.1))
        m.request_recheck(req, .1)
        self.assertTrue(m.on_status(MotionStatus(cmd.goal_id, "CANCELLED", True, .1)))
        self.assertIn("RIVER_GEOFENCE", m.active_inhibits)
        self.assertEqual([c.command_type for c in m.drain_commands()], ["CANCEL"])


class LedgerSafetyTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.m = MissionFSM([STOP], map_epoch=1)
        self.store = EventStore(Path(tmp.name) / "ledger.json", mission=self.m)
        cap = CaptureBundle("initial", 0., "mall", "P1", 0, "before.jpg", None,
                            Pose2D(1., 2., 0.), 1, 1, "v1", True, .6)
        self.store.add(PatrolEvent("e", cap, "通道占用", target_xy_m=(2., 2.),
                                   loc_status="verified", recheck_pose=STOP))
        self.event = self.store.review("mall", "e", "确认")

    def test_p0_06_disk_full_during_epoch_change_preserves_irreversible_stop(self):
        old = self.m.start().goal_id
        self.m.drain_commands()

        def fail_save():
            self.assertEqual(self.m.state, MotionState.FAULT)
            self.assertIn("MAP_INVALIDATED", self.m.active_inhibits)
            self.assertEqual(self.m.cancel_pending_goal_id, old)
            raise OSError("disk full")

        with patch.object(self.store, "_save", side_effect=fail_save), self.assertRaises(OSError):
            self.store.invalidate_map("mall", 2, now_s=.1)
        self.assertIs(self.store.mission, self.m)
        # The live ledger has revoked the old coordinates even while disk is stale.
        self.assertTrue(self.store._dirty)
        self.assertIsNone(self.store.get("mall", "e").target_xy_m)
        self.assertIsNone(self.store.get("mall", "e").recheck_pose)
        self.assertEqual(EventStore(self.store.path).get("mall", "e"), self.event)
        self.assertEqual(self.m.map_epoch, 2)
        self.assertEqual(set(self.m.active_inhibits),
                         {"MAP_INVALIDATED", "PERSISTENCE_FAULT", "CANCEL_PENDING"})
        self.assertEqual([(c.command_type, c.goal_id) for c in self.m.drain_commands()], [("CANCEL", old)])
        self.assertTrue(self.m.on_status(MotionStatus(old, "STOPPED", True, .1)))
        self.assertIsNone(self.m.resume())
        self.store.invalidate_map("mall", 2)
        self.assertIsNone(self.store.get("mall", "e").target_xy_m)
        self.assertFalse(self.m.drain_commands())

    def test_p0_06_failed_check_commit_cannot_resume_patrol(self):
        self.store.request_recheck(REQUEST)
        goal = self.m.active_goal_id
        self.m.on_status(MotionStatus(goal, "SUCCEEDED", True, 0.))
        self.assertTrue(self.m.observe_pose(PoseSample(0., 1., 2., 0., 1)))
        result = RecheckResult("r", "e", 1, "new", "after.jpg", "cleared", "visible", .1)
        with patch.object(self.store, "_save", side_effect=OSError("disk full")), self.assertRaises(OSError):
            self.store.finish_recheck(result, now_s=.1)
        # Completion is committed before publication. Failed publication
        # inhibits the next patrol goal and retains the accepted evidence.
        self.assertTrue(self.store._dirty)
        self.assertEqual(self.store.recheck("r")["result"], result)
        self.assertEqual(self.m.get_recheck_result("r"), result)
        self.assertIsNone(EventStore(self.store.path).recheck("r")["result"])
        self.assertIn("PERSISTENCE_FAULT", self.m.active_inhibits)
        self.assertEqual([c.command_type for c in self.m.drain_commands()], ["CANCEL"])

    def test_p0_06_directory_flush_error_keeps_renamed_file_and_stops_motion(self):
        old = self.m.start().goal_id
        with patch.object(self.store, "_sync_directory", side_effect=OSError("directory sync")), \
                self.assertRaises(OSError):
            self.store.request_recheck(REQUEST)
        self.assertEqual(self.store.recheck("r"), EventStore(self.store.path).recheck("r"))
        self.assertEqual(self.m.cancel_pending_goal_id, old)
        self.assertIn("PERSISTENCE_FAULT", self.m.active_inhibits)
        self.assertTrue(self.m.on_status(MotionStatus(old, "STOPPED", True, 0.)))
        self.assertEqual([c.command_type for c in self.m.drain_commands()], ["CANCEL"])
