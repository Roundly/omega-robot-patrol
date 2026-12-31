"""Hardware-free callback sequences for patrol and recheck execution."""
import math
import unittest
from dataclasses import replace

from patrol_vn.contracts import (MotionStatus, ObservationPose, PoseSample,
                                 RecheckRequest, RecheckResult)
from patrol_vn.mission_fsm import MissionFSM, MissionMode, MotionState, RiverFence


STOP = ObservationPose("P1", "mall", 1, 2, math.pi - 0.02)
REQUEST = RecheckRequest("r1", "M01", "mall", 1, STOP, (2, 3), "通道占用", map_epoch=1)
RESULT = RecheckResult("r1", "M01", 1, "c1", "one.jpg", "cleared", "visible", 2)


class MotionTests(unittest.TestCase):
    def test_standstill_xy_wrapped_yaw_and_pose_gap(self):
        fsm = MissionFSM([STOP])
        goal = fsm.start().goal_id
        p = PoseSample(0, 1, 2, -math.pi + 0.02, 1)
        self.assertTrue(fsm.on_status(MotionStatus(goal, "SUCCEEDED", False, 0)))
        self.assertFalse(fsm.observe_pose(p))
        self.assertTrue(fsm.on_status(MotionStatus(goal, "STOPPED", True, 0.25), received_at_s=0.25))
        self.assertFalse(fsm.observe_pose(replace(p, timestamp_s=0.25, yaw_rad=0)))
        self.assertFalse(fsm.observe_pose(replace(p, timestamp_s=0.5, x_m=1.25), received_at_s=0.5))
        self.assertFalse(fsm.observe_pose(replace(p, timestamp_s=0.75), received_at_s=0.75))
        self.assertFalse(fsm.observe_pose(replace(p, timestamp_s=1.25), received_at_s=1.25))
        self.assertFalse(fsm.observe_pose(replace(p, timestamp_s=1.5), received_at_s=1.5))
        self.assertFalse(fsm.complete_observation())
        self.assertTrue(fsm.observe_pose(replace(p, timestamp_s=1.75), received_at_s=1.75))
        self.assertTrue(fsm.complete_observation())
        self.assertFalse(fsm.complete_observation())
        self.assertEqual(fsm.state, MotionState.IDLE)
        self.assertFalse(fsm.pending)

    def test_no_result_before_settling_or_during_inhibit(self):
        fsm = MissionFSM([STOP])
        fsm.start()
        fsm.request_recheck(REQUEST)
        self.assertFalse(fsm.finish_recheck(replace(RESULT, time_s=0.)))
        self.assertTrue(fsm.on_status(MotionStatus(fsm.cancel_pending_goal_id, "STOPPED", True, 0)))
        fsm.on_status(MotionStatus(fsm.active_goal_id, "SUCCEEDED", True, 0))
        for t in (0, 0.25, 0.5):
            fsm.observe_pose(PoseSample(t, 1, 2, math.pi, 1), received_at_s=t)
        self.assertFalse(fsm.complete_observation())
        self.assertEqual(fsm.state, MotionState.INSPECTING)
        fsm.inhibit("obstacle")
        self.assertFalse(fsm.finish_recheck(replace(RESULT, time_s=.5)))
        self.assertEqual(fsm.mode, MissionMode.RECHECK)
        self.assertFalse(fsm.on_status(MotionStatus(fsm.cancel_pending_goal_id, "STOPPED", True, .5)))
        self.assertTrue(fsm.on_status(MotionStatus(fsm.cancel_pending_goal_id, "STOPPED", True, .51),
                                      received_at_s=.51))
        self.assertTrue(fsm.clear_inhibit("EXTERNAL"))
        self.assertEqual(fsm.resume(now_s=3).target_pose, STOP)
        self.assertEqual(fsm.state, MotionState.MOVING)
        fsm.on_status(MotionStatus(fsm.active_goal_id, "SUCCEEDED", True, 3))
        for t in (3, 3.25, 3.5):
            fsm.observe_pose(PoseSample(t, 1, 2, math.pi, 1), received_at_s=t)
        self.assertFalse(fsm.finish_recheck(RESULT))  # evidence predates resumed goal
        self.assertTrue(fsm.finish_recheck(replace(RESULT, time_s=3.501)))
        self.assertEqual(fsm.mode, MissionMode.PATROL)
        gotos = [c for c in fsm.drain_commands() if c.command_type == "GOTO"]
        self.assertEqual([c.goal_id for c in gotos], [fsm.active_goal_id])

    def test_watchdog_heartbeat_and_ack_deadlines(self):
        for status, now, reason in [(None, 1.1, "ack_timeout"),
                                    ("ACK", 2.1, "status_timeout"),
                                    ("MOVING", 0.6, "goal_timeout")]:
            with self.subTest(reason):
                fsm = MissionFSM([STOP], goal_timeout_s=0.5 if status == "MOVING" else 30)
                goal = fsm.start()
                if status:
                    fsm.on_status(MotionStatus(goal.goal_id, status, False, 0))
                fsm.drain_commands()
                self.assertFalse(fsm.watchdog(now, camera_s=now, localization_s=now, network_s=now))
                self.assertEqual(fsm.blockage_reason, reason)
                self.assertIsNone(fsm.resume())
                self.assertEqual([c.command_type for c in fsm.drain_commands()], ["CANCEL"])

    def test_obstacle_hold_cannot_be_bypassed_by_recheck(self):
        fsm = MissionFSM([STOP])
        fsm.start()
        fsm.inhibit("obstacle")
        fsm.replan(mapped=True, failure="NO_PATH")
        self.assertEqual(fsm.request_recheck(REQUEST), "queued")
        self.assertEqual(fsm.feedback().blockage_reason, "NO_PATH")
        self.assertIsNone(fsm.resume())
        self.assertEqual(fsm.state, MotionState.BLOCKED_HOLD)
        self.assertTrue(fsm.on_status(MotionStatus(fsm.cancel_pending_goal_id, "CANCELLED", True, 0)))
        self.assertTrue(fsm.clear_inhibit("EXTERNAL"))
        goal = fsm.release_hold()
        self.assertEqual(goal.target_pose, STOP)
        self.assertEqual(fsm.mode, MissionMode.PATROL)
        other = replace(REQUEST, request_id="r2", event_id="M02")
        self.assertEqual(fsm.request_recheck(other), "queued")
        fsm.on_status(MotionStatus(goal.goal_id, "SUCCEEDED", True, 0))
        for t in (0, 0.25, 0.5):
            fsm.observe_pose(PoseSample(t, 1, 2, math.pi, 1), received_at_s=t)
        self.assertTrue(fsm.complete_observation())
        self.assertEqual(fsm.active_recheck, REQUEST)
        self.assertEqual(fsm.feedback().queued_recheck_ids, ("r2",))

    def test_replaced_map_cancels_every_old_recheck(self):
        fsm = MissionFSM([STOP], map_epoch=1)
        fsm.start()
        other = replace(REQUEST, request_id="r2", event_id="M02")
        fsm.request_recheck(REQUEST)
        fsm.request_recheck(other)
        fsm.invalidate_map(2)
        self.assertEqual(fsm.request_recheck(REQUEST), "invalidated")
        self.assertEqual(fsm.request_recheck(other), "invalidated")
        self.assertFalse(fsm.finish_recheck(replace(RESULT, time_s=0.)))
        self.assertEqual(fsm.feedback().remaining_occurrences, fsm.occurrences)
        with self.assertRaises(ValueError):
            fsm.request_recheck(replace(other, request_id="new"))

    def test_external_dispatch_has_no_motor_commands(self):
        fsm = MissionFSM()
        fsm.inhibit("safety")
        self.assertEqual(fsm.request_recheck(REQUEST), "queued")
        self.assertTrue(fsm.clear_inhibit("EXTERNAL"))
        fsm.resume()
        self.assertEqual(fsm.request_recheck(REQUEST), "active")
        with self.assertRaises(ValueError):
            fsm.request_recheck(replace(REQUEST, event_id="M02"))
        self.assertFalse(fsm.finish_recheck(replace(RESULT, synthetic=False), now_s=2.))
        self.assertTrue(fsm.finish_recheck(RESULT))
        self.assertTrue(fsm.finish_recheck(RESULT))
        self.assertFalse(fsm.finish_recheck(replace(RESULT, image_ref="overwrite.jpg")))
        self.assertEqual(fsm.request_recheck(REQUEST), "completed")
        self.assertEqual(fsm.get_recheck_result("r1"), RESULT)
        self.assertFalse(fsm.drain_commands())

    def test_river_passage_and_geofence(self):
        fence = RiverFence((0, 0), math.pi/2, 1)
        passage = ObservationPose("B1", "river", 1, 2, 0, settle_time_s=0,
                                  is_obstacle_checkpoint=True)
        fsm = MissionFSM([passage, replace(passage, waypoint_id="B2")], river_fence=fence)
        fsm.observe_pose(PoseSample(0, 0, 2, 0, 1))
        fsm.start()
        fsm.on_status(MotionStatus(fsm.active_goal_id, "SUCCEEDED", True, 0))
        self.assertTrue(fsm.observe_pose(PoseSample(0, 1, 2, 0, 1)))
        fsm.complete_observation()
        self.assertEqual(fsm.passed_checkpoints, (("patrol", 0, "B1"),))
        self.assertIsNone(fsm.replan([(1, 2), (2, 0.1), (2, 2)], mapped=True))
        self.assertEqual(fsm.blockage_reason, "river_geofence")
        self.assertEqual(fsm.state, MotionState.BLOCKED_HOLD)
        self.assertEqual(fsm.pending, (("patrol", 1, "B2"),))
        self.assertTrue(fsm.on_status(MotionStatus(fsm.cancel_pending_goal_id, "STOPPED", True, 0)))
        self.assertIsNone(fsm.release_hold())
        fsm.observe_pose(PoseSample(2, 1, 2, 0, 1, quality_ok=False), received_at_s=2.)
        self.assertEqual(fsm.state, MotionState.FAULT)
        self.assertIn("LOCALIZATION_STALE", fsm.active_inhibits)
        self.assertTrue(fsm.feedback().safety_latched)
        self.assertIsNone(fsm.active_goal_id)

    def test_real_river_needs_authorization_and_fence(self):
        point = ObservationPose("P1", "river", 1, 2, 0, synthetic=False)
        with self.assertRaises(ValueError):
            MissionFSM([point], synthetic=False, river_approved=True)
        fence = RiverFence((0, 0), math.pi/2, 1)
        with self.assertRaises(ValueError):
            MissionFSM([point], synthetic=False, river_fence=fence)
        fsm = MissionFSM([point], synthetic=False, river_approved=True, river_fence=fence)
        fsm.observe_pose(PoseSample(0, 0, 2, 0, 1, synthetic=False))
        self.assertFalse(fsm.start().synthetic)
        with self.assertRaises(ValueError):
            fsm.request_recheck(RecheckRequest("fall", "R1", "river", 1, point, None,
                                               "落水", synthetic=False))
