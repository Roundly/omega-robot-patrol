"""Round-3 cancellation ordering and controller deadline regressions."""
import unittest
from dataclasses import replace

from patrol_vn.contracts import (MotionState, MotionStatus, ObservationPose, PoseSample,
                                 RecheckRequest, RecheckResult)
from patrol_vn.mission_fsm import MissionFSM


STOP = ObservationPose("P1", "mall", 1., 2., 0., settle_time_s=0.)
POSE = PoseSample(0., 1., 2., 0., 1)
REQUEST = RecheckRequest("r", "e", "mall", 1, STOP, (2., 2.), "通道占用", map_epoch=1)
RESULT = RecheckResult("r", "e", 1, "new", "after.jpg", "cleared", "visible", .6)


class CancellationTests(unittest.TestCase):
    def pending(self):
        mission = MissionFSM([STOP])
        goal = mission.start(1.).goal_id
        mission.replan(mapped=True, now_s=1.1)
        self.assertTrue(mission.watchdog(1.31, camera_s=1.31, localization_s=1.31, network_s=1.31))
        return mission, goal

    def test_delayed_motion_blocks_every_older_terminal(self):
        for terminal in ("STOPPED", "CANCELLED", "ABORTED"):
            with self.subTest(terminal=terminal):
                mission, goal = self.pending()
                moving = MotionStatus(goal, "MOVING", False, 1.30)
                self.assertFalse(mission.on_status(moving, received_at_s=1.30))
                stale = MotionStatus(goal, terminal, True, 1.20)
                self.assertFalse(mission.on_status(stale, received_at_s=1.32))
                self.assertEqual(mission.cancel_pending_goal_id, goal)
                self.assertEqual([c.command_type for c in mission.drain_commands()], ["CANCEL"])
                fresh = replace(stale, timestamp_s=1.33)
                self.assertTrue(mission.on_status(fresh, received_at_s=1.33))
                self.assertEqual([c.goal_id for c in mission.drain_commands()], [goal + 1])

    def test_untrusted_motion_does_not_advance_cancel_watermark(self):
        mission, goal = self.pending()
        moving = MotionStatus(goal, "MOVING", False, 1.30)
        for bad, receipt in ((replace(moving, synthetic=False), 1.30),
                             (replace(moving, goal_id=goal + 1), 1.30),
                             (moving, 1.21)):  # future relative to the actual receipt
            self.assertFalse(mission.on_status(bad, received_at_s=receipt))
        self.assertTrue(mission.on_status(MotionStatus(goal, "STOPPED", True, 1.20),
                                          received_at_s=1.32))


class DeadlineTests(unittest.TestCase):
    def test_controller_fault_preserves_simultaneous_safety_vetoes(self):
        for veto in ("MAP_BLOCKED", "LOCALIZATION_STALE"):
            with self.subTest(veto=veto):
                mission = MissionFSM([STOP], ack_timeout_s=.5)
                mission.start()
                if veto == "MAP_BLOCKED":
                    mission.replan(failure="NO_PATH", now_s=.6)
                else:
                    mission.observe_pose(replace(POSE, timestamp_s=.6, quality_ok=False),
                                         received_at_s=.6)
                self.assertEqual(mission.state, MotionState.FAULT)
                self.assertEqual(mission.blockage_reason, "ack_timeout")
                self.assertEqual(set(mission.active_inhibits),
                                 {veto, "CONTROLLER_FAULT", "CANCEL_PENDING"})
                self.assertEqual([c.command_type for c in mission.drain_commands()], ["CANCEL"])

    def test_expired_goal_cannot_be_replaced_or_completed(self):
        for transition in ("replan", "complete_observation", "finish_recheck",
                           "observe_pose", "request_recheck", "_dispatch"):
            for fault in ("ack_timeout", "status_timeout", "goal_timeout"):
                with self.subTest(transition=transition, fault=fault):
                    self.check_deadline(transition, fault)

    def check_deadline(self, transition, fault):
        mission = MissionFSM([STOP, replace(STOP, waypoint_id="P2")], **{fault + "_s": .5})
        if transition == "finish_recheck":
            self.assertEqual(mission.request_recheck(REQUEST), "active")
        else:
            mission.start()
        goal = mission.active_goal_id
        mission.drain_commands()
        if fault != "ack_timeout":
            if transition in ("complete_observation", "finish_recheck", "observe_pose"):
                self.assertTrue(mission.on_status(MotionStatus(goal, "SUCCEEDED", True, 0.)))
                if transition != "observe_pose":
                    self.assertTrue(mission.observe_pose(POSE))
            else:
                self.assertTrue(mission.on_status(MotionStatus(goal, "ACK", False, 0.)))

        if transition == "replan":
            self.assertIsNone(mission.replan(mapped=True, now_s=.6))
        elif transition == "complete_observation":
            self.assertFalse(mission.complete_observation(now_s=.6))
        elif transition == "finish_recheck":
            self.assertFalse(mission.finish_recheck(RESULT, now_s=.6))
            self.assertEqual(mission.active_recheck, REQUEST)
            self.assertIsNone(mission.get_recheck_result(REQUEST.request_id))
        elif transition == "observe_pose":
            self.assertFalse(mission.observe_pose(replace(POSE, timestamp_s=.6), received_at_s=.6))
        elif transition == "request_recheck":
            self.assertEqual(mission.request_recheck(REQUEST, now_s=.6), "queued")
            self.assertIsNone(mission.active_recheck)
        else:
            self.assertIsNone(mission._dispatch(.6))

        self.assertEqual(mission.active_inhibits["CONTROLLER_FAULT"], fault)
        self.assertEqual(mission.state, MotionState.FAULT)
        self.assertFalse(mission.completed)
        self.assertEqual(mission.cancel_pending_goal_id, goal)
        self.assertTrue(mission.on_status(MotionStatus(goal, "STOPPED", True, .61), received_at_s=.61))
        self.assertEqual(mission.state, MotionState.FAULT)
        self.assertIsNone(mission.resume())
        self.assertIsNone(mission.active_goal_id)
        self.assertEqual([(c.command_type, c.goal_id) for c in mission.drain_commands()],
                         [("CANCEL", goal)])
