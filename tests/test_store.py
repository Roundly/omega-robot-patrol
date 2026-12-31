"""Ledger recovery and evidence invariants beyond the happy-path API flows."""
from dataclasses import replace
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from patrol_vn.contracts import (
    CaptureBundle, MotionStatus, ObservationPose, PatrolEvent, Pose2D, RecheckRequest, RecheckResult,
)
from patrol_vn.event_store import Conflict, EventStore, event_from_dict, event_to_dict
from patrol_vn.mission_fsm import MissionFSM


def event(key, synthetic=True):
    cap = CaptureBundle(f"{key}-first", 10., "mall", "P1", 0, f"{key}.jpg", None,
                        Pose2D(1, 2, 0), 1, 1, "v1", True, .6, synthetic=synthetic)
    pose = ObservationPose("P1", "mall", 1, 2, 0, synthetic=synthetic)
    return PatrolEvent(key, cap, "通道占用", target_xy_m=(2., 2.), loc_status="verified",
                       recheck_pose=pose, uncertainty_m=.2, synthetic=synthetic)


def request(e, n=1):
    return RecheckRequest(f"{e.event_id}-{n}", e.event_id, e.scene, n, e.recheck_pose,
                          e.target_xy_m, e.category, synthetic=e.synthetic)


def result(req, outcome="cleared"):
    return RecheckResult(req.request_id, req.event_id, req.attempt_no, req.request_id,
                         f"{req.request_id}.jpg", outcome, "checked", 20 + req.attempt_no,
                         synthetic=req.synthetic)


class StoreTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "ledger.json"
        self.store = EventStore(self.path)

    def accept(self, key, synthetic=True):
        self.store.add(event(key, synthetic))
        return self.store.review("mall", key, "确认", time_s=11.)

    def test_restart_replays_only_unfinished_requests_in_order(self):
        a, b, c = [request(self.accept(k)) for k in "ABC"]
        for req in (a, b, c):
            self.store.request_recheck(req)
        self.store.finish_recheck(result(a), now_s=21.)
        recovered = EventStore(self.path)
        self.assertEqual(recovered.feedback().active_recheck_id, b.request_id)
        self.assertEqual(recovered.feedback().queued_recheck_ids, (c.request_id,))
        self.assertEqual(recovered.request_recheck(a), "completed")
        self.assertEqual(recovered.request_recheck(b), "active")
        self.assertEqual(recovered.request_recheck(c), "queued")
        self.assertEqual(recovered.finish_recheck(result(a), now_s=21.).work_order.attempts, (result(a),))
        with self.assertRaises(Conflict):
            recovered.finish_recheck(result(a, "still_abnormal"))
        with self.assertRaises(Conflict):
            recovered.request_recheck(replace(b, target_xy_m=(99, 99)))
        with self.assertRaises(Conflict):
            recovered.finish_recheck(result(c), now_s=21.)
        recovered.finish_recheck(replace(result(b), time_s=21.001), now_s=21.001)
        self.assertEqual(EventStore(self.path).feedback().active_recheck_id, c.request_id)

    def test_stale_epoch_cancels_queue_preserves_images_and_rejects_late_results(self):
        stale = [request(self.accept(k)) for k in "AB"]
        real = self.accept("C", synthetic=False)
        for req in stale:
            self.store.request_recheck(req)
        self.store.invalidate_map("mall", 2)
        recovered = EventStore(self.path)
        self.assertEqual(recovered.get("mall", "C"), real)
        self.assertIsNone(recovered.feedback().active_recheck_id)
        self.assertFalse(recovered.feedback().queued_recheck_ids)
        for req in stale:
            self.assertEqual(recovered.request_recheck(req), "invalidated")
            e = recovered.get("mall", req.event_id)
            self.assertEqual(e.original_capture, event(req.event_id).original_capture)
            self.assertEqual(e.loc_status, "pending_review")
            self.assertIsNone(e.recheck_pose)
            self.assertIsNone(e.target_xy_m)
            with self.assertRaises(Conflict):
                recovered.finish_recheck(result(req), now_s=21.)
        self.assertIsNone(recovered.add(event("late")).target_xy_m)
        self.assertEqual(recovered.stats(synthetic=False)["orders_created"], 1)

    def test_occlusion_requires_fresh_evidence_for_next_attempt(self):
        e = self.accept("A")
        first, second = request(e), request(e, 2)
        self.store.request_recheck(first)
        pending = self.store.finish_recheck(result(first, "unobservable"), now_s=21.)
        self.assertEqual(pending.work_order.status, "待复查")
        self.assertEqual(self.store.stats(synthetic=True)["orders_closed"], 0)
        self.assertEqual(self.store.stats(synthetic=True)["unobservable_checks"], 1)
        self.store.request_recheck(second)
        for stale in (replace(result(second), image_ref=e.original_capture.image_ref),
                      replace(result(second), capture_id=result(first).capture_id),
                      replace(result(second), time_s=15.)):
            with self.assertRaises(Conflict):
                self.store.finish_recheck(stale, now_s=22.)
        self.store.finish_recheck(result(second), now_s=22.)
        order = EventStore(self.path).get("mall", "A").work_order
        self.assertEqual(order.attempts, (result(first, "unobservable"), result(second)))
        self.assertEqual(order.status, "销项")

    def test_replace_failure_rolls_back_index_and_motion_outbox(self):
        mission = MissionFSM([event("A").recheck_pose])
        mission.start()
        self.store = EventStore(self.path, mission=mission)
        e = self.accept("A")
        before = mission.feedback()
        snapshot = self.path.read_bytes()
        with patch("patrol_vn.event_store.os.replace", side_effect=OSError("disk full")):
            with self.assertRaises(OSError):
                self.store.request_recheck(request(e))
        self.assertEqual(self.path.read_bytes(), snapshot)
        self.assertFalse(list(self.path.parent.glob(".patrol-*")))
        self.assertEqual(self.store.get("mall", "A"), e)
        self.assertIsNone(mission.active_recheck)
        self.assertIsNone(mission.active_goal_id)
        self.assertEqual(mission.cancel_pending_goal_id, before.active_goal_id)
        self.assertEqual(set(mission.feedback().active_inhibits), {"CANCEL_PENDING", "PERSISTENCE_FAULT"})
        command, = mission.drain_commands()
        self.assertEqual(command.goal_id, before.active_goal_id)
        self.assertEqual(command.command_type, "CANCEL")
        self.assertTrue(mission.on_status(MotionStatus(command.goal_id, "STOPPED", True, 0)))
        self.assertTrue(mission.clear_inhibit("PERSISTENCE_FAULT"))
        self.assertEqual(self.store.request_recheck(request(e)), "active")

    def test_idempotency_and_wire_evidence_conflict(self):
        e = event("A")
        self.store.add(e)
        reviewed = self.store.review(e.scene, e.event_id, "误报")
        self.assertEqual(self.store.add(e), reviewed)
        self.assertIsNone(reviewed.work_order)
        self.assertEqual(self.store.stats(synthetic=True)["orders_created"], 0)
        with self.assertRaises(Conflict):
            self.store.review(e.scene, e.event_id, "确认")
        with self.assertRaises(Conflict):
            self.store.add(replace(e, original_capture=replace(e.original_capture, image_ref="new")))
        for changed in (dict(image="new"), dict(synthetic=False), dict(location={"scene": "river"})):
            with self.assertRaises(ValueError):
                event_from_dict({**event_to_dict(e), **changed})

    def test_after_rename_sync_error_retains_committed_index(self):
        e = self.accept("A")
        req = request(e)
        with patch.object(self.store, "_sync_directory", side_effect=OSError("sync failure")):
            with self.assertRaises(OSError):
                self.store.request_recheck(req)
        self.assertEqual(self.store.feedback(), EventStore(self.path).feedback())
        self.assertEqual(self.store.request_recheck(req), "active")
        self.assertFalse(self.store.feedback().queued_recheck_ids)

    def test_unverified_pose_and_ambiguous_wire_key_rejected(self):
        pending = replace(event("A"), loc_status="pending_review")
        with self.assertRaises(ValueError):
            event_from_dict(dict(event_to_dict(pending), event_id="B"))
        self.store.add(pending)
        self.store.review("mall", "A", "确认")
        with self.assertRaises(Conflict):
            self.store.request_recheck(request(pending))
        self.assertIsNone(self.store.feedback().active_recheck_id)
