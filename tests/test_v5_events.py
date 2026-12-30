"""V5 P1-07 and P1-08. Mission acceptance and persistence recovery."""
import tempfile
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

from patrol_vn.contracts import (CaptureBundle, MotionStatus, ObservationPose,
                                 PatrolEvent, Pose2D, PoseSample, RecheckRequest, RecheckResult)
from patrol_vn.event_store import Conflict, EventStore
from patrol_vn.mission_fsm import MissionFSM


STOP = ObservationPose("P1", "mall", 1., 2., 0., settle_time_s=0.)
RESULT = RecheckResult("rA", "A", 1, "after", "after.jpg", "cleared", "visible", 1.001)


def observation(key):
    cap = CaptureBundle(key, 0., "mall", "P1", 0, key + ".jpg", None,
                        Pose2D(1., 2., 0.), "map-1", 1, "v1", True, .6)
    return PatrolEvent(key, cap, "通道占用", target_xy_m=(2., 2.), offset_xy_m=(1., 0.),
                       loc_status="verified", recheck_pose=STOP)


def enqueue(store, key):
    event = store.add(observation(key))
    store.review("mall", key, "确认")
    store.request_recheck(RecheckRequest("r" + key, key, "mall", 1, STOP, event.target_xy_m,
                                        event.category, map_epoch=event.map_epoch))


class PersistenceTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "ledger.json"

    def inspecting(self):
        mission = MissionFSM([STOP], map_epoch="map-1")
        store = EventStore(self.path, mission=mission)
        enqueue(store, "A")
        goal, = store.drain_commands()
        self.assertTrue(mission.on_status(MotionStatus(goal.goal_id, "SUCCEEDED", True, 1.),
                                          received_at_s=1.))
        self.assertTrue(mission.observe_pose(PoseSample(1., 1., 2., 0., 1)))
        return store

    def test_veto_before_acceptance_never_publishes_or_needs_rollback(self):
        store = self.inspecting()
        before = self.path.read_bytes()
        accept, save = store.mission.finish_recheck, store._save

        def veto(*args, **kwargs):
            store.mission.inhibit("depth lost", source="DEPTH_BLIND")
            return accept(*args, **kwargs)

        def fail_rollback():
            if write.call_count > 1:
                raise OSError("rollback failed")
            save()

        with patch.object(store.mission, "finish_recheck", veto), \
                patch.object(store, "_save", side_effect=fail_rollback) as write:
            with self.assertRaises(Conflict):
                store.finish_recheck(RESULT)
            write.assert_not_called()
        self.assertEqual(self.path.read_bytes(), before)
        self.assertEqual([c.command_type for c in store.drain_commands()], ["CANCEL"])
        for view in (store, EventStore(self.path)):
            self.assertEqual(view.get("mall", "A").work_order.status, "复查中")
            self.assertIsNone(view.recheck("rA")["result"])

    def test_accepted_result_keeps_goto_queued_but_cancel_deliverable_during_sync(self):
        store = self.inspecting()
        entered, release = threading.Event(), threading.Event()
        sync = store._sync_directory

        def stalled_sync():
            entered.set()
            self.assertTrue(release.wait(3.))
            sync()

        with patch.object(store, "_sync_directory", stalled_sync), ThreadPoolExecutor(1) as pool:
            change = pool.submit(store.finish_recheck, RESULT)
            try:
                self.assertTrue(entered.wait(2.))
                self.assertEqual(store.mission.get_recheck_result("rA"), RESULT)
                self.assertFalse(store.drain_commands())
                with store.mission_lock:
                    store.mission.inhibit("depth lost", source="DEPTH_BLIND")
                cancel, = store.drain_commands()
                self.assertEqual((cancel.command_type, cancel.goal_id), ("CANCEL", 2))
                self.assertFalse(change.done())
            finally:
                release.set()
            change.result(timeout=2.)
        self.assertFalse(store.drain_commands())
        self.assertEqual(EventStore(self.path).recheck("rA")["result"], RESULT)

    def test_accepted_evidence_survives_disk_failure_and_failed_recovery(self):
        store = self.inspecting()

        def fail_after_acceptance():
            self.assertEqual(store.mission.get_recheck_result("rA"), RESULT)
            self.assertFalse(store.drain_commands())
            raise OSError("disk full")

        with patch.object(store, "_save", fail_after_acceptance), self.assertRaises(OSError):
            store.finish_recheck(RESULT)
        self.assertIsNone(EventStore(self.path).recheck("rA")["result"])
        self.assertEqual(store.recheck("rA")["result"], RESULT)
        self.assertEqual([c.command_type for c in store.drain_commands()], ["CANCEL"])
        with patch.object(store, "_sync_directory", side_effect=OSError("sync failed")), \
                self.assertRaises(OSError):
            store.clear_persistence_fault()
        self.assertTrue(store._dirty)
        self.assertIn("PERSISTENCE_FAULT", store.feedback().active_inhibits)
        self.assertTrue(store.clear_persistence_fault())
        self.assertFalse(store._dirty)
        self.assertEqual(store.feedback().active_inhibits, ("CANCEL_PENDING",))
        recovered = EventStore(self.path)
        self.assertEqual(recovered.recheck("rA")["result"], RESULT)
        self.assertEqual(recovered.get("mall", "A").work_order.attempts, (RESULT,))

    def test_external_epoch_invalidation_is_durable_before_fault_clearance(self):
        store = EventStore(self.path)
        enqueue(store, "A")
        enqueue(store, "B")
        self.assertEqual(store.feedback().active_recheck_id, "rA")
        self.assertEqual(store.feedback().queued_recheck_ids, ("rB",))

        def assert_invalidated(view):
            self.assertEqual(view._epochs["mall/1"], "map-2")
            self.assertIsNone(view.feedback().active_recheck_id)
            self.assertFalse(view.feedback().queued_recheck_ids)
            for key in ("A", "B"):
                event = view.get("mall", key)
                self.assertEqual(view.recheck("r" + key)["status"], "invalidated")
                self.assertEqual(event.original_capture, observation(key).original_capture)
                self.assertEqual(event.work_order.status, "待复查")
                self.assertIsNone(event.target_xy_m)
                self.assertIsNone(event.offset_xy_m)
                self.assertIsNone(event.recheck_pose)

        with patch.object(store, "_save", side_effect=OSError("disk full")):
            with self.assertRaises(OSError):
                store.invalidate_map("mall", "map-2")
            assert_invalidated(store)
            with self.assertRaises(OSError):
                store.clear_persistence_fault()
        self.assertTrue(store._dirty)
        self.assertIn("PERSISTENCE_FAULT", store.feedback().active_inhibits)
        clear = store.mission.clear_inhibit

        def check_before_clear(source):
            assert_invalidated(EventStore(self.path))
            return clear(source)

        with patch.object(store.mission, "clear_inhibit", check_before_clear):
            self.assertTrue(store.clear_persistence_fault())
        self.assertFalse(store._dirty)
        self.assertFalse(store.feedback().active_inhibits)
        recovered = EventStore(self.path)
        assert_invalidated(recovered)
        self.assertIsNone(recovered.add(observation("late")).target_xy_m)
        with self.assertRaises(Conflict):
            recovered.finish_recheck(RESULT, now_s=1.)
