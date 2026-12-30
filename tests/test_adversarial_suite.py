"""Numbering follows docs/vision_nav_plan_v2.md §4. No device or service required."""
import http.client
import json
import math
import socket
import tempfile
import threading
import unittest
from concurrent.futures import Future
from dataclasses import FrozenInstanceError, asdict, replace
from pathlib import Path
from unittest.mock import patch

from patrol_vn.console import make_server
from patrol_vn.contracts import (
    CaptureBundle, Intrinsics, MapSnapshot, MissionMode, MotionState, MotionStatus,
    ObservationPose, PatrolEvent, Pose2D, PoseSample, RIVER_STEPS, RecheckRequest,
    RecheckResult,
)
from patrol_vn.depth_guard import DepthGuard, blind_zone_m
from patrol_vn.event_store import EventStore, evaluate_c01, event_to_dict
from patrol_vn.geo import PoseBuffer, chest_d435
from patrol_vn.map_planner import GridMap, MapPlanner, load_map
from patrol_vn.mission_fsm import MissionFSM, RiverFence, load_route
from patrol_vn.vision_pipeline import Detection, ReplayDetector, VisionPipeline, capture

ROOT = Path(__file__).resolve().parents[1]
OBS = ObservationPose("P1", "mall", 0, 0, 0)
CAP = CaptureBundle("before", 1., "mall", "P1", 0, "before.jpg", "before.depth",
                    Pose2D(0, 0, 0), 1, 4, "xml", True, .6,
                    intrinsics=Intrinsics(100, 100, 50, 50, 100, 100))
DEPTH = ((2.,) * 100,) * 100
CABINET = "设施外观异常"
FLOOR = [(3., y, 0.) for y in (-.4, 0., .4)]
FENCE = RiverFence((0., 0.), math.pi/2, 1.)
A = RecheckRequest("a", "M01", "mall", 1, OBS, (2.115, -.017), CABINET, map_epoch=1)
B = replace(A, request_id="b", event_id="M02")


def recheck_image(req=A):
    return replace(CAP, mission_mode=MissionMode.RECHECK, parent_event_id=req.event_id,
                   recheck_request_id=req.request_id, capture_id="after", image_ref="after.jpg",
                   timestamp_s=7.)


def observation(key="M02", scene="mall"):
    cap = replace(CAP, scene=scene, capture_id=scene + key, image_ref=scene + key + ".jpg")
    return PatrolEvent(key, cap, "通道占用" if scene == "mall" else "包裹占道",
                       target_xy_m=(2., 0.), loc_status="verified", loc_method="foreground_iqr",
                       uncertainty_m=.1, recheck_pose=replace(OBS, scene=scene))


def request_for(event, n=1):
    return RecheckRequest(f"{event.scene}-{event.event_id}-{n}", event.event_id, event.scene,
                          n, event.recheck_pose, event.target_xy_m, event.category,
                          synthetic=event.synthetic, map_epoch=event.map_epoch)


def result_for(req, outcome="cleared"):
    return RecheckResult(req.request_id, req.event_id, req.attempt_no, req.request_id + "-cap",
                         req.request_id + ".jpg", outcome, "visible", 20 + req.attempt_no,
                         synthetic=req.synthetic)


def stopped(fsm, t):
    return fsm.on_status(MotionStatus(fsm.cancel_pending_goal_id, "STOPPED", True, t),
                         received_at_s=t)


def arrive(fsm, t):
    p = fsm.target
    fsm.on_status(MotionStatus(fsm.active_goal_id, "SUCCEEDED", True, t), received_at_s=t)
    for offset in (0, .25, .5):
        settled = fsm.observe_pose(PoseSample(t + offset, p.x_m, p.y_m, p.yaw_rad, 1),
                                    received_at_s=t + offset)
    return settled


class AdversarialSuite(unittest.TestCase):
    def ledger(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        return EventStore(Path(tmp.name) / "ledger.json")

    def test_01_interrupt_fifo_preserves_cursor(self):
        fsm = MissionFSM([OBS, replace(OBS, waypoint_id="P2")])
        fsm.start()
        self.assertTrue(arrive(fsm, 1))
        fsm.complete_observation()
        pending = fsm.pending
        self.assertEqual(fsm.request_recheck(A), "active")
        self.assertTrue(stopped(fsm, 1.6))
        goal = fsm.active_goal_id
        self.assertEqual(fsm.request_recheck(B), "queued")
        self.assertEqual(fsm.active_goal_id, goal)
        self.assertEqual(fsm.feedback().queued_recheck_ids, ("b",))
        for req, t, in_transit in ((A, 3, [2]), (B, 22, range(5, 22))):
            for tick in in_transit:
                status = MotionStatus(fsm.active_goal_id, "MOVING", False, tick)
                self.assertTrue(fsm.on_status(status, received_at_s=tick))
            self.assertEqual(fsm.active_recheck, req)
            self.assertTrue(arrive(fsm, t))
            self.assertTrue(fsm.finish_recheck(replace(result_for(req), time_s=t+1), now_s=t+1))
            self.assertEqual(fsm.pending, pending)
        self.assertEqual(fsm.mode, MissionMode.PATROL)
        self.assertEqual(fsm.target.waypoint_id, "P2")

    def test_02_lost_request_ack(self):
        fsm = MissionFSM([OBS])
        fsm.request_recheck(A)
        fsm.drain_commands()
        self.assertEqual(fsm.request_recheck(A), "active")
        self.assertEqual(fsm.drain_commands(), ())
        self.assertFalse(fsm.recheck_queue)
        self.assertTrue(arrive(fsm, 1))
        # The controller keeps confirming standstill while the recheck runs.
        for t in range(2, 21):
            heartbeat = MotionStatus(fsm.active_goal_id, "STOPPED", True, t)
            self.assertTrue(fsm.on_status(heartbeat, received_at_s=t))
        self.assertTrue(fsm.finish_recheck(result_for(A), now_s=21))
        self.assertEqual(fsm.request_recheck(A), "completed")
        self.assertEqual(fsm.get_recheck_result(A.request_id), result_for(A))
        self.assertEqual(fsm.mode, MissionMode.PATROL)

    def test_03_obstacle_during_recheck(self):
        fsm = MissionFSM([OBS])
        fsm.request_recheck(A)
        old = fsm.active_goal_id
        fsm.inhibit("pedestrian")
        self.assertEqual(fsm.state, MotionState.CANCEL_PENDING)
        self.assertIsNone(fsm.active_goal_id)
        self.assertTrue(fsm.feedback().safety_latched)
        self.assertTrue(stopped(fsm, .1))
        fsm.clear_inhibit("EXTERNAL")
        fsm.resume()
        self.assertEqual((fsm.mode, fsm.state), (MissionMode.RECHECK, MotionState.MOVING))
        self.assertGreater(fsm.active_goal_id, old)
        self.assertEqual(fsm.active_recheck, A)

    def test_04_unmapped_overhang_bounded_replanning(self):
        fsm = MissionFSM([OBS], max_replan_retries=2)
        fsm.start()
        guard = DepthGuard()
        for i in range(2):
            hit = guard.process_points(FLOOR + [(.57, 0, 1.4)], timestamp_s=i/10, now_s=i/10)
            self.assertTrue(hit.stop)
            fsm.inhibit(hit.status, i/10)
            self.assertTrue(stopped(fsm, i/10 + .01))
            fsm.replan(((1., 0.), (0., 0.)), mapped=False)
            fsm.clear_inhibit("EXTERNAL")
            fsm.resume()
        self.assertEqual(fsm.state, MotionState.BLOCKED_HOLD)
        self.assertEqual(fsm.blockage_reason, "unmapped_3d_obstacle")
        self.assertIsNone(fsm.active_goal_id)

    def test_05_physical_map_shift_and_epoch_reset(self):
        meta = MapSnapshot(10, 0., .2, 10, 10, (-1., -2., 0.), scene="mall")
        planner = MapPlanner(GridMap(meta, {(1, 3)}), radius_m=.1)
        shifted = replace(meta, timestamp_s=1., revision=1, width=12, origin=(-1.4, -2., 0.))
        self.assertTrue(planner.update_snapshot(GridMap(shifted, {(3, 3), (7, 5)})).ok)
        self.assertEqual(planner.dynamic_cells, {(5, 5)})
        newer = replace(shifted, timestamp_s=2., revision=2, map_epoch=11)
        self.assertEqual(planner.update_snapshot(GridMap(newer, {(7, 5)})).code, "MAP_INCOMPATIBLE")
        self.assertEqual(planner.dynamic_cells, {(5, 5)})
        self.assertEqual(planner.plan((0, -1), (.5, -.5)).code, "MAP_INCOMPATIBLE")

    def test_06_loop_closure_between_capture_and_inference(self):
        history = PoseBuffer()
        history.add(PoseSample(1., 0, 0, 0, 4))
        history.add(PoseSample(1.1, .20, 0, 0, 5))
        self.assertEqual(history.query(1.05).error, "epoch_mismatch")
        output = VisionPipeline().process(CAP, [Detection(CABINET)], depth_m=DEPTH,
                                          current_localization_epoch=5)
        e, = output.events
        self.assertEqual((e.loc_status, e.review_reason), ("pending_review", "epoch_mismatch"))
        self.assertEqual(e.original_capture, CAP)
        self.assertIsNone(e.recheck_pose)
        store = self.ledger()
        store.add(observation())
        store.invalidate_map("mall", 2)
        stale = store.get("mall", "M02")
        self.assertIsNone(stale.target_xy_m)
        self.assertEqual(stale.original_capture.image_ref, "mallM02.jpg")

    def test_07_specular_puddle_and_uncalibrated_guard(self):
        # Keep the reflected patch inside the box. Surround it with dry
        # floor measured at the centres of the native depth pixels.
        cam = chest_d435()
        reflection = []
        for v in range(100):
            dz = cam.rotate((0, (v + .5 - 50)/100, 1))[2]
            row = [-cam.translation[2]/dz if dz < 0 else 0.] * 100
            if 40 <= v < 60:
                row[40:60] = [0., 0., 0., 0., 1.5] * 4
            reflection.append(row)
        pipeline = VisionPipeline()
        def detect(bundle):
            return pipeline.process(bundle, [Detection("地面积水")], depth_m=reflection).events[0]
        e = detect(CAP)
        self.assertEqual((e.category, e.sub_category), ("地面脏污或积水", "地面积水"))
        self.assertEqual((e.loc_status, e.loc_method), ("verified", "ground_plane"))
        x, y, z = chest_d435().translation
        self.assertAlmostEqual(e.target_xy_m[0], x + z/math.tan(math.radians(15)))
        self.assertAlmostEqual(e.target_xy_m[1], y)
        pending = detect(replace(CAP, calibrated=False))
        self.assertEqual((pending.loc_status, pending.review_reason),
                         ("pending_review", "uncalibrated_extrinsics"))

    def test_08_delayed_vlm_uses_captured_context(self):
        class Deferred:
            def submit(self, fn, bundle):
                self.fn = lambda: fn(bundle)
                self.future = Future()
                return self.future

        deferred = Deferred()
        pipeline = VisionPipeline(ReplayDetector({"before": [Detection(CABINET)]}))
        with patch("patrol_vn.vision_pipeline.time.monotonic", return_value=1.) as clock:
            pending = pipeline.submit(deferred, CAP, depth_m=DEPTH)
            current = replace(recheck_image(), waypoint_id="P2", base_pose=Pose2D(2.5, 0, 0))
            clock.return_value += 5.
            deferred.future.set_result(deferred.fn())
            e, = pending.result(current_map_epoch=current.map_epoch).events
        self.assertEqual(e.original_capture, CAP)
        self.assertAlmostEqual(e.target_xy_m[0], chest_d435().apply((0, 0, 2))[0])
        self.assertIsNone(e.original_capture.recheck_request_id)
        with self.assertRaises(FrozenInstanceError):
            e.original_capture.route_index = 2
        with self.assertRaises(ValueError):
            capture(standstill_verified=False)

    def test_09_repeated_p2_never_signs_for_p3(self):
        p2 = ObservationPose("P2", "river", 1, 2, .5, is_obstacle_checkpoint=True)
        fsm = MissionFSM([p2, p2, replace(p2, waypoint_id="P3", is_obstacle_checkpoint=False)],
                         run_id="river-A", river_fence=FENCE, river_approved=True)
        fsm.observe_pose(PoseSample(0, 1, 2, .5, 1))
        fsm.start()
        for t in (1., 2.):
            self.assertTrue(arrive(fsm, t))
            self.assertTrue(fsm.complete_observation())
            self.assertFalse(fsm.complete_observation())
        self.assertEqual(fsm.passed_checkpoints, (("river-A", 0, "P2"), ("river-A", 1, "P2")))
        self.assertEqual(fsm.pending, (("river-A", 2, "P3"),))

    def test_10_occlusion_is_not_clearance(self):
        for visible, outcome in ((False, "unobservable"), (True, "cleared")):
            result = VisionPipeline().process(recheck_image(), [], recheck=A, target_visible=visible)
            self.assertEqual(result.recheck_result.outcome, outcome)
        wrong = replace(recheck_image(), base_pose=Pose2D(0., 0., .8))
        result = VisionPipeline().process(wrong, [], recheck=A, target_visible=True)
        self.assertEqual(result.recheck_result.outcome, "unobservable")

    def test_11_m02_return_then_close_atomic_history(self):
        store = self.ledger()
        store.add(observation())
        e = store.review("mall", "M02", "改判", category="杂物堆放", time_s=3.)
        self.assertEqual(e.review.original_category, "通道占用")
        self.assertEqual(e.work_order.assigned_to, "清运组")
        for n, outcome in enumerate(("still_abnormal", "cleared"), 1):
            req = request_for(e, n)
            self.assertEqual(store.request_recheck(req), "active")
            store = EventStore(store.path)
            e = store.finish_recheck(result_for(req, outcome), now_s=20+n)
            self.assertEqual(e.work_order.status, "退回整改" if n == 1 else "销项")
        e = EventStore(store.path).get("mall", "M02")
        self.assertEqual(e.original_capture, observation().original_capture)
        self.assertEqual([a.image_ref for a in e.work_order.attempts],
                         ["mall-M02-1.jpg", "mall-M02-2.jpg"])
        self.assertEqual(store.stats(synthetic=True), dict(synthetic=True, orders_created=1,
                         orders_closed=1, orders_rectified=1, returned_checks=1,
                         unobservable_checks=0, closure_rate=1.0))

    def test_12_stream_loss_watchdogs(self):
        for source in ("camera", "localization", "network"):
            fsm = MissionFSM([OBS])
            fsm.start()
            stamps = dict(camera_s=2., localization_s=2., network_s=2.)
            stamps[source + "_s"] = 0.
            self.assertFalse(fsm.watchdog(2., **stamps))
            self.assertEqual((fsm.state, fsm.blockage_reason), (MotionState.FAULT, "stale_" + source))
            self.assertIsNone(fsm.active_goal_id)
        history = PoseBuffer()
        history.add(PoseSample(1., 0., 0., 0., 1))
        self.assertEqual(history.query(1.3).error, "stale")
        guard = DepthGuard()
        self.assertEqual(guard.process(DEPTH, timestamp_s=0., now_s=1.).status, "FAULT_STALE_DEPTH")

    def test_13_vanishing_ten_cm_obstacle_latches(self):
        guard = DepthGuard()
        self.assertAlmostEqual(guard.x_blind_m, 1.256, delta=.002)
        visible_limit = blind_zone_m(height_m=.10)
        self.assertTrue(1.0 < visible_limit < 1.2)
        cam = chest_d435().inverse()
        for i, x in enumerate((1.4, 1.3, 1.2, 1.1, 1., 1., 1., 1.)):
            _, y, z = cam.apply((x, -.017, .10))
            visible = y/z < math.tan(math.radians(29))
            self.assertEqual(visible, x > visible_limit)
            hits = [(x, -.017, .10)] if visible else []
            hit = guard.process_points(FLOOR + hits, timestamp_s=i/30, now_s=i/30, speed_mps=.5)
            expected = {0: "CLEAR", 1: "STOP_BLIND_APPROACH"}.get(i, "STOP_BLIND_LATCHED")
            self.assertEqual(hit.status, expected)
        self.assertTrue(guard.process_points(FLOOR, timestamp_s=.3, now_s=.3).stop)
        guard.reset("reverse_verified")
        self.assertFalse(guard.process_points(FLOOR, timestamp_s=.4, now_s=.4).stop)

    def test_14_new_hazard_while_rechecking_cabinet(self):
        output = VisionPipeline().process(recheck_image(), [Detection(CABINET),
            Detection("通道占用", (.65, .3, .95, .7))], depth_m=DEPTH, recheck=A, target_visible=True)
        self.assertEqual(output.recheck_result.outcome, "still_abnormal")
        self.assertEqual(output.recheck_result.event_id, "M01")
        new, = output.events
        self.assertEqual(new.category, "通道占用")
        self.assertNotEqual(new.event_id, "M01")

    def test_15_full_mall_route_through_diagonal_gap(self):
        root = ROOT / "examples" / "mall"
        planner = MapPlanner(load_map(root / "map.pgm"))
        self.assertEqual((planner.radius_m, planner.step_m), (.56, .025))
        stops = json.loads((root / "waypoints.json").read_text())["waypoints"]
        points = [(p["x"], p["y"]) for p in stops]
        self.assertEqual(len(points), 6)
        for i, (start, goal) in enumerate(zip(points, points[1:])):
            leg = planner.plan(start, goal)
            self.assertTrue(leg.ok, (i, leg.code, leg.reason))
            self.assertEqual((leg.path_xy[0], leg.path_xy[-1]), (start, goal))
            self.assertTrue(planner.swept_clear(leg.path_xy))
            if i == 3:
                self.assertLess(min(math.dist(p, (11.9, 5.1)) for p in leg.path_xy), .025)

    def test_16_stale_completion_and_scene_isolation(self):
        fsm = MissionFSM([OBS])
        goal = fsm.start()
        fsm.inhibit("stop")
        self.assertTrue(stopped(fsm, .1))
        fsm.clear_inhibit("EXTERNAL")
        fsm.resume()
        self.assertFalse(fsm.on_status(MotionStatus(goal.goal_id, "SUCCEEDED", True, 1.), received_at_s=1.))
        self.assertEqual(fsm.state, MotionState.MOVING)
        store = self.ledger()
        for scene in ("mall", "river"):
            store.add(observation("P1", scene))
        store.review("mall", "P1", "误报")
        self.assertIsNone(store.get("river", "P1").review)
        self.assertEqual(EventStore(store.path).get("mall", "P1").review.decision, "误报")


class ConsoleTests(unittest.TestCase):
    def setUp(self):
        # Dispatch at t=20, then receive observations at t=21 and t=22.
        clock = patch("patrol_vn.console.monotonic", return_value=20.)
        self.clock = clock.start()
        self.addCleanup(clock.stop)
        logs = patch("patrol_vn.console.ConsoleHandler.log_request")
        logs.start()
        self.addCleanup(logs.stop)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.store = EventStore(self.root / "events.json")
        # Restricted CI may disallow TCP listeners. In that case run the same
        # HTTP client, server request processing and handler over a socketpair.
        self.local_pair = False
        try:
            self.server = make_server(self.store, port=0, image_root=self.root)
        except PermissionError:
            self.local_pair = True
            self.server = make_server(self.store, port=0, image_root=self.root, bind_and_activate=False)
        self.addCleanup(self.server.server_close)
        if self.local_pair:
            return
        thread = threading.Thread(target=self.server.serve_forever, args=(.02,), daemon=True)
        thread.start()
        self.addCleanup(thread.join, 1.)
        self.addCleanup(self.server.shutdown)

    def api(self, path, data=None, expected=200):
        conn = http.client.HTTPConnection(*self.server.server_address, timeout=3)
        try:
            if self.local_pair:
                conn.sock, peer = socket.socketpair()
                conn.sock.settimeout(3)
                self.server.process_request(peer, ("127.0.0.1", 0))
            if data is None:
                conn.request("GET", path)
            else:
                conn.request("POST", path, json.dumps(data).encode(), {"Content-Type": "application/json"})
            response = conn.getresponse()
            raw = response.read()
            self.assertEqual(response.status, expected, raw[:250])
            return json.loads(raw) if response.getheader("Content-Type").startswith("application/json") else raw
        finally:
            conn.close()

    def test_api_dispatch_review_history_and_idempotence(self):
        self.assertIn("发起指定复巡", self.api("/").decode())
        for key in ("M02", "M01"):
            raw = event_to_dict(observation(key))
            first = self.api("/api/events", raw)
            self.assertEqual(self.api("/api/events", raw), first)
        self.assertEqual(self.api("/api/events/mall/M02/review", dict(decision="改判",
                         category="杂物堆放", time_s=2.))["review"]["original_category"], "通道占用")
        self.api("/api/events/mall/M01/review", dict(decision="确认", time_s=2.))
        a, b = [request_for(self.store.get("mall", key)) for key in ("M02", "M01")]
        for req, status in ((a, "active"), (b, "queued"), (a, "active")):
            self.assertEqual(self.api("/api/rechecks", asdict(req))["status"], status)
        state = self.api("/api/mission/status")
        self.assertEqual(state["active_recheck_id"], a.request_id)
        self.assertEqual(state["queued_recheck_ids"], [b.request_id])
        def finish(req, outcome="cleared", expected=200):
            return self.api("/api/rechecks/" + req.request_id + "/result",
                            asdict(replace(result_for(req, outcome), time_s=20.001 + req.attempt_no)), expected)
        self.clock.return_value = 21.
        finish(b, expected=409)
        returned = finish(a, "still_abnormal")
        self.assertEqual(finish(a, "still_abnormal"), returned)
        self.assertEqual(self.api("/api/rechecks", asdict(a))["result"]["outcome"], "still_abnormal")
        self.assertEqual(self.api("/api/mission/status")["active_recheck_id"], b.request_id)
        finish(b)
        second = request_for(self.store.get("mall", "M02"), 2)
        self.api("/api/rechecks", asdict(second))
        self.clock.return_value = 22.
        closed = finish(second)
        self.assertEqual(closed["work_order"]["status"], "销项")
        self.assertEqual(len(closed["work_order"]["attempts"]), 2)
        self.assertEqual(self.api("/api/events/mall/M02"), closed)
        self.assertEqual(self.api("/api/mission/status")["mission_mode"], "PATROL")
        stats = self.api("/api/events")["stats"]
        self.assertEqual(stats["synthetic"]["orders_closed"], 2)
        self.assertIsNone(stats["real"]["closure_rate"])

    def test_api_unknown_result_and_persistence_recovery(self):
        self.api("/api/rechecks/unknown/result", asdict(result_for(replace(A, request_id="unknown"))), 404)
        self.api("/api/rechecks/unknown/result", {}, 404)
        with patch.object(self.store, "_save", side_effect=OSError("disk full")):
            self.api("/api/events", event_to_dict(observation()), 500)
            self.api("/api/system/recover-persistence", {}, 500)
        self.assertIn("PERSISTENCE_FAULT", self.api("/api/mission/status")["active_inhibits"])
        self.assertTrue(self.api("/api/system/recover-persistence", {})["recovered"])
        self.assertFalse(self.api("/api/mission/status")["safety_latched"])
        event = self.api("/api/events", event_to_dict(observation()))
        self.assertEqual(event["id"], "M02")
        self.api("/api/events/mall/M02/review", {"decision": "确认"})
        req = request_for(self.store.get("mall", "M02"))
        self.api("/api/rechecks", asdict(req))
        path = "/api/rechecks/" + req.request_id + "/result"
        self.api(path, {}, 400)
        self.api(path, asdict(replace(result_for(req), time_s=1e6)), 409)
        self.clock.return_value = 21.
        self.assertEqual(self.api(path, asdict(result_for(req)))["work_order"]["status"], "销项")

    def test_api_r01_ordered_steps_and_designated_recheck(self):
        row = event_to_dict(observation("R01", "river"))
        event = self.api("/api/events", row)
        self.assertEqual(event["steps"][0]["action"], "发现")
        self.api("/api/events/river/R01/review", {"decision": "确认"})
        req = request_for(self.store.get("river", "R01"))
        self.api("/api/rechecks", asdict(req), 409)
        path = "/api/events/river/R01/steps"
        self.api(path, {"action": "处置", "time_s": 3}, 409)
        for t, step in enumerate(RIVER_STEPS[1:], 2):
            event = self.api(path, {"action": step, "time_s": t})
        self.assertEqual([s["action"] for s in event["steps"]], list(RIVER_STEPS))
        self.api("/api/rechecks", asdict(req))
        self.clock.return_value = 21.
        result = self.api("/api/rechecks/" + req.request_id + "/result", asdict(result_for(req)))
        self.assertEqual(result["work_order"]["attempts"][0]["event_id"], "R01")
        self.assertEqual(result["image"], row["image"])

    def test_api_real_binary_evidence_and_conflicting_payloads(self):
        row = event_to_dict(observation("M04"))
        row["synthetic"] = row["original_capture"]["synthetic"] = row["recheck_pose"]["synthetic"] = False
        payload = b"\xff\xd8\xff\xe0\x00\x00\xff\xd9"
        (self.root / row["image"]).write_bytes(payload)
        self.api("/api/events", row)
        self.assertEqual(self.api("/api/evidence?ref=" + row["image"]), payload)
        self.api("/api/evidence?ref=../events.json", expected=404)
        self.api("/api/events", dict(row, synthetic=True), 400)
        self.api("/api/events/mall/M04/review", {"decision": "确认", "synthetic": True}, 409)
        self.api("/api/events/mall/M04/review", {"decision": "误报", "synthetic": False})
        self.assertIsNone(self.api("/api/events/mall/M04")["work_order"])
        self.api("/api/events/river/M04", expected=404)
        self.api("/api/events", {}, 400)


class C01Tests(unittest.TestCase):
    def test_metrics_coverage_errors_and_strict_source_isolation(self):
        base = dict(synthetic=True, scene="mall", category=CABINET, surface_xyz_map_m=[1., 2., .8])
        gt = [dict(base, capture_id=key) for key in ("1", "2", "3")]
        gt.append(dict(base, capture_id="1", synthetic=False))
        predictions = [dict(synthetic=True, scene="mall", capture_id=key, category=CABINET,
                            target_xy_m=(1.3, 2.4), loc_status="pending_review" if key == "2" else "verified")
                       for key in ("1", "2", "4")]
        report = evaluate_c01(gt, predictions)
        sim = report["synthetic"]
        c = sim["per_class"][CABINET]
        self.assertEqual((c["precision"], c["recall"], c["localization_coverage"]), (2/3, 2/3, 1/3))
        self.assertAlmostEqual(c["rmse_m"], .5)
        self.assertEqual(sim["false_positives"][0]["capture_id"], "4")
        self.assertEqual(sim["false_negatives"][0]["capture_id"], "3")
        self.assertEqual(report["real"]["per_class"][CABINET]["fn"], 1)
        with self.assertRaises(ValueError):
            evaluate_c01(gt, [dict(predictions[0], synthetic="true")])


class RiverRouteTests(unittest.TestCase):
    def test_four_waypoints_and_both_obstacle_exits(self):
        root = ROOT / "examples" / "river"
        with self.assertRaisesRegex(ValueError, "missing observation yaw"):
            load_route(root / "waypoints.json")
        # Samples 356 and 820 of the supplied river traversal clear the two blocks.
        exits = {1: [ObservationPose("exit04", "river", 7.4, 4.5, 0., is_obstacle_checkpoint=True)],
                 3: [ObservationPose("exit05", "river", 13.8, 3.7, 0., is_obstacle_checkpoint=True)]}
        route = load_route(root / "waypoints.json", yaw_by_index={i: i/10 for i in range(6)},
                           checkpoints_after=exits)
        fsm = MissionFSM(route, river_fence=FENCE, river_approved=True)
        fsm.observe_pose(PoseSample(0, route[0].x_m, route[0].y_m, route[0].yaw_rad, 1))
        planner = MapPlanner(load_map(root))
        fsm.start()
        for i, p in enumerate(route):
            if i:
                prev = route[i-1]
                leg = planner.plan((prev.x_m, prev.y_m), (p.x_m, p.y_m))
                self.assertTrue(leg.ok and planner.swept_clear(leg.path_xy))
            self.assertTrue(arrive(fsm, i))
            self.assertTrue(fsm.complete_observation())
        self.assertEqual([key[2] for key in fsm.completed],
                         ["S", "P1", "exit04", "P2", "P3", "exit05", "P4", "F"])
        self.assertEqual(len(fsm.passed_checkpoints), 2)


class IntegrationTests(unittest.TestCase):
    def test_settled_capture_to_work_order_and_back_to_patrol(self):
        fsm = MissionFSM([OBS, replace(OBS, waypoint_id="P2")], map_epoch=1)
        poses = PoseBuffer()
        fsm.start()
        with self.assertRaises(ValueError):
            fsm.capture_context(1., poses)

        def photograph(key, t):
            self.assertTrue(arrive(fsm, t))
            poses.add(PoseSample(t+.5, 0, 0, 0, 1))
            return capture(standstill_verified=True, **fsm.capture_context(t+.501, poses),
                           capture_id=key, image_ref=key+".jpg", depth_ref=key+".depth",
                           elevator_h_m=.6, intrinsics=CAP.intrinsics, calibrated=True,
                           calibration_version="sim")

        pipeline = VisionPipeline(ReplayDetector({"first": [Detection(CABINET)], "second": []}))
        original = photograph("first", 1.)
        self.assertTrue(fsm.complete_observation())
        event, = pipeline.process(original, depth_m=DEPTH).events
        with tempfile.TemporaryDirectory() as tmp:
            store = EventStore(Path(tmp) / "mission.json", mission=fsm)
            store.add(event)
            request = request_for(store.review("mall", event.event_id, "确认", time_s=2.))
            store.request_recheck(request)
            self.assertTrue(stopped(fsm, 2.1))
            second = photograph("second", 3.)
            self.assertEqual(second.parent_event_id, event.event_id)
            output = pipeline.process(second, recheck=request, target_visible=True)
            self.assertFalse(fsm.finish_recheck(replace(output.recheck_result, time_s=3.2)))
            completed = store.finish_recheck(output.recheck_result)
            self.assertEqual(completed.work_order.status, "销项")
            self.assertEqual(fsm.feedback().mission_mode, MissionMode.PATROL)
            self.assertEqual(fsm.target.waypoint_id, "P2")

    def test_simulation_metadata_no_ground_truth_in_inference(self):
        metadata = dict(synthetic=True, scene="mall", waypoint_id="P1", capture_id="sim-1",
                        timestamp_s=0., rgb_path="first.png", depth_path="first.npy",
                        elevator_h_m=.6, camera_name="chest_d435", base_pose=asdict(CAP.base_pose),
                        intrinsics=asdict(CAP.intrinsics), gt_annotations=[{"category": CABINET}])
        context = dict(route_index=0, map_epoch=1, localization_epoch=4, calibration_version="xml")
        bundle = CaptureBundle.from_simulation(metadata, **context)
        self.assertEqual(bundle.intrinsics, CAP.intrinsics)
        self.assertNotIn("gt_annotations", asdict(bundle))
        self.assertFalse(bundle.calibrated)
        with self.assertRaises(ValueError):
            CaptureBundle.from_simulation(dict(metadata, synthetic=False), **context)


if __name__ == "__main__":
    unittest.main()
