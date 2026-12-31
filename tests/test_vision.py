"""Deterministic perception checks, including a simulated VLM wire response."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from patrol_vn.contracts import Intrinsics, Pose2D, RecheckRequest
from patrol_vn.geo import chest_d435
from patrol_vn.vision_pipeline import (
    Detection, OpenAICompatibleVLMDetector, ReplayDetector, VisionPipeline, associated, capture,
)


def frame(t=1, scene="mall", **overrides):
    fields = dict(capture_id=f"c{t}", timestamp_s=t, scene=scene, waypoint_id="P1", route_index=1,
                  image_ref=f"photo-{t}.png", depth_ref=None, base_pose=Pose2D(0, 0, 0),
                  map_epoch=1, localization_epoch=1, calibration_version="v1",
                  calibrated=True, elevator_h_m=.6, intrinsics=Intrinsics(20, 20, 10, 10, 20, 20))
    fields.update(overrides)
    return capture(standstill_verified=True, **fields)


def depth(z):
    return [[z] * 20 for _ in range(20)]


class VisionTests(unittest.TestCase):
    def test_tracking_requires_identity_continuity_appearance_and_position(self):
        pipe = VisionPipeline(loiter_s=2)
        def events(t, track, appearance="coat", x=0):
            det = Detection("滞留人员", track_id=track, appearance_id=appearance)
            return pipe.process(frame(t, "river", base_pose=Pose2D(x, 0, 0)), [det]).events

        self.assertFalse(events(0, None))
        for t in range(1, 5):
            self.assertFalse(events(t, f"passing{t}"))
        self.assertFalse(events(5, "A"))
        self.assertFalse(events(6, "A"))
        self.assertFalse(events(8, "A"))  # Gap exceeds one second.
        self.assertFalse(events(9, "A"))
        self.assertFalse(events(10, "A", "hat"))
        self.assertFalse(events(11, "A", "hat", x=3))
        self.assertFalse(events(12, "A", "hat", x=3))
        self.assertEqual(events(13, "A", "hat", x=3)[0].category, "滞留人员")

    def test_child_requires_multiple_unaccompanied_frames_then_human_review(self):
        pipe = VisionPipeline(child_frames=2)
        child = Detection("走失儿童", track_id="A", unaccompanied=True)
        for t, det in enumerate((child, replace(child, unaccompanied=False), child)):
            self.assertFalse(pipe.process(frame(t, "river"), [det]).events)
        event, = pipe.process(frame(3, "river"), [child]).events
        self.assertEqual(event.review_reason, "suspected_unattended_child")
        self.assertEqual(event.loc_status, "pending_review")

    def test_water_alert_without_depth_precedes_regular_processing(self):
        alerts = []
        pipe = VisionPipeline(on_urgent=alerts.append, river_segments={"P1": "bank-2"})
        pipe.process(frame(1, "river"), [])
        event, = pipe.process(frame(2, "river"), [Detection("落水")], depth_m=object()).events
        self.assertEqual(alerts, [event])
        self.assertTrue(event.urgent)
        self.assertEqual(event.river_segment, "bank-2")
        self.assertEqual(event.evidence_refs, ("photo-1.png", "photo-2.png"))
        self.assertIsNone(event.recheck_pose)
        self.assertIsNone(event.target_xy_m)
        self.assertAlmostEqual(event.bearing_rad, 0)

    def test_parcel_must_intersect_corridor(self):
        parcel = Detection("包裹占道")
        lane = [(2, .1), (3, .1), (3, .5), (2, .5)]
        pipe = VisionPipeline(corridor_polygon=lane)
        event, = pipe.process(frame(1, "river"), [parcel], depth_m=depth(2)).events
        self.assertEqual(event.loc_status, "verified")
        self.assertLess(event.target_xy_m[1], .1)  # Only the parcel edge overlaps.
        self.assertFalse(pipe.process(frame(2, "river"), [parcel], depth_m=depth(1)).events)

    def test_depth_foreground_and_plausibility(self):
        detector = Detection("杂物堆放", (0, 0, 1, 1))
        pipe = VisionPipeline()
        image = depth(3.5)
        image[5][5] = .5  # A flying pixel cannot be the nearest cluster.
        for row in image[6:14]:
            row[6:14] = [2.] * 8
        event, = pipe.process(frame(), [detector], depth_m=image).events
        self.assertEqual(event.review_reason, "foreground_background_ambiguity")
        self.assertIsNone(event.target_xy_m)
        # The same foreground without a competing wall must still localize.
        image = [[0. if z == 3.5 else z for z in row] for row in image]
        event, = pipe.process(frame(), [detector], depth_m=image).events
        self.assertAlmostEqual(event.target_xy_m[0], chest_d435().apply((0, 0, 2))[0])
        for bad in (None, depth(float("nan")), depth(5)):
            event, = pipe.process(frame(), [detector], depth_m=bad).events
            self.assertEqual(event.loc_status, "pending_review")
            self.assertIsNone(event.target_xy_m)

    def test_calibration_and_ground_intersection_guards(self):
        real = frame(synthetic=False)
        det = Detection("地面脏污")
        pipe = VisionPipeline()
        event, = pipe.process(real, [det]).events
        self.assertEqual(event.review_reason, "uncalibrated_extrinsics")
        measured = VisionPipeline(calibration=chest_d435().matrix)
        event, = measured.process(real, [det]).events
        self.assertEqual((event.category, event.sub_category), ("地面脏污或积水", "地面脏污"))
        self.assertEqual(event.loc_status, "verified")
        self.assertFalse(event.recheck_pose.synthetic)
        for params in (dict(ground_plane=(1, 1, 1, 0)), dict(max_range_m=2),
                       dict(pitch_error_rad=.04), dict(calibration_version="v2")):
            event, = VisionPipeline(**params).process(frame(), [det]).events
            self.assertIsNone(event.target_xy_m)
            self.assertEqual(event.loc_status, "pending_review")

    def test_uncertainty_association_and_map_source_isolation(self):
        pipe = VisionPipeline()
        det = Detection("通道占用")
        event, = pipe.process(frame(), [det], depth_m=depth(2)).events
        other = replace(event, target_xy_m=(event.target_xy_m[0] + 1.3, -.017))
        self.assertFalse(associated(event, other))
        self.assertTrue(associated(event, replace(other, uncertainty_m=.6)))
        result = pipe.process(frame(2), [det], depth_m=depth(2), existing_events=[event])
        self.assertEqual(result.merged_event_ids, (event.event_id,))
        self.assertFalse(result.events)
        for changed in (frame(3, map_epoch=99), frame(4, synthetic=False)):
            pipe = VisionPipeline(calibration=chest_d435().matrix)
            result = pipe.process(changed, [det], depth_m=depth(2), existing_events=[event])
            self.assertEqual(len(result.events), 1)

    def test_same_category_far_hazard_inside_recheck(self):
        pipe = VisionPipeline()
        det = Detection("设施外观异常")
        original, = pipe.process(frame(), [det], depth_m=depth(2)).events
        req = RecheckRequest("req", original.event_id, "mall", 1, original.recheck_pose,
                             original.target_xy_m, original.category, map_epoch=1)
        shot = frame(2, mission_mode="RECHECK", recheck_request_id="req",
                     parent_event_id=original.event_id)
        def observe(z, request=req):
            return pipe.process(shot, [det], depth_m=depth(z), target_visible=True, recheck=request)

        far = observe(3.5)
        self.assertEqual(len(far.events), 1)
        self.assertEqual(far.recheck_result.outcome, "unobservable")
        self.assertEqual(observe(2).recheck_result.outcome, "still_abnormal")
        self.assertEqual(observe(0).recheck_result.outcome, "unobservable")
        uncertain = pipe.process(shot, [det], depth_m=depth(3.3), recheck=req,
                                 target_visible=True,
                                 existing_events=[replace(original, uncertainty_m=.6)])
        self.assertEqual(uncertain.recheck_result.outcome, "still_abnormal")
        self.assertFalse(uncertain.merged_event_ids)
        invalid = observe(2, replace(req, map_epoch=0))
        self.assertEqual(invalid.recheck_result.outcome, "unobservable")
        self.assertEqual(len(invalid.events), 1)
        with self.assertRaises(ValueError):
            observe(2, replace(req, request_id="other"))

    def test_async_frozen_depth_and_deadline(self):
        detector = ReplayDetector({"c1": [{"category": "通道占用"}]})
        pipe = VisionPipeline(detector)
        image = depth(2)
        with ThreadPoolExecutor(max_workers=1) as executor:
            pending = pipe.submit(executor, frame(), depth_m=image)
            image.clear()
            self.assertEqual(pending.result().events[0].loc_status, "verified")
            with patch("patrol_vn.vision_pipeline.time.monotonic", side_effect=[10, 20, 20]):
                late = pipe.submit(executor, frame(), timeout_s=6.)
                with self.assertRaises(TimeoutError):
                    late.result()
        with self.assertRaises(KeyError):
            pipe.process(frame(2))
        with self.assertRaises(ValueError):
            pipe.process(frame(synthetic=False))
        with self.assertRaises(ValueError):
            capture(standstill_verified=False)

    def test_detector_json_contract_and_image_encoding(self):
        detection = dict(category="设施外观异常", sub_category="配电柜门未闭",
                         bbox_xyxy_norm=[.1, .2, .3, .4], confidence=.95,
                         needs_closeup=False, evidence_text="door")
        def reply():
            msg = json.dumps({"detections": [detection]})
            return io.BytesIO(json.dumps({"choices": [{"message": {"content": msg}}]}).encode())

        detector = OpenAICompatibleVLMDetector("https://example.invalid/v1", "test")
        with tempfile.TemporaryDirectory() as tmp, patch("patrol_vn.vision_pipeline.urlopen") as post:
            path = Path(tmp) / "frame.png"
            path.write_bytes(b"png")
            shot = frame(image_ref=str(path))
            post.return_value = reply()
            self.assertEqual(detector.detect(shot), (Detection(**detection),))
            req, = post.call_args.args
            self.assertEqual(req.full_url, "https://example.invalid/v1/chat/completions")
            content = json.loads(req.data)["messages"][0]["content"]
            self.assertEqual(content[1]["image_url"]["url"], "data:image/png;base64,cG5n")
            detection["bbox_xyxy_norm"] = [0, 0, 1.1, 1]
            post.return_value = reply()
            with self.assertRaises(ValueError):
                detector.detect(shot)
