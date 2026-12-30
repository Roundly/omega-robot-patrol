"""Round-3 recheck geometry, temporal continuity and emergency wire regressions."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import io
import json
import struct
import unittest
from unittest.mock import patch

try:
    import numpy as np
except ImportError:
    np = None

from patrol_vn.contracts import CaptureBundle, ObservationPose, Pose2D, RecheckRequest
from patrol_vn.depth_guard import native_intrinsics
from patrol_vn.geo import SE2, chest_d435
from patrol_vn.vision_pipeline import (
    Detection, OpenAICompatibleVLMDetector, ReplayDetector, SpatialTracker, VisionPipeline,
)


FRAME = CaptureBundle("c", 0., "mall", "P", 0, "shot.png", None, Pose2D(0, 0, 0),
                      1, 1, "v1", True, .6, intrinsics=native_intrinsics(640, 480))
RIVER = replace(FRAME, scene="river")
OBJECT = Detection("设施外观异常")


class RecheckTests(unittest.TestCase):
    def test_mirrored_one_pixel_boundaries_at_zero_settle_radius(self):
        # Transforming the optical centre to the map and back rounds to
        # opposite sides of zero at these two positions.
        for y, left, right, direction in ((-5, 287, 319, -1), (2, 321, 353, 1)):
            base = SE2(5, y, 0)
            target = base.apply(chest_d435().apply((0., 0., 2.))[:2])
            goal = ObservationPose("P", "mall", 5, y, 0, settle_xy_m=0.)
            request = RecheckRequest("req", "parent", "mall", 1, goal, target, OBJECT.category)
            shot = replace(FRAME, base_pose=base, mission_mode="RECHECK",
                           parent_event_id="parent", recheck_request_id="req")
            for step, expected in ((0, ("unobservable", "target_bearing_occupied")),
                                   (direction, ("cleared", "visible_target_area_clear"))):
                with self.subTest(y=y, shift=step):
                    box = ((left + step) / 640, .4, (right + step) / 640, .6)
                    result = VisionPipeline().process(
                        shot, [replace(OBJECT, bbox_xyxy_norm=box)], recheck=request,
                        target_visible=True, depth_m=[[3.5] * 640] * 480,
                    ).recheck_result
                    self.assertEqual((result.outcome, result.reason), expected)

    def test_float32_passing_confidence_is_exactly_the_configured_floor(self):
        rounded = np.float32(.35) if np is not None else struct.unpack("f", struct.pack("f", .35))[0]
        pipe = VisionPipeline()
        for raw, expected, status in ((rounded, .35, "verified"),
                                      (.35 - 1e-6, .35, "verified"),
                                      (.349998, .349998, "pending_review"),
                                      (.72, .72, "verified")):
            event, = pipe.process(FRAME, [replace(OBJECT, confidence=raw)],
                                   depth_m=[[2.] * 640] * 480).events
            self.assertEqual((event.confidence, event.loc_status), (expected, status))


class TemporalTests(unittest.TestCase):
    def test_anonymous_accompaniment_is_consumed_once_even_if_nms_hides_it(self):
        child = Detection("走失儿童", unaccompanied=True)
        winner = replace(child, track_id="A", bbox_xyxy_norm=(.43, .4, .63, .6), unaccompanied=False)
        accompanied = replace(child, unaccompanied=False, confidence=.1, needs_closeup=True)
        for rows in ([winner, accompanied], [accompanied]):
            tracker = SpatialTracker()
            pipe = VisionPipeline(child_frames=2, spatial_tracker=tracker)
            self.assertFalse(pipe.process(RIVER, [child]).events)
            with patch.object(tracker, "associate", wraps=tracker.associate) as associate:
                self.assertFalse(pipe.process(replace(RIVER, timestamp_s=.2), rows).events)
                associate.assert_called_once()
            self.assertFalse(pipe.process(replace(RIVER, timestamp_s=.4), [child]).events)
            event, = pipe.process(replace(RIVER, timestamp_s=.6), [child]).events
            self.assertEqual(event.review_reason, "suspected_unattended_child")

    def test_failed_anonymous_reset_cannot_hide_emergency_or_reset_trusted_child(self):
        alerts = []
        tracker = SpatialTracker()
        pipe = VisionPipeline(child_frames=2, spatial_tracker=tracker, on_urgent=alerts.append)
        child = Detection("走失儿童", unaccompanied=True)
        trusted = replace(child, track_id="other", bbox_xyxy_norm=(.1, .4, .3, .6))
        self.assertFalse(pipe.process(RIVER, [child, trusted]).events)
        with patch.object(tracker, "associate", side_effect=RuntimeError("tracker offline")):
            rows = [replace(child, unaccompanied=False), Detection("落水")]
            urgent, = pipe.process(replace(RIVER, timestamp_s=.2), rows).events
            self.assertEqual(alerts, [urgent])
            self.assertTrue(urgent.urgent)
        self.assertFalse(pipe.process(replace(RIVER, timestamp_s=.4), [child]).events)
        event, = pipe.process(replace(RIVER, timestamp_s=.5), [trusted]).events
        self.assertEqual(event.review_reason, "suspected_unattended_child")

    def test_nms_suppressed_accompanied_id_resets_before_confidence_and_closeup(self):
        child = Detection("走失儿童", track_id="B", unaccompanied=True)
        # The 0.03 offset gives ~74% IoU between two trusted, accompanied children.
        winner = replace(child, track_id="A", bbox_xyxy_norm=(.43, .4, .63, .6), unaccompanied=False)
        suppressed = replace(child, unaccompanied=False, confidence=.1, needs_closeup=True)
        # A contradictory second box for B can be far enough to escape NMS.
        other_box = replace(child, bbox_xyxy_norm=(.1, .4, .3, .6))
        for rows in ([winner, suppressed], [suppressed, winner, other_box]):
            pipe = VisionPipeline(child_frames=2)
            self.assertFalse(pipe.process(RIVER, [child]).events)
            self.assertFalse(pipe.process(replace(RIVER, timestamp_s=.2), rows).events)
            self.assertFalse(pipe.tracker.tracks)
            self.assertFalse(pipe.process(replace(RIVER, timestamp_s=.4), [child]).events)
            event, = pipe.process(replace(RIVER, timestamp_s=.6), [child]).events
            self.assertEqual(event.review_reason, "suspected_unattended_child")

    def test_invalid_frame_breaks_tracks_even_when_detection_raises(self):
        people = [Detection("走失儿童", track_id="B", unaccompanied=True), Detection("滞留人员")]
        for threaded in (False, True):
            for invalid in (dict(calibrated=False), dict(elevator_h_m=.9),
                            dict(calibration_version="v0")):
                with self.subTest(threaded=threaded, invalid=invalid):
                    pipe = VisionPipeline(ReplayDetector({}), spatial_tracker=SpatialTracker(),
                                          calibration_version="v1", loiter_s=.5, child_frames=2)
                    self.assertFalse(pipe.process(RIVER, people).events)
                    broken = replace(RIVER, timestamp_s=.25, **invalid)
                    with self.assertRaises(KeyError):
                        if threaded:
                            with ThreadPoolExecutor(max_workers=1) as executor:
                                pipe.submit(executor, broken).result()
                        else:
                            pipe.process(broken)
                    self.assertFalse(pipe.tracker.tracks)
                    self.assertFalse(pipe.spatial_tracker._tracks)
                    self.assertFalse(pipe.process(replace(RIVER, timestamp_s=.5), people).events)
                    self.assertEqual(len(pipe.process(replace(RIVER, timestamp_s=1.), people).events), 2)


class EmergencyTests(unittest.TestCase):
    @staticmethod
    def response(rows):
        content = json.dumps({"detections": rows})
        return io.BytesIO(json.dumps({"choices": [{"message": {"content": content}}]}).encode())

    @patch("pathlib.Path.read_bytes", return_value=b"png")
    @patch("patrol_vn.vision_pipeline.urlopen")
    def test_only_valid_emergency_permits_partial_detector_response(self, post, read_image):
        alerts = []
        detector = OpenAICompatibleVLMDetector("https://example.invalid", "demo")
        pipe = VisionPipeline(detector, on_urgent=alerts.append)
        parcel = dict(category="包裹占道", sub_category=None, bbox_xyxy_norm=[.1, .2, .3, .4],
                      confidence=.9, evidence_text="", needs_closeup=False)
        urgent = dict(parcel, category="落水")
        for bad in (dict(parcel, bbox_xyxy_norm=[0, 0, 1.2, 1]), dict(parcel, confidence=None),
                    dict(urgent, bbox_xyxy_norm=None), {"category": "落水"}, None):
            for rows in ([bad, urgent, parcel], [parcel, urgent, bad]):
                alerts.clear()
                post.return_value = self.response(rows)
                first, second = pipe.process(RIVER).events
                self.assertTrue(first.urgent)
                self.assertEqual(alerts, [first])
                self.assertEqual(second.category, "包裹占道")
            post.return_value = self.response([parcel, bad])
            with self.assertRaisesRegex(ValueError, "^invalid detector response$"):
                pipe.process(RIVER)
