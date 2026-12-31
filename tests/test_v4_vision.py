"""Round-2 RGB-D, temporal evidence, and emergency alert regressions."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import unittest

try:
    import numpy as np
except ImportError:
    np = None

from patrol_vn.contracts import CaptureBundle, Intrinsics, ObservationPose, Pose2D, RecheckRequest
from patrol_vn.depth_guard import native_intrinsics
from patrol_vn.geo import chest_d435
from patrol_vn.vision_pipeline import Detection, ReplayDetector, SpatialTracker, VisionPipeline


W, H = 640, 480
FRAME = CaptureBundle("capture", 0, "mall", "P1", 0, "img.png", None, Pose2D(0, 0, 0),
                      1, 1, "v1", True, .6, intrinsics=native_intrinsics(W, H))
RIVER = replace(FRAME, scene="river")
RIM = Detection("设施外观异常", (321/W, 192/H, 353/W, 288/H))


def recheck(depth, *, settle_xy_m=.15):
    goal = ObservationPose("P1", "mall", 0, 0, 0, settle_xy_m=settle_xy_m)
    request = RecheckRequest("req", "parent", "mall", 1, goal,
                             chest_d435().apply((0., 0., 2.))[:2], RIM.category)
    frame = replace(FRAME, mission_mode="RECHECK", parent_event_id="parent",
                    recheck_request_id="req")
    return VisionPipeline().process(frame, [RIM], recheck=request, target_visible=True,
                                    depth_m=depth).recheck_result


class DepthEvidenceTests(unittest.TestCase):
    def test_narrow_foreground_anywhere_in_the_box_blocks_wall_fix(self):
        for x in (321, 335, 349):
            depth = [[3.5] * W for _ in range(H)]
            for row in depth[192:288]:
                row[x:x+4] = [2.] * 4  # Four of 32 columns, at either edge or in the centre.
            for image in ([depth, np.array(depth, np.float32)] if np is not None else [depth]):
                event, = VisionPipeline().process(FRAME, [RIM], depth_m=image).events
                self.assertEqual(event.review_reason, "foreground_background_ambiguity")
                self.assertEqual(event.loc_status, "pending_review")
                self.assertIsNone(event.target_xy_m)
                self.assertEqual(recheck(image).outcome, "unobservable")

    def test_one_pixel_detector_offset_still_occupies_original_target(self):
        wall = [[3.5] * W] * H
        for tolerance in (0., .15):
            result = recheck(wall, settle_xy_m=tolerance)
            self.assertEqual(result.outcome, "unobservable")
            self.assertEqual(result.reason, "target_bearing_occupied")

    @unittest.skipIf(np is None, "requires optional NumPy")
    def test_masked_depth_never_becomes_a_localization_or_an_async_fix(self):
        pipe = VisionPipeline(ReplayDetector({"capture": [RIM]}))
        for dtype in (np.float32, np.uint16):
            depth = np.ma.array(np.full((H, W), 2, dtype), mask=True)
            event, = pipe.process(FRAME, depth_m=depth).events
            self.assertEqual(event.review_reason, "insufficient_valid_depth")
            self.assertIsNone(event.target_xy_m)
            with ThreadPoolExecutor(max_workers=1) as executor:
                pending = pipe.submit(executor, FRAME, depth_m=depth)
                depth.mask[:] = False
                self.assertTrue(np.isnan(pending.depth_m).all())
                self.assertEqual(pending.result().events[0].loc_status, "pending_review")
            depth.mask[192:288, 321:353] = True
            self.assertEqual(recheck(depth).outcome, "unobservable")

    def test_float32_threshold_and_lower_confidence(self):
        pipe = VisionPipeline()
        threshold = np.float32(.35) if np is not None else .3499999940395355
        for confidence, status in ((threshold, "verified"), (.349998, "pending_review")):
            det = replace(RIM, confidence=confidence)
            event, = pipe.process(FRAME, [det], depth_m=[[2.] * W] * H).events
            self.assertEqual(event.loc_status, status)


class RiverTests(unittest.TestCase):
    def test_invalid_capture_breaks_child_and_loiter_streaks(self):
        for bad_frame, kwargs in (
            (replace(RIVER, calibrated=False), {}),
            (replace(RIVER, calibration_version="v0"), {}),
            (replace(RIVER, elevator_h_m=.9), {}),
            (RIVER, {"current_map_epoch": 2}),
            (RIVER, {"current_localization_epoch": 2}),
        ):
            for track in (None, "trusted"):
                pipe = VisionPipeline(spatial_tracker=SpatialTracker(), calibration_version="v1",
                                      child_frames=2, loiter_s=.5)
                people = [Detection("走失儿童", track_id=track, unaccompanied=True),
                          Detection("滞留人员", track_id=track)]
                self.assertFalse(pipe.process(RIVER, people).events)
                self.assertFalse(pipe.process(replace(bad_frame, timestamp_s=.5), people, **kwargs).events)
                self.assertFalse(pipe.tracker.tracks)
                self.assertFalse(pipe.spatial_tracker._tracks)
                self.assertFalse(pipe.process(replace(RIVER, timestamp_s=1.), people).events)
                result = pipe.process(replace(RIVER, timestamp_s=1.5), people)
                self.assertEqual([e.category for e in result.events], ["走失儿童", "滞留人员"])

    def test_explicit_accompaniment_resets_before_reporting_gates(self):
        for track in (None, "trusted"):
            child = Detection("走失儿童", track_id=track, unaccompanied=True)
            for gate in (dict(needs_closeup=True), dict(confidence=.1)):
                pipe = VisionPipeline(child_frames=2, spatial_tracker=SpatialTracker())
                self.assertFalse(pipe.process(RIVER, [child]).events)
                accompanied = replace(child, unaccompanied=False, **gate)
                pipe.process(replace(RIVER, timestamp_s=.25), [accompanied])
                self.assertFalse(pipe.process(replace(RIVER, timestamp_s=.5), [child]).events)
                self.assertTrue(pipe.process(replace(RIVER, timestamp_s=.75), [child]).events)

    def test_suppression_cannot_discard_accompaniment_evidence(self):
        pipe = VisionPipeline(child_frames=2)
        child = Detection("走失儿童", track_id="same", unaccompanied=True)
        accompanied = replace(child, unaccompanied=False, confidence=.1)
        self.assertFalse(pipe.process(RIVER, [child]).events)
        self.assertFalse(pipe.process(replace(RIVER, timestamp_s=.2), [child, accompanied]).events)
        self.assertFalse(pipe.process(replace(RIVER, timestamp_s=.4), [child]).events)

    def test_invalid_river_segments_rejected_at_construction(self):
        for segments in ({"A": 4}, {42: "B"}, {"A": ""}, {" ": "B"}, {"A": None}):
            with self.assertRaises(ValueError):
                VisionPipeline(river_segments=segments)

    def test_urgent_alert_first_and_returned_despite_bad_depth_or_geometry(self):
        alerts = []
        pipe = VisionPipeline(on_urgent=alerts.append)
        parcel = Detection("包裹占道", (.6, .4, .8, .6))
        detections = [parcel, Detection("落水", confidence=.1)]
        extreme = Intrinsics(1.e-310, 430, W/2, H/2, W, H)
        cases = [(replace(RIVER, intrinsics=extreme), [[2.] * W] * H)]
        if np is not None:
            cases.append((RIVER, np.ma.array(np.ones((H, W)), mask=True)))
        for frame, depth in cases:
            urgent, other = pipe.process(frame, detections, depth_m=depth).events
            self.assertEqual(alerts[-1], urgent)
            self.assertTrue(urgent.urgent)
            self.assertEqual(other.loc_status, "pending_review")
            self.assertIsNone(other.target_xy_m)

        # A category from the wrong scene is invalid, but cannot retract the alert.
        with self.assertRaises(ValueError):
            pipe.process(RIVER, [RIM])
        alert, = pipe.process(RIVER, [RIM, Detection("落水")]).events
        self.assertEqual(alerts[-1], alert)
