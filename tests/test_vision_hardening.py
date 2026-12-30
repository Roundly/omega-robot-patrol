"""Regression cases for v3 §4. No device, network service, or persisted fixtures."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, replace
import io
import json
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

try:
    import numpy as np
except ImportError:
    np = None

from patrol_vn.contracts import CaptureBundle, Intrinsics, Pose2D, RecheckRequest
from patrol_vn.event_store import EventStore
from patrol_vn.geo import chest_d435
from patrol_vn.vision_pipeline import (
    Detection, OpenAICompatibleVLMDetector, ReplayDetector, SpatialTracker, VisionPipeline,
)


# The former 70% central crop was 45 x 35. Keep both sides of its old threshold.
INTR = Intrinsics(63, 49, 31.5, 24.5, 63, 49)
FRAME = CaptureBundle("shot", 0., "mall", "P1", 0, "shot.png", None, Pose2D(0, 0, 0),
                      1, 1, "v1", True, .6, intrinsics=INTR)
OBJECT = Detection("设施外观异常", (0., 0., 1., 1.))


def image(z):
    return [[z] * INTR.width for _ in range(INTR.height)]


def with_patch(w=15, h=15):
    depth = image(3.5)
    for row in depth[17:17+h]:
        row[24:24+w] = [2.] * w
    return depth


def recheck(det, depth, *others):
    pipe = VisionPipeline()
    original, = pipe.process(FRAME, [OBJECT], depth_m=image(2.)).events
    request = RecheckRequest("req", original.event_id, "mall", 1, original.recheck_pose,
                             original.target_xy_m, original.category, map_epoch=1)
    shot = replace(FRAME, capture_id="after", timestamp_s=1., mission_mode="RECHECK",
                   parent_event_id=request.event_id, recheck_request_id=request.request_id)
    return pipe.process(shot, [det, *others], recheck=request, target_visible=True, depth_m=depth)


class ForegroundTests(unittest.TestCase):
    def test_near_mode_below_15_percent_never_verifies_background_or_clears(self):
        # Exercise the 3% or ten-pixel evidence rule and the original audit case.
        bridged = with_patch()
        bridged[10][11:40] = [2. + i * .05 for i in range(1, 30)]
        for depth in (with_patch(), with_patch(16, 16), with_patch(5, 2), bridged):
            event, = VisionPipeline().process(FRAME, [OBJECT], depth_m=depth).events
            self.assertEqual(event.loc_status, "pending_review")
            self.assertEqual(event.review_reason, "foreground_background_ambiguity")
            self.assertIsNone(event.target_xy_m)
            result = recheck(OBJECT, depth)
            self.assertEqual(result.recheck_result.outcome, "unobservable")
            self.assertFalse(any(e.target_xy_m for e in result.events))

    def test_supported_near_mode_is_used_and_a_flying_pixel_is_ignored(self):
        # Two nearby surfaces within 45 cm do not constitute a wall jump.
        close = [[2.3 if z == 3.5 else z for z in row] for row in with_patch(24, 24)]
        det, = VisionPipeline().process(FRAME, [OBJECT], depth_m=close).events
        self.assertEqual(det.loc_status, "verified")
        self.assertAlmostEqual(det.target_xy_m[0], chest_d435().apply((0, 0, 2.))[0])
        far, = VisionPipeline().process(FRAME, [OBJECT], depth_m=with_patch(1, 1)).events
        self.assertAlmostEqual(far.target_xy_m[0], chest_d435().apply((0, 0, 3.5))[0])

    def test_recheck_reports_separate_hazard_but_refuses_clearance_on_target_bearing(self):
        for bbox, outcome in (((.4, .4, .6, .6), "unobservable"), ((.8, .4, .9, .6), "cleared")):
            result = recheck(replace(OBJECT, bbox_xyxy_norm=bbox), image(3.5))
            self.assertEqual(result.recheck_result.outcome, outcome)
            self.assertEqual(result.events[0].loc_status, "verified")

    def test_confidence_and_closeup_gate_valid_coordinates_and_clearance(self):
        pipe = VisionPipeline()
        for det, reason in ((replace(OBJECT, confidence=.34), "low_confidence"),
                            (replace(OBJECT, needs_closeup=True), "needs_closeup")):
            event, = pipe.process(FRAME, [det], depth_m=image(2.)).events
            self.assertEqual((event.loc_status, event.review_reason), ("pending_review", reason))
            self.assertIsNone(event.target_xy_m)
            self.assertEqual(recheck(det, image(2.)).recheck_result.outcome, "unobservable")
        accepted, = pipe.process(FRAME, [replace(OBJECT, confidence=.35)], depth_m=image(2.)).events
        self.assertEqual(accepted.loc_status, "verified")

    def test_nms_before_projection_keeps_best_per_class_and_preserves_distinct_hazards(self):
        first = Detection("杂物堆放", (.1, .2, .4, .6), .65)
        best = Detection("杂物堆放", (.11, .2, .41, .6), .95)
        separate = Detection("杂物堆放", (.6, .2, .9, .6))
        overlap = replace(first, category="通道占用")
        events = VisionPipeline().process(FRAME, [first, best, separate, overlap], depth_m=image(2.)).events
        self.assertEqual([(e.category, e.confidence) for e in events],
                         [(d.category, d.confidence) for d in (best, separate, overlap)])

    def test_nms_cannot_discard_evidence_on_recheck_bearing(self):
        best = replace(OBJECT, bbox_xyxy_norm=(.51, .4, .95, .6))
        other = replace(OBJECT, bbox_xyxy_norm=(.45, .4, .9, .6), confidence=.7)
        result = recheck(best, image(3.5), other)
        self.assertEqual(len(result.events), 1)
        self.assertEqual(result.recheck_result.outcome, "unobservable")

    def test_bool_cannot_impersonate_a_numeric_detection_or_configuration(self):
        for build in (lambda: Detection("通道占用", confidence=True),
                      lambda: Detection("通道占用", (False, 0, 1, 1)),
                      lambda: VisionPipeline(child_frames=True),
                      lambda: VisionPipeline(merge_k=False),
                      lambda: VisionPipeline(min_confidence=True)):
            with self.assertRaises(ValueError):
                build()


@unittest.skipUnless(np is not None, "requires optional NumPy")
class NumpyTests(unittest.TestCase):
    def test_vectorized_ambiguity_and_async_depth_snapshot(self):
        pipe = VisionPipeline(ReplayDetector({"shot": [OBJECT]}))
        depth = np.array(with_patch(), dtype=np.float32)
        with patch("patrol_vn.vision_pipeline.quantiles", side_effect=AssertionError("scalar loop")):
            with ThreadPoolExecutor(max_workers=1) as executor:
                pending = pipe.submit(executor, FRAME, depth_m=depth)
                self.assertIsInstance(pending.depth_m, np.ndarray)
                self.assertFalse(np.shares_memory(depth, pending.depth_m))
                self.assertFalse(pending.depth_m.flags.writeable)
                depth[:] = 3.5
                event, = pending.result().events
            self.assertEqual(event.review_reason, "foreground_background_ambiguity")
        self.assertEqual(recheck(OBJECT, pending.depth_m).recheck_result.outcome, "unobservable")

    def test_numpy_calibration_and_scalars_roundtrip_store(self):
        frame = replace(FRAME, timestamp_s=np.float32(2), elevator_h_m=np.float64(.6),
                        base_pose=Pose2D(np.float32(.1), np.float64(-.5), np.int64(0)),
                        route_index=np.int64(3), map_epoch=np.int64(9), localization_epoch=np.int32(1),
                        intrinsics=Intrinsics(np.float32(63), np.float64(49), 31.5, 24.5,
                                              np.int64(63), np.int32(49)), synthetic=False)
        det = Detection(OBJECT.category, np.array([0, 0, 1, 1], np.float32), np.float32(.9))
        pipeline = VisionPipeline(calibration=np.array(chest_d435().matrix, dtype=np.float32),
                                  min_confidence=np.float64(.4), child_frames=np.int64(2))
        event, = pipeline.process(frame, [det], depth_m=np.array(image(2.), dtype=np.float32),
                                  current_map_epoch=np.int64(9)).events
        self.assertEqual(event.loc_status, "verified")
        self.assertIs(type(pipeline.child_frames), int)
        self.assertIs(type(det.confidence), float)
        self.assertTrue(all(type(v) is float for v in det.bbox_xyxy_norm))
        self.assertIs(type(frame.map_epoch), int)
        json.dumps(asdict(event), allow_nan=False)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "ledger.json"
            EventStore(path).add(event)
            self.assertEqual(EventStore(path).get("mall", event.event_id), event)


class GroundTests(unittest.TestCase):
    puddle = Detection("地面积水", (.4, .55, .6, .75))

    @staticmethod
    def dry_floor(slope=0., height=0.):
        # Simulate z = height + slope*x using optical Z at every pixel centre.
        cam = chest_d435()
        ox, _, oz = cam.translation
        depth = image(0.)
        for v, row in enumerate(depth):
            rx, _, rz = cam.rotate((0., (v + .5 - INTR.cy) / INTR.fy, 1.))
            for u in range(INTR.width):
                if 25 <= u < 38 and 26 <= v < 37:
                    row[u] = 1.5 if u % 5 == 0 else 0.  # Invalid or reflected inside.
                elif (u + v) % 17 == 0:
                    row[u] = .45  # Sparse outliers in the surrounding dry floor.
                elif rz < slope * rx:
                    row[u] = (oz - height - slope * ox) / (slope * rx - rz)
        return depth

    def test_surrounding_dry_floor_used_instead_of_reflection_or_nominal_plane(self):
        depth = self.dry_floor(slope=.055, height=.035)
        event, = VisionPipeline().process(FRAME, [self.puddle], depth_m=depth).events
        self.assertEqual(event.loc_status, "verified")
        cam = chest_d435()
        ox, _, oz = cam.translation
        rx, _, rz = cam.rotate((0., .15, 1.))
        expected = ox + rx * (oz - .035 - .055 * ox) / (.055 * rx - rz)
        self.assertAlmostEqual(event.target_xy_m[0], expected, places=6)

    def test_insufficient_noisy_or_steep_ring_must_not_fall_back_to_nominal_plane(self):
        high, low = self.dry_floor(height=.04), self.dry_floor(height=-.04)
        noisy = [[z if (v+u) % 2 else low[v][u] for u, z in enumerate(row)]
                 for v, row in enumerate(high)]
        for depth in (image(0.), image(1.5), noisy, self.dry_floor(slope=.3)):
            event, = VisionPipeline().process(FRAME, [self.puddle], depth_m=depth).events
            self.assertEqual(event.loc_status, "pending_review")
            self.assertIsNone(event.target_xy_m)

    def test_pitch_error_propagates_in_quadrature_even_without_depth(self):
        det = Detection("地面积水")
        base, = VisionPipeline().process(FRAME, [det]).events
        error = math.radians(.8)
        expected = chest_d435().translation[2] * error / math.sin(math.radians(15))**2
        for sign in (-1, 1):
            event, = VisionPipeline(pitch_error_rad=sign*error).process(FRAME, [det]).events
            self.assertAlmostEqual(event.uncertainty_m, math.hypot(base.uncertainty_m, expected))


class RiverTests(unittest.TestCase):
    frame = replace(FRAME, scene="river")

    def test_urgent_rgb_alert_survives_invalid_geometry_and_nonurgent_gates(self):
        alert = Detection("落水", confidence=.1, needs_closeup=True)
        for frame, calibration in ((replace(self.frame, elevator_h_m=.80001), None),
                                   (replace(self.frame, calibrated=False), None),
                                   (replace(self.frame, intrinsics=None), None),
                                   (self.frame, ((0.,),))):
            alerts = []
            pipe = VisionPipeline(on_urgent=alerts.append, calibration=calibration)
            event, = pipe.process(frame, [alert], depth_m=object()).events
            self.assertEqual(alerts, [event])
            self.assertTrue(event.urgent)
            self.assertIsNone(event.bearing_rad)
            self.assertEqual(event.review_reason, "urgent_visual_alert_geometry_invalid")

    def test_vlm_relative_path_optional_field_and_anonymous_temporal_rules(self):
        person = dict(category="滞留人员", sub_category=None, bbox_xyxy_norm=[.2, .3, .4, .7],
                      confidence=.95, evidence_text="", needs_closeup=False)
        child = dict(person, category="走失儿童", bbox_xyxy_norm=[.6, .3, .8, .7], unaccompanied=True)
        msg = json.dumps({"detections": [person, child]})
        reply = json.dumps({"choices": [{"message": {"content": msg}}]}).encode()
        with tempfile.TemporaryDirectory() as tmp, patch("patrol_vn.vision_pipeline.urlopen") as post:
            post.side_effect = lambda *args, **kwargs: io.BytesIO(reply)
            (Path(tmp) / self.frame.image_ref).write_bytes(b"png")
            detector = OpenAICompatibleVLMDetector("https://example.invalid", "demo", image_root=Path(tmp))
            pipe = VisionPipeline(detector, spatial_tracker=SpatialTracker(), loiter_s=2., child_frames=3)
            for t in range(3):
                result = pipe.process(replace(self.frame, capture_id=f"shot{t}", timestamp_s=t))
                if t < 2:
                    self.assertFalse(result.events)
            self.assertEqual([(e.category, e.loc_status) for e in result.events],
                             [("滞留人员", "verified"), ("走失儿童", "pending_review")])
            self.assertEqual(post.call_count, 3)
            with self.assertRaises(ValueError):
                detector.detect(replace(self.frame, image_ref="../outside.png"))

    def test_spatial_association_resets_for_motion_epoch_gap_and_accompaniment(self):
        pipe = VisionPipeline(spatial_tracker=SpatialTracker(), child_frames=2)
        child = Detection("走失儿童", unaccompanied=True)

        def events(t, accompanied=False, x=0., epoch=1):
            frame = replace(self.frame, timestamp_s=t, base_pose=Pose2D(x, 0, 0), map_epoch=epoch)
            return pipe.process(frame, [replace(child, unaccompanied=not accompanied)]).events

        self.assertFalse(events(0))
        self.assertFalse(events(1, accompanied=True))
        self.assertFalse(events(2))
        self.assertFalse(events(3, x=2))
        self.assertFalse(events(4, x=2, epoch=2))
        self.assertFalse(events(6, x=2, epoch=2))
        self.assertEqual(events(7, x=2, epoch=2)[0].review_reason, "suspected_unattended_child")


if __name__ == "__main__":
    unittest.main()
