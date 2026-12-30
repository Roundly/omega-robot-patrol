"""C01 provenance, multiplicity and metric localization."""
import unittest

from patrol_vn.contracts import CaptureBundle, PatrolEvent, Pose2D
from patrol_vn.evaluation import evaluate_c01


class EvaluationTests(unittest.TestCase):
    def setUp(self):
        self.label = dict(synthetic=True, scene="mall", capture_id="frame-1", category="通道占用")
        self.pred = dict(self.label, loc_status="verified", target_xy_m=(1.3, 1.6))

    def test_visible_surface_and_anonymous_instances(self):
        capture = dict(synthetic=True, scene="mall", capture_id="frame-1", rgb_path="rgb.png",
                       gt_annotations=[
                           dict(category="通道占用", surface_xyz_map_m=(5, 5, .3)),
                           dict(category="通道占用", surface_xyz_map_m=(1, 2, 1.5)),
                           dict(category="通道占用", state="normal"),
                       ])
        other = dict(self.pred, target_xy_m=(5, 5), loc_status="pending_review")
        report = evaluate_c01([capture], [self.pred, other])["synthetic"]
        metrics = report["per_class"]["通道占用"]
        self.assertEqual(metrics["tp"], 2)
        self.assertEqual(metrics["localization_coverage"], .5)
        self.assertEqual(metrics["rmse_samples"], 1)
        self.assertAlmostEqual(metrics["rmse_m"], .5)

    def test_ids_duplicates_and_wrong_class(self):
        truth = [dict(self.label, object_id=i, image_ref=f"truth-{i}.png") for i in (1, 2)]
        best = dict(self.pred, object_id=1, image_ref="best.png")
        duplicate = dict(best, confidence=.5, image_ref="duplicate.png")
        wrong = dict(best, object_id=2, category="杂物堆放")
        report = evaluate_c01(truth, [duplicate, best, wrong])["synthetic"]
        self.assertEqual(report["per_class"]["通道占用"]["precision"], .5)
        self.assertEqual(report["per_class"]["通道占用"]["recall"], .5)
        self.assertEqual(report["per_class"]["通道占用"]["localization_coverage"], .5)
        self.assertEqual(report["per_class"]["杂物堆放"]["fp"], 1)
        self.assertEqual(report["false_negatives"], [truth[1]])
        self.assertCountEqual(report["false_positives"], [duplicate, wrong])

    def test_provenance_and_invalid_localization(self):
        for source in (None, 0, "false"):
            with self.assertRaises(ValueError):
                evaluate_c01([dict(self.label, synthetic=source)], [])
        with self.assertRaises(ValueError):
            evaluate_c01([], [dict(self.pred, original_capture={"synthetic": False})])
        for change in (dict(calibrated=False), dict(map_epoch=2), dict(target_xy_m=None)):
            label = dict(self.label, map_epoch=1, target_xy_m=(1, 1))
            report = evaluate_c01([label], [dict(self.pred, **change)])["synthetic"]
            self.assertEqual(report["per_class"]["通道占用"]["localization_coverage"], 0)
            self.assertIsNone(report["per_class"]["通道占用"]["rmse_m"])
        split = evaluate_c01([self.label], [dict(self.pred, synthetic=False)])
        self.assertEqual(split["real"]["false_positives"], [dict(self.pred, synthetic=False)])
        self.assertEqual(split["synthetic"]["false_negatives"], [self.label])

    def test_event_and_subclass(self):
        bundle = CaptureBundle("frame-1", 0., "mall", "P1", 1, "frame.png", None,
                               Pose2D(0, 0, 0), 0, 0, "v1", True, .6)
        event = PatrolEvent("e", bundle, "地面脏污或积水", "地面积水", (2, 1), "verified")
        truth = dict(self.label, category="地面积水", surface_xyz_map_m=(2, 1, 0))
        report = evaluate_c01([truth], [event])["synthetic"]
        self.assertEqual(report["per_class"]["地面脏污或积水"]["rmse_m"], 0.0)
        self.assertEqual(truth["category"], "地面积水")
