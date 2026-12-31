"""Map provenance, bounded updates, heading ingest and C01 regressions for v3."""
from dataclasses import asdict, replace
import json
import math
from pathlib import Path
import unittest

try:
    import numpy as np
except ImportError:
    np = None

from patrol_vn.contracts import (Intrinsics, MapSnapshot, MissionFeedback, MotionCommand,
                                 MotionStatus, Pose2D, PoseSample)
from patrol_vn.evaluation import evaluate_c01
from patrol_vn.geo import PoseBuffer, SE3, wrap_pose_sample
from patrol_vn.map_planner import GridMap, MapPlanner, load_map

ROOT = Path(__file__).resolve().parents[1]


class MapHardeningTests(unittest.TestCase):
    def setUp(self):
        self.meta = MapSnapshot(4, 0., .5, 14, 12, (-1., 2., math.pi/2),
                                scene="mall", map_id="floor-1")
        self.grid = GridMap(self.meta, {(4, 4)})
        self.planner = MapPlanner(self.grid, radius_m=.15)
        self.live = replace(self.meta, timestamp_s=1., revision=4)
        self.dynamic = {(2, 3), (3, 5), (7, 5), (10, 7)}
        self.assertTrue(self.planner.update_snapshot(GridMap(self.live, self.dynamic)).ok)

    def test_p0_07_scene_id_epoch_and_monotonic_revision_required(self):
        update = replace(self.live, timestamp_s=2., revision=5)
        for change in (dict(scene="river"), dict(map_id="floor-2"), dict(map_id=None),
                       dict(map_epoch="4"), dict(revision=3), dict(revision=4),
                       dict(timestamp_s=.5), dict(timestamp_s=1.)):
            with self.subTest(change=change):
                bad = GridMap(replace(update, **change), set())
                self.assertEqual(self.planner.update_snapshot(bad).code, "MAP_INCOMPATIBLE")
                self.assertEqual(self.planner.dynamic_cells, self.dynamic)
                self.assertFalse(self.planner.swept_clear([self.grid.grid_to_world(8, 8)]))
        # Rejections must neither advance the revision nor erase the overlay.
        self.assertTrue(self.planner.update_snapshot(GridMap(update, set())).ok)
        self.assertFalse(self.planner.dynamic_cells)
        self.assertFalse(self.planner.swept_clear([self.grid.grid_to_world(4, 4)]))

    def test_p0_07_real_sample_maps_cannot_be_interchanged(self):
        mall = load_map(ROOT / "examples/mall")
        river = load_map(ROOT / "examples/river", timestamp_s=1, revision=1)
        self.assertEqual(MapPlanner(mall).update_snapshot(river).code, "MAP_INCOMPATIBLE")
        with self.assertRaises(ValueError):
            load_map(ROOT / "examples/river", scene="mall")
        for change in (dict(scene=""), dict(coverage_mode="unknown"),
                       dict(map_id=""), dict(revision=False), dict(revision=-1)):
            with self.assertRaises(ValueError):
                replace(self.meta, **change)

    def test_p1_08_rotated_partial_and_undersized_full_update_only_their_window(self):
        # The physical window is [3,7) x [4,7) in prior cell coordinates.
        # Its immediate neighbours and obstacles past the far edge must survive.
        window = replace(self.live, origin=(-3., 3.5, math.pi/2), width=4, height=3)
        for rev, mode in enumerate(("partial", "full"), 5):
            local = replace(window, coverage_mode=mode, timestamp_s=rev, revision=rev)
            self.assertTrue(self.planner.update_snapshot(GridMap(local, {(1, 0)}, {(2, 1)})).ok)
            self.assertEqual(self.planner.dynamic_cells, {(2, 3), (7, 5), (10, 7), (5, 5)})
            for cell in self.planner.dynamic_cells:
                self.assertFalse(self.planner.swept_clear([self.grid.grid_to_world(*cell)]))
            self.assertTrue(self.planner.swept_clear([self.grid.grid_to_world(3, 5)]))
        clear = GridMap(replace(window, revision=7, timestamp_s=7.), set())
        self.assertTrue(self.planner.update_snapshot(clear).ok)
        self.assertEqual(self.planner.dynamic_cells, {(2, 3), (7, 5), (10, 7)})
        self.assertTrue(self.planner.swept_clear([self.grid.grid_to_world(5, 5)]))

    def test_p1_09_strict_wire_pose_and_continuous_heading_adapter(self):
        with self.assertRaises(ValueError):
            PoseSample(0., 1., 2., 5*math.pi, 2)
        history = PoseBuffer()
        for i in range(5046):
            raw = -5*math.pi + i*math.radians(5)
            sample = wrap_pose_sample(i/30, 1., 2., raw, 2)
            self.assertEqual(sample.unwrapped_yaw_rad, raw)
            self.assertLessEqual(abs(sample.yaw_rad), math.pi)
            self.assertAlmostEqual(math.sin(sample.yaw_rad), math.sin(raw))
            history.add(sample)
            self.assertTrue(history.query(i/30).ok)
        mid = history.query((i-.5)/30).sample
        self.assertAlmostEqual(mid.unwrapped_yaw_rad, raw - math.radians(2.5))
        history.add(wrap_pose_sample((i+1)/30, 1., 2., raw+math.tau, 2))
        self.assertEqual(history.query((i+1)/30).error, "velocity_jump")


class MetricHardeningTests(unittest.TestCase):
    label = dict(synthetic=True, scene="mall", capture_id="a", category="通道占用",
                 surface_xyz_map_m=[0., 0., .1])
    pred = dict(synthetic=True, scene="mall", capture_id="a", category="通道占用",
                loc_status="verified", target_xy_m=(100., 0.))

    def metrics(self, gt, preds, **kw):
        return evaluate_c01(gt, preds, **kw)["synthetic"]["per_class"]["通道占用"]

    def test_p1_06_hundred_meter_anonymous_outlier(self):
        legacy = self.metrics([self.label], [self.pred])
        self.assertEqual(legacy["tp"], 1)
        self.assertEqual(legacy["localized_within_tol"], 0)
        for key in ("median_error_m", "p95_error_m", "max_error_m"):
            self.assertEqual(legacy[key], 100.)
        for pred in (self.pred, dict(self.pred, loc_status="pending_review"),
                     dict(self.pred, target_xy_m=None)):
            strict = self.metrics([self.label], [pred], max_match_dist_m=.5)
            self.assertEqual((strict["tp"], strict["fp"], strict["fn"]), (0, 1, 1))
            for key in ("median_error_m", "p95_error_m", "max_error_m", "rmse_m"):
                self.assertIsNone(strict[key])
        named = self.metrics([dict(self.label, object_id="a")], [dict(self.pred, object_id="a")],
                             max_match_dist_m=.5)
        self.assertEqual((named["tp"], named["max_error_m"]), (1, 100.))

    def test_p1_06_tolerance_inclusive_and_interpolated_percentiles(self):
        errors = (0., .25, .5, 1., 2.)
        gt = [dict(self.label, capture_id=str(i)) for i in range(len(errors))]
        preds = [dict(self.pred, capture_id=str(i), target_xy_m=(x, 0.))
                 for i, x in enumerate(errors)]
        m = self.metrics(gt, preds)
        self.assertEqual((m["localized_within_tol"], m["median_error_m"], m["max_error_m"]),
                         (3, .5, 2.))
        self.assertAlmostEqual(m["p95_error_m"], 1.8)
        m = self.metrics(gt, preds, max_match_dist_m=.5, tol_m=.25)
        self.assertEqual((m["tp"], m["localized_within_tol"]), (3, 2))

    def test_p1_03_bool_is_never_a_coordinate_index_or_epoch(self):
        for fn in (lambda: Pose2D(True, 0, 0), lambda: PoseSample(0, 0, 0, 0, False),
                   lambda: Intrinsics(1, 1, 1, 1, True, 1), lambda: MotionStatus(True, "ACK", False, 1),
                   lambda: SE3(translation=(False, 0, 0)), lambda: SE3.from_matrix(
                       ((1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, 0), (0, 0, 0, True))),
                   lambda: evaluate_c01([], [], tol_m=False),
                   lambda: evaluate_c01([], [], max_match_dist_m=-.1),
                   lambda: evaluate_c01([], [dict(self.pred, confidence=True)])):
            with self.assertRaises(ValueError):
                fn()

    @unittest.skipUnless(np is not None, "requires optional NumPy")
    def test_p1_03_native_numbers_in_evaluation_and_motion_feedback(self):
        gt = dict(self.label, object_id=np.int64(1), map_epoch=np.int64(9),
                  surface_xyz_map_m=np.array([0, 0, .1], dtype=np.float32))
        pred = dict(self.pred, target_xy_m=(np.float32(.25), np.float64(0)),
                    map_epoch=np.int32(9), confidence=np.float32(.8))
        report = evaluate_c01([gt, dict(gt, object_id=np.int64(2))],
                              [pred, dict(pred, target_xy_m=np.array([20., 20.]))],
                              max_match_dist_m=np.float32(.5), tol_m=np.float64(.25))
        self.assertEqual(report["synthetic"]["per_class"]["通道占用"]["localized_within_tol"], 1)
        m = MissionFeedback("r", "PATROL", "MOVING", np.int64(5), ("r", np.int32(0), "p"),
                            (("r", np.int64(0), "p"),), None, (), None, False)
        cmd = MotionCommand(np.int64(5), "GOTO", path_xy=np.array([[1, 2], [3, 4]]),
                            max_speed_mps=np.float32(.5))
        self.assertIs(type(m.current_occurrence[1]), int)
        self.assertIs(type(cmd.path_xy[0][0]), float)
        transform = SE3.from_matrix(np.eye(4, dtype=np.float32))
        self.assertTrue(all(type(v) is float for row in transform.matrix for v in row))
        json.dumps([report, asdict(m), asdict(cmd)], allow_nan=False)
