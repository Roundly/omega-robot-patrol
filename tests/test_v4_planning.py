"""Round-2 regressions for C01, float32 map metadata and joint limits."""
from dataclasses import asdict, replace
from itertools import permutations
import json
import math
import struct
import unittest

from patrol_vn.contracts import CaptureBundle, MapSnapshot, ObservationPose, Pose2D
from patrol_vn.evaluation import evaluate_c01
from patrol_vn.geo import chest_d435
from patrol_vn.map_planner import GridMap, MapPlanner


def f32(value):
    """Round-trip through an IEEE-754 float32 even on a stdlib-only host."""
    return struct.unpack("f", struct.pack("f", value))[0]


class FloatBoundaryTests(unittest.TestCase):
    def test_yaw_and_joint_stops(self):
        for sign in (-1, 1):
            pose = Pose2D(1., 2., f32(sign * math.pi))
            self.assertEqual(pose.yaw_rad, sign * math.pi)
            with self.assertRaises(ValueError):
                Pose2D(1., 2., sign * (math.pi + 2e-6))
        waypoint = ObservationPose("a", "mall", 0., 0., 0., settle_yaw_rad=f32(math.pi))
        self.assertEqual(waypoint.settle_yaw_rad, math.pi)
        for height, expected in ((f32(.60), .60), (f32(.80), .80),
                                 (.60 - 5e-7, .60), (.80 + 5e-7, .80), (.72, .72)):
            frame = CaptureBundle("c", 0, "mall", "a", 0, "c.png", None,
                                  pose, 0, 0, "v1", True, height)
            self.assertEqual(frame.elevator_h_m, expected)
            self.assertEqual(chest_d435(height), chest_d435(expected))
        for height in (.60 - 2e-6, .80 + 2e-6):
            with self.assertRaises(ValueError):
                chest_d435(height)

    def test_rotated_float32_update_and_true_misalignment(self):
        meta = MapSnapshot(1, 0, .075, 40, 30, (-1.2, .6, math.pi / 3), scene="mall")
        grid = GridMap(meta, set())
        planner = MapPlanner(grid, radius_m=.1)
        origin = tuple(map(f32, (*grid._world(4, 7), meta.origin[2])))
        live = replace(meta, timestamp_s=1., revision=1, resolution_m=f32(.075),
                       origin=origin, width=10, height=10)
        self.assertTrue(planner.update_snapshot(GridMap(live, {(1, 2)})).ok)
        self.assertEqual(planner.dynamic_cells, {(5, 9)})
        for changed in (dict(resolution_m=.0751),
                        dict(origin=(*grid._world(4.001, 7), meta.origin[2])),
                        dict(origin=(*origin[:2], origin[2] + .001))):
            shifted = replace(live, timestamp_s=2., revision=2, **changed)
            self.assertEqual(planner.update_snapshot(GridMap(shifted, set())).code,
                             "MAP_INCOMPATIBLE")
            self.assertEqual(planner.dynamic_cells, {(5, 9)})

    def test_plan_wire_endpoints(self):
        meta = MapSnapshot(1, 0, .25, 20, 20, (0., 0., 0.), scene="mall")
        planner = MapPlanner(GridMap(meta, set()), radius_m=.1)
        try:
            import numpy as np
        except ImportError:
            scalar = int
        else:
            scalar = np.float32
        start = (scalar(1), scalar(1))
        for goal in (start, (scalar(3), scalar(4))):
            plan = planner.plan(start, goal)
            self.assertTrue(plan.ok)
            self.assertTrue(all(type(v) is float for point in plan.path_xy for v in point))
            json.dumps(asdict(plan), allow_nan=False)
        for bad in (True, "1.0", float("nan"), float("inf")):
            self.assertEqual(planner.plan((bad, 1.), start).code, "START_BLOCKED")
            self.assertEqual(planner.plan(start, (bad, 1.)).code, "GOAL_BLOCKED")


class AssignmentTests(unittest.TestCase):
    base = dict(synthetic=True, scene="mall", capture_id="frame", category="通道占用")

    def truth(self, x, **fields):
        return dict(self.base, surface_xyz_map_m=(x, 0., 1.), **fields)

    def prediction(self, x, **fields):
        return dict(self.base, target_xy_m=(x, 0.), loc_status="verified", **fields)

    def test_residual_ground_truth_rejected_even_when_unmatched(self):
        for surface in (None, (0., 0., 1.), (float("nan"), 0., 1.)):
            contaminated = self.prediction(100., surface_xyz_map_m=surface)
            with self.assertRaisesRegex(ValueError, "^prediction contains ground-truth field surface_xyz_map_m$"):
                evaluate_c01([], [contaminated])
        report = evaluate_c01([self.truth(0., target_xy_m=(100., 0.))], [self.prediction(100.)])
        self.assertEqual(report["synthetic"]["per_class"]["通道占用"]["rmse_m"], 100.)

    def test_maximum_cardinality_then_minimum_total_distance(self):
        # The closer prediction is the only feasible partner of truth x=0
        # once x=1.4 is needed for x=3. Greedy confidence matching loses a TP.
        truth = [self.truth(0.), self.truth(3.)]
        detections = [self.prediction(1.4, confidence=.99), self.prediction(.1, confidence=.8)]
        for radius in (None, 1.7):
            for labels in permutations(truth):
                for preds in permutations(detections):
                    report = evaluate_c01(labels, preds, max_match_dist_m=radius)
                    metrics = report["synthetic"]["per_class"]["通道占用"]
                    self.assertEqual((metrics["tp"], metrics["fn"], metrics["fp"]), (2, 0, 0))
                    self.assertAlmostEqual(metrics["max_error_m"], 1.6)
                    self.assertAlmostEqual(metrics["rmse_m"], math.hypot(.1, 1.6) / math.sqrt(2))

    def test_rectangular_assignment_and_named_ids_are_deterministic(self):
        truth = [self.truth(0.), self.truth(2.), self.truth(4.), self.truth(6., object_id="A")]
        preds = [self.prediction(1.), self.prediction(6., object_id="B"), self.prediction(40., object_id="A")]
        baseline = evaluate_c01(truth, preds, max_match_dist_m=1.)
        metrics = baseline["synthetic"]["per_class"]["通道占用"]
        self.assertEqual((metrics["tp"], metrics["max_error_m"]), (2, 34.))
        for labels in permutations(truth):
            for detections in permutations(preds):
                self.assertEqual(evaluate_c01(labels, detections, max_match_dist_m=1.), baseline)
