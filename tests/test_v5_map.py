"""Round-3 mixed-precision partial map alignment regressions."""
import math
import struct
import unittest
from dataclasses import replace

from patrol_vn.contracts import MapSnapshot
from patrol_vn.map_planner import GridMap, MapPlanner


def f32(value):
    return struct.unpack("f", struct.pack("f", value))[0]


class SnapshotTests(unittest.TestCase):
    def test_large_rotated_offset_in_both_precision_directions(self):
        yaw = math.radians(170)
        exact = MapSnapshot(1, 0., .075, 720, 720, (0., 0., yaw), scene="mall")
        rounded = replace(exact, resolution_m=f32(.075), origin=(0., 0., f32(yaw)))
        for base, patch in ((exact, rounded), (rounded, exact)):
            with self.subTest(base=base):
                planner = MapPlanner(GridMap(base, set()), divisions=1)
                origin = (*GridMap(patch, set())._world(700, 700), patch.origin[2])
                live = replace(patch, timestamp_s=1., revision=1, origin=origin,
                               width=20, height=20, coverage_mode="partial")
                self.assertTrue(planner.update_snapshot(GridMap(live, {(1, 2)}, {(19, 19)})).ok)
                self.assertEqual(planner.dynamic_cells, {(701, 702), (719, 719)})

    def test_cell_tolerance_scales_and_is_capped(self):
        # The thin wide grid exercises the maximum tolerance cheaply.
        for width, shift, accepted in ((720, .0013, True), (720, .0016, False),
                                       (13000, .0049, True), (13000, .0051, False)):
            with self.subTest(width=width, shift=shift):
                height = 720 if width == 720 else 20
                y = height - 20
                meta = MapSnapshot(1, 0., .075, width, height, (0., 0., 0.), scene="mall")
                grid = GridMap(meta, set())
                planner = MapPlanner(grid, divisions=1)
                origin = (*grid._world(700 + shift, y), 0.)
                live = replace(meta, timestamp_s=1., revision=1, origin=origin,
                               width=20, height=20, coverage_mode="partial")
                result = planner.update_snapshot(GridMap(live, {(1, 2)}))
                self.assertEqual(result.code, "OK" if accepted else "MAP_INCOMPATIBLE")
                self.assertEqual(planner.dynamic_cells, {(701, y + 2)} if accepted else set())

    def test_yaw_tolerance_does_not_clear_misaligned_cells(self):
        meta = MapSnapshot(1, 0., .075, 720, 720, (0., 0., 0.), scene="mall")
        grid = GridMap(meta, set())
        planner = MapPlanner(grid, divisions=1)
        origin = grid._world(700, 700)
        live = replace(meta, timestamp_s=1., revision=1, origin=(*origin, 1e-5),
                       width=20, height=20, coverage_mode="partial")
        self.assertTrue(planner.update_snapshot(GridMap(live, {(1, 2)})).ok)
        skew = replace(live, timestamp_s=2., revision=2, origin=(*origin, 1.01e-5))
        self.assertEqual(planner.update_snapshot(GridMap(skew, set())).code, "MAP_INCOMPATIBLE")
        self.assertEqual(planner.dynamic_cells, {(701, 702)})
