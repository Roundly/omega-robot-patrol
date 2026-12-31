"""Small metric fixtures complement the real-map regression."""
import math
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from patrol_vn.contracts import MapSnapshot
from patrol_vn.map_planner import GridMap, MapPlanner, load_map, octile


class MapTests(unittest.TestCase):
    def setUp(self):
        self.meta = MapSnapshot("a", 0, 1.0, 8, 8, (0, 0, 0), scene="mall")

    def test_yaml_and_graymaps(self):
        with TemporaryDirectory() as d:
            folder = Path(d)
            yaml = folder / "map.yaml"
            yaml.write_text("image: 'scan.pgm'\nresolution: 0.075\n"
                            f"origin: [-4.2, 1, {math.pi / 3}] # radians\n"
                            "negate: 1\n", encoding="utf-8")
            for raster in (b"P2\n# graymap\n2 2\n255\n10 255\n128 0",
                           b"P5\r\n2 2\r\n255\r\n\x0a\xff\x80\x00",
                           b"P5\n2 2\n65535\n\x0a\x0a\xff\xff\x80\x80\x00\x00"):
                with self.subTest(header=raster[:12]):
                    (folder / "scan.pgm").write_bytes(raster)
                    grid = load_map(yaml, scene="mall")
                    self.assertEqual(grid.occupied, {(1, 1)})
                    self.assertEqual(grid.unknown, {(0, 0)})
                    self.assertEqual(grid.world_to_grid(*grid.grid_to_world(1, 0)), (1, 0))
                    robot = MapPlanner(grid, radius_m=.01)
                    self.assertFalse(robot.swept_clear([grid.grid_to_world(0, 0)]))

    def test_dynamic_overlap_removal_and_rotated_alignment(self):
        meta = replace(self.meta, origin=(0, 0, math.pi / 2))
        grid = GridMap(meta, {(2, 2)})
        planner = MapPlanner(grid, radius_m=.6)
        other = MapPlanner(grid, radius_m=.6)
        self.assertIs(planner._static, other._static)
        shifted = replace(meta, origin=(-1, -1, math.pi / 2), timestamp_s=1, revision=1)
        self.assertTrue(planner.update_snapshot(GridMap(shifted, {(3, 1), (4, 2), (5, 2)})).ok)
        self.assertEqual(planner.dynamic_cells, {(3, 3), (4, 3)})
        shifted = replace(shifted, timestamp_s=2, revision=2)
        self.assertTrue(planner.update_snapshot(GridMap(shifted, {(5, 2)})).ok)
        shifted = replace(shifted, timestamp_s=3, revision=3)
        goal = grid.grid_to_world(3, 3)  # still touches the remaining dynamic cell
        start = grid.grid_to_world(6, 6)
        self.assertEqual(planner.plan(start, goal).code, "GOAL_BLOCKED")
        self.assertTrue(other.plan(start, goal).ok)
        for bad in (replace(shifted, origin=(-1.5, -1, math.pi / 2)),
                    replace(shifted, resolution_m=.1), replace(shifted, synthetic=False),
                    replace(shifted, origin=(0, 0, 0)), replace(shifted, timestamp_s=0)):
            with self.subTest(bad=bad):
                self.assertEqual(planner.update_snapshot(GridMap(bad, set())).code, "MAP_INCOMPATIBLE")
                self.assertEqual(planner.plan(start, goal).code, "MAP_INCOMPATIBLE")
                self.assertEqual(planner.dynamic_cells, {(4, 3)})

    def test_octile_local_bounds_and_endpoint_diagnostics(self):
        grid = GridMap(self.meta, set())
        planner = MapPlanner(grid, radius_m=.1, divisions=2)
        a, b = (1.5, 1.5), (5.5, 4.5)
        self.assertAlmostEqual(planner.plan(a, b).length_m, 1 + 3 * math.sqrt(2))
        self.assertAlmostEqual(octile(-4, 3), 1 + 3 * math.sqrt(2))
        planner.update_snapshot(GridMap(replace(self.meta, timestamp_s=1, revision=1), {(3, 3)}))
        c, d = (1.33, 3.5), (5.79, 3.5)
        self.assertEqual(planner.plan(c, d, margin_m=0).code, "NO_PATH")
        detour = planner.plan(c, d)
        self.assertTrue(detour.ok)
        self.assertEqual((detour.path_xy[0], detour.path_xy[-1]), (c, d))
        self.assertEqual(planner.plan((3, 3), d).code, "START_BLOCKED")
        self.assertEqual(planner.plan(c, (8, 3)).code, "GOAL_BLOCKED")

    def test_diagonal_requires_both_axial_neighbors(self):
        planner = MapPlanner(GridMap(self.meta, {(2, 2)}), radius_m=.1, divisions=2)
        # The diagonal would clear the disk, but its inner axial neighbor is blocked.
        result = planner.plan((1.5, 2), (2, 1.5))
        self.assertTrue(result.ok)
        self.assertEqual(result.length_m, 1.0)

    def test_sweep_between_samples_and_river_setback(self):
        planner = MapPlanner(GridMap(self.meta, {(2, 2)}), radius_m=.01)
        # Both endpoints clear the corner. The 24 mm segment grazes it.
        a, b = (1.985, 2.002), (2.002, 1.985)
        self.assertTrue(planner.swept_clear([a]))
        self.assertTrue(planner.swept_clear([b]))
        self.assertFalse(planner.swept_clear([a, b]))
        shore = GridMap(self.meta, set()).with_keepout([(5, 0), (8, 0), (8, 8), (5, 8)], .5)
        self.assertIn((4, 3), shore.blocked)
        self.assertNotIn((3, 3), shore.blocked)
        self.assertEqual(MapPlanner(shore).plan((2, 2), (4, 4)).code, "GOAL_BLOCKED")
