"""Exercise the same calibrated MJCF geometry and controls as CPU acceptance."""
import importlib.util
import sys
import unittest
from pathlib import Path
from unittest.mock import patch


@unittest.skipUnless(importlib.util.find_spec("mujoco") and importlib.util.find_spec("numpy"),
                     "optional MuJoCo and NumPy")
class SimulatorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root = Path(__file__).resolve().parents[1]
        with patch.object(sys, "path", [str(root), *sys.path]):
            from scripts import verify_mujoco_acceptance

        cls.sim = verify_mujoco_acceptance

    def test_depth_against_scalar_mj_ray(self):
        self.assertLess(self.sim.ray_geometry()["max_error_m"], .001)

    def test_lateral_obstacles_latch_before_wheel_contact(self):
        for angle in (-52, -45):
            with self.subTest(degrees=angle):
                report = self.sim.oblique_entry(angle)
                self.assertEqual(report["statuses"], {"with_pose": "STOP_BLIND_LATCHED",
                                                       "without_pose": "STOP_BLIND_LATCHED"})
                self.assertEqual(report["wheel_contacts"], 0)
                self.assertGreater(report["unbraked_control_wheel_contacts"], 0)

    def test_four_pure_yaw_wall_sweeps(self):
        self.assertEqual(len(self.sim.WALL_TURNS), 4)
        for turn in self.sim.WALL_TURNS:
            with self.subTest(turn=turn):
                report = self.sim.static_wall(*turn)
                self.assertEqual(report["false_blind_latches"], 0)
                self.assertGreater(report["statuses"]["STOP_OBSTACLE"], 0)
