"""Round-3 crossings with actual wheel contacts as an unbraked control."""
import importlib.util
from pathlib import Path
import sys
import unittest
from unittest.mock import patch


@unittest.skipUnless(importlib.util.find_spec("mujoco") and importlib.util.find_spec("numpy"),
                     "optional MuJoCo and NumPy")
class CrossingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root = Path(__file__).resolve().parents[1]
        with patch.object(sys, "path", [str(root), *sys.path]):
            from scripts import verify_mujoco_acceptance

        cls.sim = verify_mujoco_acceptance

    def test_both_pose_modes_latch_and_brake_before_wheel_contact(self):
        expected = {(angle, height, 0) for angle in (-52, -45, 45) for height in (.35, .50)}
        self.assertCountEqual(self.sim.V5_CROSSINGS, expected | {(-45, .50, -1)})
        for angle, height, step in self.sim.V5_CROSSINGS:
            with self.subTest(degrees=angle, height=height, yaw_step=step):
                result = self.sim.v5_crossing(angle, height, step)
                self.assertEqual(result["statuses"], {"with_pose": "STOP_BLIND_LATCHED",
                                                      "without_pose": "STOP_BLIND_LATCHED"})
                self.assertEqual(result["wheel_contacts"], 0)
                self.assertGreater(result["unbraked_control_wheel_contacts"], 0)
                last = result["last_return"]
                self.assertEqual(last["v"], 479.5)
                self.assertAlmostEqual(last["z_m"], height)
                if height == .50:
                    self.assertEqual(result["upper_box_m"], (1.075, .45 if angle > 0 else -.45, .75))
                    self.assertLess(result["first_stop_s"], result["disappeared_s"])
                else:
                    self.assertGreaterEqual(result["visible_frames"], 5)
                    self.assertAlmostEqual(abs(last["y_m"]), .56163, delta=5e-5)
                    self.assertEqual(result["first_stop_s"], result["disappeared_s"])

    def test_static_wall_rotation_outward_and_return(self):
        # Full Cartesian coverage is in static_wall_matrix in CPU acceptance.
        for turn in ((.5, .55, 90, 0, -10, False), (.6, .6, 0, 12, 1, False),
                     (.8, .8, 0, -90, -9, True), (1.8, 1.2, -90, 0, 10, True)):
            with self.subTest(turn=turn):
                report = self.sim.static_wall(*turn)
                self.assertEqual(report["false_blind_latches"], 0)
                self.assertGreater(report["statuses"]["STOP_OBSTACLE"], 0)
