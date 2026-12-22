import math
from pathlib import Path
import sys
from types import SimpleNamespace as NS
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "vision"))
from auto_hand import AutoFingerRange, apply, forearm_twist


def arm(wrist=(0.3, -0.25, 0.0), elbow=(0.3, 0.05, 0.0), vis=0.9):
    """Default: forearm raised straight up (+y is down)."""
    return {"Right_Elbow": dict(zip("xyz", elbow), visibility=vis),
            "Right_Wrist": dict(zip("xyz", wrist), visibility=vis)}


def hand(normal):
    """21 points whose palm normal cross(p5 - p0, p17 - p0) points along `normal`."""
    n = np.array(normal, dtype=float)
    u = np.cross(n, [1.0, 0.0, 0.0]) if abs(n[0]) < 0.9 else np.cross(n, [0.0, 1.0, 0.0])
    u /= np.linalg.norm(u)
    v = np.cross(n, u)
    pts = [NS(x=0.0, y=0.0, z=0.0) for _ in range(21)]
    pts[5] = NS(x=u[0] * .08, y=u[1] * .08, z=u[2] * .08)
    pts[17] = NS(x=v[0] * .08, y=v[1] * .08, z=v[2] * .08)
    return pts


class Twist(unittest.TestCase):
    def test_palm_to_camera_is_zero(self):
        angle, reason = forearm_twist(hand((0, 0, -1)), arm())
        self.assertEqual(reason, "forearm_twist")
        self.assertAlmostEqual(angle, 0.0, places=6)

    def test_sideways_is_quarter_turn_and_back_is_half(self):
        a, _ = forearm_twist(hand((1, 0, 0)), arm())
        b, _ = forearm_twist(hand((-1, 0, 0)), arm())
        c, _ = forearm_twist(hand((0, 0, 1)), arm())
        self.assertAlmostEqual(abs(a), math.pi / 2, places=6)
        self.assertAlmostEqual(a, -b, places=6)
        self.assertAlmostEqual(abs(c), math.pi, places=6)

    def test_swinging_the_arm_alone_is_not_rotation(self):
        # Forearm pointing to the side instead of up, palm still to the camera: still 0.
        angle, _ = forearm_twist(hand((0, 0, -1)), arm(wrist=(0.6, 0.05, 0.0)))
        self.assertAlmostEqual(angle, 0.0, places=6)

    def test_forearm_at_camera_and_hidden_elbow_hold(self):
        self.assertEqual(forearm_twist(hand((0, 0, -1)), arm(wrist=(0.3, 0.05, -0.3)))[1], "forearm_at_camera")
        self.assertEqual(forearm_twist(hand((0, 0, -1)), arm(vis=0.1))[1], "elbow_not_seen")
        self.assertEqual(forearm_twist(None, arm())[1], "hand_unavailable")


def targets(features):
    return {"fingers": {"valid": False, "features": list(features)}, "wrist": {}}


class Range(unittest.TestCase):
    def feed(self, auto, unified, values, start=0):
        for i, v in enumerate(values):
            auto.update(unified, targets([v] * 5), start + 33 * i)

    def test_learns_after_open_and_close(self):
        u, a = NS(calibration={}), AutoFingerRange()
        self.feed(a, u, [1.8] * 40)
        self.assertEqual(u.calibration, {})
        self.assertIn("open and close", a.status)
        self.feed(a, u, [0.8] * 40, start=2000)
        self.assertGreater(u.calibration["open"][0], 1.7)
        self.assertLess(u.calibration["fist"][0], 0.9)

    def test_range_only_widens(self):
        u, a = NS(calibration={}), AutoFingerRange()
        self.feed(a, u, [1.8] * 40 + [0.8] * 40)
        self.feed(a, u, [1.3] * 900, start=10000)  # 30 s of half-open hand
        self.assertGreater(u.calibration["open"][0], 1.7)
        self.assertLess(u.calibration["fist"][0], 0.9)

    def test_manual_keys_take_over(self):
        u, a = NS(calibration={}), AutoFingerRange()
        self.feed(a, u, [1.8] * 40 + [0.8] * 40)
        u.calibration = {"open": np.full(5, 2.0), "fist": np.full(5, 0.5)}
        self.feed(a, u, [1.0] * 40, start=5000)
        self.assertEqual(u.calibration["open"][0], 2.0)
        self.assertTrue(a.manual)

    def test_apply_replaces_wrist(self):
        u, a = NS(calibration={}), AutoFingerRange()
        t = targets([1.0] * 5)
        apply(a, u, t, hand((0, 0, -1)), arm(), 0)
        self.assertTrue(t["wrist"]["valid"])
        self.assertEqual(t["wrist"]["method"], "forearm_axis")
        self.assertEqual(len(t["hand_world"]), 21)


if __name__ == "__main__":
    unittest.main()
