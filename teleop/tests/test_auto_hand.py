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


class PalmLength(unittest.TestCase):
    def test_shrunk_palm_does_not_open_a_fist(self):
        from unified_control import UnifiedController

        def fist(palm):
            pts = [NS(x=0.0, y=0.0, z=0.0) for _ in range(21)]
            pts[5], pts[17] = NS(x=.03, y=-palm, z=0.0), NS(x=-.03, y=-palm, z=0.0)
            pts[9] = NS(x=0.0, y=-palm, z=0.0)
            for i in (4, 8, 12, 16, 20):
                pts[i] = NS(x=0.0, y=-.07, z=.01)
            return pts
        c = UnifiedController()
        good = [c.update(fist(.10), None, 60 * i)["fingers"] for i in range(40)][-1]
        bad = c.update(fist(.04), None, 2400)["fingers"]
        self.assertTrue(good["palm_ok"])
        self.assertFalse(bad["palm_ok"])
        self.assertLess(bad["features"][1], 1.15 * good["features"][1])      # was 2.5 times


class LogTests(unittest.TestCase):
    def test_targets_can_be_written_however_long_the_hand_is_seen(self):
        # 2026-12-23 17:50: after 30 frames with a hand a numpy bool ended the run.
        import json
        import main
        from palm_angle import PalmAngle
        from unified_control import UnifiedController
        c, auto, palm = UnifiedController(), AutoFingerRange(), PalmAngle()
        base = np.random.default_rng(1).normal(0, .03, (21, 3))
        for i in range(80):
            points = [NS(x=x, y=y, z=z) for x, y, z in base * (1 + .5 * math.sin(i / 5))]
            targets = c.update(points, None, i * 60.0)
            apply(auto, c, targets, points, arm(), i * 60.0, palm)
            json.dumps(targets, allow_nan=False)
        self.assertEqual(json.loads(json.dumps(dict(a=np.bool_(True), b=np.float64(2), c=np.arange(2)),
                                               default=main.plain)), dict(a=True, b=2, c=[0, 1]))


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

    def test_resting_hand_does_not_shrink_the_range(self):
        for rest in (1.3, 1.8, 0.8):
            u, a = NS(calibration={}), AutoFingerRange()
            self.feed(a, u, [1.8] * 40 + [0.8] * 40)
            self.feed(a, u, [rest] * 1800, start=10000)      # 60 s half open, open or closed
            self.assertGreater(u.calibration["open"][0], 1.65)
            self.assertLess(u.calibration["fist"][0], 0.95)

    def test_a_stretched_range_comes_back(self):
        """15:32 run: 1.2 s of bad frames set "open" to 2.7 for the rest of the run."""
        u, a = NS(calibration={}), AutoFingerRange()
        cycle = [1.8] * 45 + [0.8] * 45
        self.feed(a, u, cycle * 6)
        self.feed(a, u, [2.8] * 45, start=18000)
        self.assertGreater(u.calibration["open"][0], 1.75)
        self.feed(a, u, cycle * 20, start=19500)
        self.assertLess(u.calibration["open"][0], 1.85)
        self.assertGreater(u.calibration["open"][0], 1.6)
        self.assertFalse(a.manual)

    def test_misjudged_palm_teaches_nothing(self):
        u, a = NS(calibration={}), AutoFingerRange()
        self.feed(a, u, [1.8] * 40 + [0.8] * 40)
        before = u.calibration["open"][0]
        for i in range(200):
            t = targets([2.8] * 5)
            t["fingers"]["palm_ok"] = False
            a.update(u, t, 3000 + 33 * i)
        self.assertEqual(u.calibration["open"][0], before)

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
