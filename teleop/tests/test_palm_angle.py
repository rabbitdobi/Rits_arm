import math
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "vision"))
from palm_angle import FLIP, PalmAngle, palm_plane

K = (386.0, 386.0, 320.0, 240.0)


def rotate(p, axis, deg):
    a, axis = math.radians(deg), np.asarray(axis, float) / np.linalg.norm(axis)
    return p * math.cos(a) + np.cross(axis, p) * math.sin(a) + np.outer(p @ axis, axis) * (1 - math.cos(a))


def pose(turn, swing=0, straight=False):
    """Arm and flat right hand, upper arm sideways, forearm up; turn = supination in degrees.

    swing turns the whole person about the vertical, which must not change the angle.
    """
    fore = np.array([0.0, -1.0, 0.0]) if not straight else np.array([-1.0, 0.0, 0.0])
    arm = np.array([[0, 0, 0], [-0.3, 0, 0], np.array([-0.3, 0, 0]) + 0.25 * fore])
    hand = np.zeros((21, 3))
    # Fingers up, palm to the camera (-z): the thumb side points to +x in the picture.
    for i, xy in {1: (.03, -.02), 5: (.03, -.09), 9: (.01, -.095), 13: (-.01, -.09), 17: (-.03, -.08)}.items():
        hand[i, :2] = xy
    hand = rotate(hand, (0, -1, 0), turn)
    if straight:
        hand = rotate(hand, (0, 0, 1), -90)
    y = (0, 1, 0)
    arm, hand = rotate(arm, y, swing), rotate(hand, y, swing)
    names = ("Right_Shoulder", "Right_Elbow", "Right_Wrist")
    return {n: dict(zip("xyz", p), visibility=.9) for n, p in zip(names, arm)}, hand


def seen(hand):
    """Normal of the visible side, as the depth plane gives it."""
    n = np.cross(hand[5] - hand[0], hand[17] - hand[0])
    n /= np.linalg.norm(n)
    return n if n[2] < 0 else -n


class PalmAngleTests(unittest.TestCase):
    def test_angle_is_relative_to_the_elbow(self):
        for swing in (0, 25, -40):
            for turn in (-80, -40, 0, 30, 60, 85):
                arm, hand = pose(turn, swing)
                with self.subTest(swing=swing, turn=turn):
                    self.assertAlmostEqual(PalmAngle().update(hand, arm, 0, seen(hand))[0], turn, delta=1)

    def test_depth_picks_the_right_one_of_two_readings(self):
        for turn in (-60, -35, 35, 60):
            arm, hand = pose(turn)
            wrong = hand * (1, 1, -1)                      # same picture, depth order reversed
            angle, reason, info = PalmAngle().update(wrong, arm, 0, seen(hand))
            self.assertAlmostEqual(angle, turn, delta=1)
            self.assertTrue(info["flipped"])
        self.assertEqual(FLIP.tolist(), [-1, -1, 1])

    def test_continuity_picks_without_depth(self):
        p = PalmAngle()
        for i, turn in enumerate(range(0, 81, 10)):
            arm, hand = pose(turn)
            angle = p.update(hand if i < 3 or i % 2 == 0 else hand * (1, 1, -1), arm, i * .06)[0]
            if turn >= 20:
                self.assertAlmostEqual(angle, turn, delta=1)

    def test_elbow_plane_is_kept_while_the_arm_is_straight(self):
        p = PalmAngle()
        arm, hand = pose(0, straight=True)
        self.assertEqual(p.update(hand, arm, 0)[1], "bend_elbow_once")
        bent, h = pose(0)
        self.assertIsNotNone(p.update(h, bent, .1)[0])
        angle, reason, _ = p.update(hand, arm, .2)
        self.assertEqual(reason, "elbow_plane")
        self.assertAlmostEqual(angle, 0, delta=1)
        self.assertEqual(p.update(hand, arm, 9)[1], "bend_elbow_once")   # too old to trust

    def test_missing_input_holds(self):
        arm, hand = pose(0)
        p = PalmAngle()
        self.assertEqual(p.update(None, arm, 0)[1], "hand_unavailable")
        self.assertEqual(p.update(hand, {}, 0)[1], "elbow_not_seen")
        arm["Right_Elbow"]["visibility"] = .1
        self.assertEqual(p.update(hand, arm, 0)[1], "elbow_not_seen")

    def test_contradicting_depth_holds(self):
        arm, hand = pose(0)
        self.assertEqual(PalmAngle().update(hand, arm, 0, np.array([.999, 0, -.04]))[1], "depth_disagrees")


class ApplyTests(unittest.TestCase):
    def test_target_for_the_robot_wrist(self):
        from types import SimpleNamespace
        from auto_hand import AutoFingerRange, apply
        arm, hand = pose(40)
        world = [SimpleNamespace(x=p[0], y=p[1], z=p[2]) for p in hand]
        blank = np.zeros((480, 640), np.uint16)
        for depth in (None, (blank, .001, K)):
            targets = dict(fingers=dict(valid=False), wrist={})
            apply(AutoFingerRange(), SimpleNamespace(calibration={}), targets, world, arm, 1000,
                  PalmAngle(), [(320.0, 240.0)] * 21, depth)
            self.assertTrue(targets["wrist"]["valid"])
            self.assertAlmostEqual(math.degrees(targets["wrist"]["twist_rad"]), 130, delta=1)
            self.assertFalse(targets["wrist"]["depth_used"])
            self.assertEqual(len(targets["hand_px"]), 21)
        apply(AutoFingerRange(), SimpleNamespace(calibration={}), targets, None, arm, 1100, PalmAngle(), None, None)
        self.assertFalse(targets["wrist"]["valid"])


class PlaneTests(unittest.TestCase):
    def scene(self, slope):
        u, v = np.meshgrid(np.arange(640), np.arange(480))
        x = (u - K[2]) / K[0]
        z = 1.2 / (1 - slope * x)                          # plane z = 1.2 + slope * x
        pts = np.zeros((21, 2))
        for i, p in {0: (320, 262), 1: (306, 255), 5: (308, 225), 9: (318, 222), 13: (328, 224), 17: (336, 230)}.items():
            pts[i] = p
        return (z * 1000).astype(np.uint16), pts

    def test_tilt_and_noise(self):
        for slope in (-1, 0, .7):
            raw, pts = self.scene(slope)
            raw[::7, ::5] = 0                              # holes
            raw[225:229, 310:314] = 2500                   # background showing through
            want = np.array([slope, 0, -1]) / math.hypot(slope, 1)
            self.assertGreater(palm_plane(raw, .001, K, pts) @ want, .995)

    def test_unusable_depth(self):
        raw, pts = self.scene(0)
        self.assertIsNone(palm_plane(np.zeros_like(raw), .001, K, pts))
        self.assertIsNone(palm_plane(None, .001, K, pts))
        self.assertIsNone(palm_plane(raw, .001, K, pts + 5000))
        self.assertIsNone(palm_plane(raw, .001, K, pts * np.nan))
        rough = raw.copy()
        rough[::2] += 60
        self.assertIsNone(palm_plane(rough, .001, K, pts))


if __name__ == "__main__":
    unittest.main()
