import math
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "vision"))
from palm_angle import PalmAngle, metric_arm, palm_plane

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


def metric(arm):
    return metric_arm({n: dict(valid=True, X_m=p["x"], Y_m=p["y"], Z_m=p["z"] + 1.2) for n, p in arm.items()})


def follow(p, turns, t=0.0, bad=lambda i: False, depth=True, swing=lambda i: 0):
    out = []
    for i, turn in enumerate(turns):
        arm, hand = pose(turn, swing(i))
        shown = hand * (1, 1, -1) if bad(i) else hand        # same picture, depth order reversed
        out.append(p.update(shown, arm, t + i * .06, seen(hand) if depth else None, metric(arm))[0])
    return out


class PalmAngleTests(unittest.TestCase):
    def test_angle_is_relative_to_the_elbow_over_the_whole_reach(self):
        for swing in (0, 25, -40):
            for turn in (-50, -20, 0, 30, 60, 100, 130):
                with self.subTest(swing=swing, turn=turn):
                    self.assertAlmostEqual(follow(PalmAngle(), [turn] * 15, swing=lambda i: swing)[-1], turn, delta=5)

    def test_swinging_the_arm_does_not_turn_the_wrist(self):
        out = follow(PalmAngle(), [40] * 40, swing=lambda i: min(i, 30))
        self.assertLess(max(out[10:]) - min(out[10:]), 12)

    def test_depth_corrects_a_mirrored_hand_model(self):
        self.assertAlmostEqual(follow(PalmAngle(), [45] * 20, bad=lambda i: True)[-1], 45, delta=8)

    def test_a_wrong_start_is_left_again(self):
        """On 2026-12-23 14:27 a wrong reading was kept for 8 s although depth contradicted it."""
        p = PalmAngle()
        follow(p, [-50] * 15)
        out = follow(p, [130] * 25, t=.9)
        self.assertAlmostEqual(out[-1], 130, delta=6)

    def test_single_bad_frames_do_not_move_it(self):
        p = PalmAngle()
        follow(p, [30] * 15)
        for i in range(12):
            arm, hand = pose(-150 if i % 4 == 0 else 30)     # palm and back confused
            angle = p.update(hand, arm, .9 + i * .06, seen(hand), metric(arm))[0]
            if angle is not None:
                self.assertAlmostEqual(angle, 30, delta=8)

    def test_elbow_plane_is_measured_with_depth_and_kept_for_a_while(self):
        p = PalmAngle()
        arm, hand = pose(20)
        self.assertEqual(p.update(hand, arm, 0, seen(hand), None)[1], "bend_elbow_once")
        straight, h = pose(20, straight=True)
        self.assertEqual(p.update(h, straight, .1, seen(h), metric(straight))[1], "bend_elbow_once")
        follow(p, [20] * 15, t=.2)
        for i in range(5):                                   # joints hidden: a few frames to be sure again
            reason = p.update(hand, arm, 2 + i * .06, seen(hand), None)[1]
        self.assertEqual(reason, "elbow_plane")
        self.assertEqual(p.update(hand, arm, 9, seen(hand), None)[1], "bend_elbow_once")

    def test_missing_input_holds(self):
        arm, hand = pose(0)
        p = PalmAngle()
        self.assertEqual(p.update(None, arm, 0)[1], "hand_unavailable")
        self.assertEqual(p.update(hand, {}, 0)[1], "elbow_not_seen")
        self.assertIsNone(metric_arm(None))
        self.assertIsNone(metric_arm({"Right_Shoulder": dict(valid=False)}))


class ApplyTests(unittest.TestCase):
    def test_target_for_the_robot_wrist(self):
        from types import SimpleNamespace
        from auto_hand import AutoFingerRange, apply
        arm, hand = pose(40)
        world = [SimpleNamespace(x=p[0], y=p[1], z=p[2]) for p in hand]
        blank = np.zeros((480, 640), np.uint16)
        points = {n: dict(valid=True, X_m=p["x"], Y_m=p["y"], Z_m=p["z"] + 1.2) for n, p in arm.items()}
        for depth in (None, (blank, .001, K)):
            palm = PalmAngle()
            follow(palm, [40] * 15)
            targets = dict(fingers=dict(valid=False), wrist={})
            apply(AutoFingerRange(), SimpleNamespace(calibration={}), targets, world, arm, 1000,
                  palm, [(320.0, 240.0)] * 21, depth, points)
            self.assertTrue(targets["wrist"]["valid"])
            self.assertAlmostEqual(math.degrees(targets["wrist"]["twist_rad"]), 90, delta=8)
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
