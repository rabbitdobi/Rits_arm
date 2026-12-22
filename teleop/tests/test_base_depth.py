from pathlib import Path
import sys
import unittest
from unittest.mock import Mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_arm_mirror import COUNTS_PER_DEG, IdentityElbow, Rig, world
from test_torso import pose
from arm_mirror import Continuity, Fusion, MirrorControl, depth_angles, wrap


def points(elbow, wrist=True):
    p = {"Right_Shoulder": (0, 0, 1.2), "Right_Elbow": elbow}
    if wrist:
        p["Right_Wrist"] = (elbow[0], elbow[1] - .25, elbow[2])
    return dict(human_arm=dict(points={n: dict(X_m=x, Y_m=y, Z_m=z, valid=True) for n, (x, y, z) in p.items()}))


class BaseDepthTest(unittest.TestCase):
    def test_heading_needs_no_wrist_and_a_plausible_bone(self):
        self.assertAlmostEqual(depth_angles(points((-.27, 0, 1.2), wrist=False))["base"], -90)
        self.assertAlmostEqual(depth_angles(points((-.19, 0, 1.01)))["base"], -45)
        self.assertNotIn("base", depth_angles(points((-.27, 0, 2.0))))   # elbow depth hit the wall
        self.assertNotIn("base", depth_angles(points((0, .28, 1.2))))    # hanging: no direction

    def test_sources_line_up_and_depth_sets_the_scale(self):
        f = Fusion()
        for _ in range(12):
            a, s = f({"base": -80.0}, {"base": -120.0})
            self.assertAlmostEqual(a["base"], -80)       # the switch itself is not a move
        self.assertEqual(s["base"], "fused")
        a, s = f({"base": -78.0}, {"base": -100.0})
        self.assertAlmostEqual(a["base"], -60)           # 20 deg of depth, not 2 of skeleton
        a, s = f({"base": -78.0}, {})
        self.assertEqual(s["base"], "world")

    def test_spike_and_wild_depth_neither_move_nor_teach(self):
        f = Fusion()
        for _ in range(12):
            f({"base": 45.0}, {"base": 45.0})
        a, s = f({"base": 45.0}, {"base": 125.0})
        self.assertEqual(s["base"], "world")
        for _ in range(10):
            a, _ = f({"base": 45.0}, {})
        self.assertAlmostEqual(a["base"], 45)
        a, s = Fusion()({"base": -80.0}, {"base": 90.0})
        self.assertEqual((a["base"], s["base"]), (-80.0, "world"))

    def test_option_keeps_the_skeleton(self):
        a, s = Fusion(base_depth=False)({"base": -80.0}, {"base": -120.0})
        self.assertEqual(a["base"], -80.0)
        self.assertNotIn("base", s)

    def test_continuity_crosses_180_without_a_turn(self):
        c = Continuity()
        c({"base": 178.0}, {"base": "fused"}, 0.0)
        a, _ = c({"base": -178.0}, {"base": "fused"}, .1)
        self.assertAlmostEqual(a["base"], 182)
        self.assertEqual(c.mode, {})
        a, _ = c({"base": 60.0}, {"base": "fused"}, .2)   # one-frame spike
        self.assertAlmostEqual(wrap(a["base"] - 182), 0)

    def test_default_bands(self):
        def band(**kw):
            return MirrorControl(Mock(), {m: (0, 4095) for m in (1, 2, 3, 4)},
                                 goal={m: 2048 for m in (1, 2, 3, 4)}, **kw).base_band
        self.assertEqual((band(), band(base_depth=False), band(base_band_deg=8)), (5, 15, 8))


def mixed(skeleton_yaw, depth_yaw=None, elbow=60):
    """Skeleton and D455 disagreeing about the heading (depth_yaw None: no depth)."""
    f = world(elbow, raise_deg=-20, yaw_deg=skeleton_yaw)
    if depth_yaw is None:
        for p in f["human_arm"]["points"].values():
            p["valid"] = False
    else:
        f["human_arm"]["points"] = world(elbow, raise_deg=-20, yaw_deg=depth_yaw)["human_arm"]["points"]
    return f


class BaseControlTest(IdentityElbow):
    def assertBaseStill(self, r, deg=1.0):
        self.assertLessEqual(abs(r.state[1] - r.c.start[1]), deg * COUNTS_PER_DEG)

    def test_source_switches_do_not_turn_the_base(self):
        r = Rig(joints=(1, 3), range_deg=120, speed_deg=150).run([mixed(45, 105)] * 20)
        self.assertEqual(r.c.state, "LIVE")
        r.run([mixed(45)] * 12 + [mixed(45, 105)] * 12 + [mixed(45)] * 2 + [mixed(45, 105)] * 20)
        self.assertEqual(r.c.state, "LIVE")
        self.assertBaseStill(r)

    def test_new_operator_does_not_inherit_the_alignment(self):
        for second in (45, 80):    # how far depth and skeleton disagree differs per person
            r = Rig(joints=(1, 3), range_deg=120, speed_deg=150).run([mixed(45, 105)] * 25)
            r.c.frame(dict(mixed(45), depth=dict(color_frame_number=10**6)), ord("r"), r.t, r.t)
            r.t += .07
            near = mixed(45)   # starts on the skeleton; the shoulder alone gives the distance
            near["human_arm"]["points"]["Right_Shoulder"]["valid"] = True
            r.run([near] * 25)
            self.assertEqual(r.c.state, "LIVE")
            r.run([mixed(45, second)] * 40)
            self.assertBaseStill(r)

    def test_one_depth_spike_then_no_depth(self):
        r = Rig(joints=(1, 3), range_deg=120, speed_deg=150).run([mixed(45, 45)] * 20 + [mixed(45, 125)] + [mixed(45)] * 12)
        self.assertBaseStill(r)

    def test_elbow_bend_with_skeleton_drift_does_not_turn_the_base(self):
        r = Rig(joints=(1, 3), range_deg=120, speed_deg=150).run([mixed(0, 0, 40)] * 15)
        r.run([mixed(2 * i, 0, 40 + 7 * i) for i in range(1, 11)])
        self.assertBaseStill(r)

    def test_deliberate_swing_follows_depth(self):
        r = Rig(joints=(1, 3), range_deg=120, speed_deg=150).run([mixed(0, 0)] * 15)
        r.run([mixed(yaw / 3, yaw) for yaw in range(0, 41, 2)] + [mixed(40 / 3, 40)] * 40)
        self.assertAlmostEqual(abs(r.state[1] - r.c.start[1]), 40 * COUNTS_PER_DEG, delta=2.5 * COUNTS_PER_DEG)

    def test_torso_turn_through_a_depth_gap(self):
        def turned(yaw, depth=True):
            f = pose(yaw, 20)
            f["human_arm"]["points"] = mixed(0, yaw + 20 if depth else None)["human_arm"]["points"]
            return f
        r = Rig(joints=(1, 3), torso_compensation=1, range_deg=120, speed_deg=150).run([turned(0)] * 20)
        self.assertEqual(r.c.state, "LIVE")
        r.run([turned(2 * i, depth=not 3 <= i <= 9) for i in range(1, 13)] + [turned(24)] * 20)
        self.assertBaseStill(r, 3)

    def test_skeleton_mode_still_engages_with_a_12_degree_spread(self):
        r = Rig(joints=(1, 3), base_depth=False).run([mixed(y, y) for y in (0, 6, 12, 6) * 6])
        self.assertEqual(r.c.state, "LIVE")


if __name__ == "__main__":
    unittest.main()
