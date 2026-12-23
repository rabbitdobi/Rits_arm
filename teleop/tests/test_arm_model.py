import json
import random
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import arm_model as am
import arm_side
import go_pose
from arm_mirror import MirrorControl
from test_arm_mirror import Rig, world
from xm430_arm_demo import DemoError

M = am.ArmModel(**json.loads(am.BENCH.read_text())["values"], measured=True)     # the lab arm
START = {1: 1450, **am.GOOD_START}
CUP = {1: 1450, 2: 1775, 3: 2600, 4: 3300}


def ok(pose, slack=0.002):
    return not M.blocked(pose, slack)


class ModelTests(unittest.TestCase):
    def test_known_poses(self):
        self.assertEqual(M.blocked({1: 0, 2: 1573, 3: 1547, 4: 3941}), ["reach"])     # could not lift there
        for pose in (START, CUP):
            self.assertEqual(M.blocked(pose), [])
        p = M.points(CUP)["palm"]
        self.assertTrue(.25 < p[0] < .30 and .05 < p[1] < .09, p)                      # at a cup on the table
        up = am.ArmModel().points({2: 2048, 3: 1024, 4: am.WRIST_STRAIGHT})            # straight up
        self.assertAlmostEqual(up["tips"][1], .12 + .130 + .124 + .16)
        self.assertAlmostEqual(up["tips"][0], 0, places=6)

    def test_each_limit_is_found(self):
        self.assertIn("table", M.blocked({2: 1500, 3: 2300, 4: 3900}))
        self.assertIn("base", M.blocked({2: 1500, 3: 2850, 4: 3800}))
        self.assertIn("joints", M.blocked({2: 2300, 3: 2300, 4: 3600}))

    def test_level_hand_is_stopped_by_its_palm(self):
        def level(height):                                   # hand horizontal, its line at this height
            return min(({1: 0, 2: s, 3: e, 4: w} for s in range(1500, 1900, 20) for e in range(2200, 2700, 20)
                        for w in range(3000, 3900, 20)),
                       key=lambda p: abs(M.points(p)["wrist"][1] - height) + abs(M.points(p)["tips"][1] - height))
        p = level(.06)
        self.assertGreater(M.points(p)["tips"][1], .05)      # the fingertips are well clear ...
        self.assertLess(M.height(p), .02)                    # ... but the palm is not
        self.assertIn("table", M.blocked(p))
        for t in json.loads(am.BENCH.read_text())["touches"]:
            self.assertGreater(M.height({int(m): v for m, v in t["pose"].items()}), -.004)
        lying = {1: 1203, 2: 1002, 3: 1005, 4: 4192}         # 17:12: palm on the table, fingertips not
        self.assertAlmostEqual(M.height(lying), 0, delta=.003)
        self.assertGreater(M.points(lying)["tips"][1], .02)

    def test_limit_never_leaves_the_allowed_space(self):
        rng = random.Random(1)
        pose, slid = dict(START), 0
        for _ in range(4000):
            want = {1: 1450, 2: pose[2] + rng.randint(-120, 120), 3: pose[3] + rng.randint(-120, 120),
                    4: pose[4] + rng.randint(-120, 120)}
            new = M.limit(pose, want)
            self.assertEqual(M.blocked(new, 1e-6), [], (pose, want, new))
            for m in (2, 3, 4):                      # never past or away from what was asked
                self.assertTrue(min(pose[m], want[m]) <= new[m] <= max(pose[m], want[m]))
            slid += new != want and new != pose
            pose = new
        self.assertGreater(slid, 100)

    def test_outside_only_the_way_back_is_open(self):
        far = {1: 0, 2: 1573, 3: 1547, 4: 3941}
        back = {**far, 2: 1700}
        self.assertEqual(M.limit(far, back), back)
        self.assertEqual(M.limit(far, {**far, 2: 1450})[2], 1573)


class MirrorTests(unittest.TestCase):
    def test_wild_operator_never_gets_the_arm_out_of_the_model(self):
        for seed in range(6):
            rng = random.Random(seed)
            r = Rig(joints=(1, 2, 3, 4))
            r.state.update(START)
            r.c = MirrorControl(r.bus, {m: (0, 4095) for m in START}, (1, 2, 3, 4), arm_side.signs("over"),
                                range_deg=120, speed_deg=150, goal=dict(START), clock=lambda: r.t,
                                log=r.lines.append, model=M)
            r.bus.send_pose.side_effect = lambda p: r.state.update(
                {m: r.state[m] + max(-90, min(90, v - r.state[m])) for m, v in p.items()})
            r.run([world(60)] * 20)
            self.assertEqual(r.c.state, "LIVE")
            pose, moved, z = [60, 0, 0, 0], set(), M.height(r.state)
            for _ in range(60):
                want = [rng.uniform(5, 130), rng.uniform(-60, 60), rng.uniform(-40, 40), rng.uniform(-50, 50)]
                for _ in range(7):
                    pose = [p + max(-9, min(9, w - p)) for p, w in zip(pose, want)]
                    r.run([world(pose[0], raise_deg=pose[1], yaw_deg=pose[2], wrist_deg=pose[3])], dt=.05)
                    self.assertTrue(ok(r.state), (seed, r.state, M.margins(r.state)))
                    self.assertLess(z - M.height(r.state), .05 * .24)
                    z = M.height(r.state)
                    moved.add(tuple(r.state.values()))
            self.assertIsNone(r.c.fault)
            self.assertGreater(len(moved), 60)


class RouteTests(unittest.TestCase):
    def test_from_the_table_to_the_start_pose(self):
        for lying in ({1: 1207, 2: 866, 3: 899, 4: 2998}, {1: 1022, 2: 1662, 3: 2074, 4: 3968}, CUP):
            way = go_pose.route(lying, START, M)
            self.assertEqual((sorted(way), way[-1]), ([1, 2, 3, 4], 1))
            pose, lowest = dict(lying), M.height(lying)
            for m in way:
                for k in range(1, 11):
                    self.assertGreaterEqual(M.height({**pose, m: pose[m] + (START[m] - pose[m]) * k // 10}),
                                            min(lowest, am.CLEAR) - .006)
                pose[m] = START[m]

    def test_bad_target_is_refused(self):
        with self.assertRaisesRegex(DemoError, "reach"):
            go_pose.route(START, {1: 1353, 2: 1573, 3: 1547, 4: 3941}, M)


if __name__ == "__main__":
    unittest.main()
