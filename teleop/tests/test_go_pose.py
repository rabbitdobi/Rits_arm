import io
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import go_pose as gp
import linux_teleop as lt
import lock_pose as lp
from test_lock_pose import LIMITS, Bus
from xm430_arm_demo import DemoError

REST = {1: 2061, 2: 834, 3: 1003, 4: 170}


class Arm(Bus):
    """Motors follow their goal at up to 16 deg/s; the shoulder rests 25 counts low."""

    def __init__(self, **kw):
        super().__init__(**{f"j{m}": v for m, v in REST.items()}, **kw)
        self.goal, self.now, self.block, self.path, self.sent = dict(REST), 0.0, {}, [], []

    def enable(self, start, limits, tolerance):
        self.torque, self.goal = dict.fromkeys(REST, 1), dict(self.pose)
        return dict(self.pose)

    def send_pose(self, pose):
        self.goal = dict(pose)
        self.sent.append(dict(pose))

    def verify_hold(self, pose):
        if pose != self.goal:
            raise DemoError("hold goal unconfirmed")

    def tick(self, _):
        self.now += .05
        for m, g in self.goal.items():
            want = g - (25 if m == 2 and g > 860 else 0)
            new = self.pose[m] + max(-9, min(9, want - self.pose[m]))
            self.pose[m] = min(new, self.block.get(m, 9999))
        self.path.append(dict(self.pose))
        return None


class GoPoseTests(unittest.TestCase):
    def go(self, arm, key=None):
        with redirect_stdout(io.StringIO()):
            return gp.go(arm, LIMITS, dict(gp.DEFAULT), {1: (1521, 2384)}, key or arm.tick, lambda _: "", lambda: arm.now)

    def test_reaches_the_pose_slowly_and_stays_locked(self):
        arm = Arm()
        self.assertEqual(self.go(arm), gp.DEFAULT)
        for m, v in gp.DEFAULT.items():
            self.assertAlmostEqual(arm.pose[m], v, delta=30)
        self.assertEqual(sum(arm.torque.values()), 4)
        for a, b in zip(arm.sent, arm.sent[1:]):
            self.assertLessEqual(max(abs(a[m] - b[m]) for m in a), 21)     # 12 deg/s, 0.15 s at most
        self.assertLess(arm.now, 25)

    def test_goes_on_from_a_locked_arm(self):
        arm = Arm()
        self.go(arm)
        arm.enable = None                                   # a locked arm must not be locked again
        count, asked = len(arm.sent), []
        with redirect_stdout(io.StringIO()):
            again = lambda: gp.go(arm, LIMITS, dict(gp.DEFAULT), {}, arm.tick, asked.append, lambda: arm.now)
            self.assertEqual(again(), gp.DEFAULT)
            self.assertEqual((len(arm.sent), asked), (count, []))    # already there: nothing moves, no question
            arm.pose.update({1: 1700, 2: 900, 3: 1550})     # where a mirror run ended
            arm.goal.update({1: 1700, 2: 960, 3: 1550})
            self.assertEqual(again(), gp.DEFAULT)
        self.assertEqual(len(asked), 1)
        self.assertEqual(arm.sent[count][2], 934)           # normal holding push, no drop
        self.assertAlmostEqual(arm.pose[1], 1953, delta=30)

    def test_partly_locked_is_refused(self):
        arm = Arm()
        arm.torque[2] = 1
        with self.assertRaisesRegex(DemoError, "Only some"):
            self.go(arm)

    def test_lifts_before_it_turns(self):
        arm = Arm()
        self.go(arm)
        first = {m: next(i for i, p in enumerate(arm.sent) if p[m] != REST[m]) for m in REST}
        self.assertEqual(sorted(first, key=first.get), [3, 2, 4, 1])
        self.assertEqual(gp.order({1: 0, 2: 1400, 3: 2400, 4: 0}, gp.DEFAULT), [3, 2, 4, 1])
        self.assertEqual(gp.order({1: 0, 2: 900, 3: 2400, 4: 0}, gp.DEFAULT), [2, 3, 4, 1])

    def test_enter_stops_at_once(self):
        arm = Arm()
        keys = iter([None] * 60 + [""])

        def key(t):
            arm.tick(t)
            return next(keys)
        with self.assertRaisesRegex(DemoError, "Stopped by Enter.*held"):
            self.go(arm, key)
        self.assertLessEqual(max(abs(arm.goal[m] - arm.pose[m]) for m in REST), 34)
        self.assertEqual(sum(arm.torque.values()), 4)

    def test_obstacle_stops_it_without_pushing_on(self):
        arm = Arm()
        arm.block[3] = 1200
        with self.assertRaisesRegex(DemoError, "ID 003 elbow does not follow"):
            self.go(arm)
        self.assertLessEqual(max(p[3] for p in arm.sent), 1200 + gp.GAP_OTHER + 21)
        self.assertEqual(arm.goal[3], 1200)
        self.assertEqual(arm.goal[1], REST[1])

    def test_error_while_moving_still_sends_a_hold(self):
        arm = Arm()
        keys = iter([None] * 40)

        def key(t):
            arm.tick(t)
            try:
                return next(keys)
            except StopIteration:
                raise KeyboardInterrupt from None
        with self.assertRaises(KeyboardInterrupt):
            self.go(arm, key)
        self.assertLessEqual(max(abs(arm.goal[m] - arm.pose[m]) for m in REST), 34)

    def test_lost_stop_is_repeated_or_reported(self):
        for lost, text in ((2, "held where it is"), (99, "NOT CONFIRMED")):
            arm = Arm()
            arm.block[3], left, send = 1200, [lost], arm.send_pose

            def flaky(pose):
                if pose[3] <= 1200 and arm.goal[3] > 1200 and left[0]:
                    left[0] -= 1                   # the stop never arrives
                    return
                send(pose)
            arm.send_pose = flaky
            with self.subTest(lost=lost), self.assertRaisesRegex(DemoError, text):
                self.go(arm)

    def test_heavy_shoulder_stops_any_joint(self):
        arm = Arm()
        arm.ma = 850
        with self.assertRaisesRegex(DemoError, "shoulder carries too much"):
            self.go(arm)
        self.assertLess(arm.now, 6)

    def test_refused_before_anything_moves(self):
        arm = Arm()
        arm.pose[1] = 2600
        with self.assertRaisesRegex(DemoError, "cable limits"):
            self.go(arm)
        self.assertEqual((arm.sent, sum(arm.torque.values())), ([], 0))
        gp.refuse(gp.DEFAULT, LIMITS)
        with self.assertRaisesRegex(DemoError, "table"):
            gp.refuse({**gp.DEFAULT, 2: 860}, LIMITS)
        with self.assertRaisesRegex(DemoError, "motor"):
            gp.refuse(gp.DEFAULT, {**LIMITS, 4: (0, 350)})

    def test_start_pose_file(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "start_pose.json"
            with patch.object(gp.arm_side, "current", return_value="under"), patch.object(gp, "PATH", path):
                self.assertEqual(gp.load(), gp.DEFAULT)
            lp.save({1: 1900, 2: 1100, 3: 1700, 4: 500}, path)
            self.assertEqual(gp.load(path), {1: 1900, 2: 1100, 3: 1700, 4: 500})
            for text in ("{", "[]", '{"pose": {"1": 5}}', '{"pose": {"1": 5, "2": 5, "3": 5, "4": 9999}}'):
                path.write_text(text)
                with self.subTest(text=text), self.assertRaises(DemoError):
                    gp.load(path)

    def test_hold_menu_after_moving_saves_and_loosens(self):
        arm = Arm()
        goals = self.go(arm)
        keys = iter([None, "s", "r", ""])
        with tempfile.TemporaryDirectory() as d, redirect_stdout(io.StringIO()), \
                patch.object(lp.cable_limits, "load", return_value={}):
            lp.run(arm, LIMITS, key=lambda _: next(keys), path=Path(d) / "p.json", goals=goals)
            self.assertEqual(gp.load(Path(d) / "start_pose.json"), gp.DEFAULT)
        self.assertEqual(sum(arm.torque.values()), 0)

    def test_arguments(self):
        with patch.object(sys, "argv", ["x", "mirror", "--arm-port", "p", "--auto-start"]):
            self.assertTrue(lt.arguments().auto_start)
        with patch.object(sys, "argv", ["x", "go-pose", "--arm-port", "p"]):
            self.assertEqual(lt.arguments().command, "go-pose")


if __name__ == "__main__":
    unittest.main()
