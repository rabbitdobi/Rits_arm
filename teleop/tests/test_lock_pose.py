import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import linux_teleop as lt
import lock_pose as lp
from xm430_arm_demo import GOAL_POSITION, STATUS_RETURN_LEVEL, TORQUE_ENABLE, DemoError

LIMITS = {m: (0, 4095) for m in (1, 2, 3, 4)}


class Bus:
    def __init__(self, **pose):
        self.pose = {1: 1950, 2: 1150, 3: 1650, 4: 450, **{int(k[1:]): v for k, v in pose.items()}}
        self.torque, self.goal, self.log = dict.fromkeys(LIMITS, 0), {}, []
        self.ma, self.telemetry, self.torque_may_be_on = 300, None, False

    def check_hardware(self, m):
        pass

    def read(self, m, address, size=1):
        return {STATUS_RETURN_LEVEL: 2, TORQUE_ENABLE: self.torque[m], GOAL_POSITION: self.goal.get(m)}[address]

    def write(self, m, address, value, size=1):
        self.log.append((m, address, value))
        if address == TORQUE_ENABLE:
            self.torque[m] = value
        if address == GOAL_POSITION:
            self.goal[m] = value

    def positions(self):
        return dict(self.pose)

    def fast_positions(self):
        self.telemetry = {m: dict(current_ma=self.ma, voltage_v=12, temperature_c=30) for m in self.pose}
        return dict(self.pose)

    def release(self):
        self.torque = dict.fromkeys(self.torque, 0)
        self.torque_may_be_on = False


class LockPoseTests(unittest.TestCase):
    def go(self, bus, keys, order=(1, 2, 3, 4)):
        """keys: strings typed, None = nothing typed yet, or functions run in between."""
        keys = iter(keys)
        self.seen = []

        def key(_):
            k = next(keys)
            self.seen.append(dict(bus.torque))
            if callable(k):
                k()
                return None
            return k
        out = io.StringIO()
        with tempfile.TemporaryDirectory() as d, redirect_stdout(out), \
                patch.object(lp.cable_limits, "load", return_value={1: (1521, 2384), 3: (1500, 4095)}):
            self.path = Path(d) / "calibration" / "p.json"
            result = lp.run(bus, LIMITS, order, key, self.path)
            self.saved = json.loads(self.path.read_text())["pose"]
        return result, out.getvalue()

    def test_locks_one_after_the_other_then_releases(self):
        bus = Bus()
        result, text = self.go(bus, [None, "", "", "", "", None, "r", ""])
        self.assertEqual(result, 0)
        self.assertEqual([sum(s.values()) for s in self.seen], [0, 0, 1, 2, 3, 4, 4, 4])
        self.assertEqual(self.saved, {"1": 1950, "2": 1150, "3": 1650, "4": 450})
        self.assertIn("ALL LOCKED", text)
        self.assertEqual(sum(bus.torque.values()), 0)
        for m in LIMITS:                                    # the goal is set before the torque
            mine = [a for i, a, _ in bus.log if i == m]
            self.assertLess(mine.index(GOAL_POSITION), mine.index(TORQUE_ENABLE))

    def test_locks_where_the_joint_is_when_enter_is_pressed(self):
        bus = Bus()
        self.go(bus, [lambda: bus.pose.update({1: 1800}), "", "", "", "", "r", ""])
        self.assertEqual(bus.goal[1], 1800)

    def test_only_r_loosens_a_locked_arm(self):
        bus = Bus()
        _, text = self.go(bus, ["", "", "", "", "", "", "x", "2", "r", "n", None, "q"])
        self.assertEqual(sum(bus.torque.values()), 4)       # Enter, x, 2 (no menu) and r-n changed nothing
        self.assertIn("stays locked", text)
        self.assertNotIn("start mirroring", text)

    def test_menu_goes_on_to_mirroring_with_the_arm_locked(self):
        for key, code in (("2", lp.MIRROR_FIXED), ("3", lp.MIRROR_FOLLOW)):
            bus = Bus()
            with patch.dict("os.environ", {"ARM_MENU": "1"}):
                result, text = self.go(bus, ["", "", "", "", key])
            self.assertEqual((result, sum(bus.torque.values())), (code, 4))
            self.assertIn("start mirroring", text)

    def test_back_loosens_only_the_last_joint(self):
        bus = Bus()
        self.go(bus, ["", "", "b", None, "", "", "", "r", ""])
        self.assertEqual(self.seen[3], {1: 1, 2: 0, 3: 0, 4: 0})

    def test_joint_past_its_mark_is_not_locked(self):
        bus = Bus(j4=-64)
        _, text = self.go(bus, ["", "", "", "", lambda: bus.pose.update({4: 440}), "", "r", ""])
        self.assertIn("NOT locked", text)
        self.assertEqual(bus.goal[4], 440)

    def test_warns_when_mirror_would_refuse_the_pose(self):
        _, text = self.go(Bus(j2=834, j3=1003), ["", "", "", "", "r", ""])
        self.assertIn("mirror needs 850", text)
        self.assertIn("mirror needs 1525", text)

    def test_order(self):
        self.go(Bus(), ["", None, "", "", "", "r", ""], order=(4, 3, 2, 1))
        self.assertEqual(self.seen[1], {1: 0, 2: 0, 3: 0, 4: 1})
        with patch.object(sys, "argv", ["x", "lock-pose", "--arm-port", "p", "--order", "4,3,2,1"]):
            self.assertEqual(lt.arguments().order, (4, 3, 2, 1))

    def test_refuses_when_already_locked(self):
        bus = Bus()
        bus.torque[2] = 1
        with self.assertRaisesRegex(DemoError, "still locked"):
            self.go(bus, [])

    def test_overloaded_shoulder_is_lowered_in_steps(self):
        bus, now = Bus(), [0.0]
        lock = lp.PoseLock(bus, LIMITS, clock=lambda: now[0])
        lock.lock(2)
        bus.pose[2] -= 60
        bus.ma, goals = 900, []
        for _ in range(400):                                # 80 s
            now[0] += .2
            lock.read()
            goals.append(bus.goal[2])
        self.assertEqual(goals[25], 1150)                   # not at once
        self.assertLessEqual(max(a - b for a, b in zip(goals, goals[1:])), 34)
        self.assertGreaterEqual(min(goals), 850)
        self.assertLess(goals[-1], 1150)
        bus.ma = 300
        light = lp.PoseLock(Bus(), LIMITS, clock=lambda: now[0])
        light.lock(2)
        for _ in range(400):
            now[0] += .2
            light.read()
        self.assertEqual(light.goals[2], 1150)


if __name__ == "__main__":
    unittest.main()
