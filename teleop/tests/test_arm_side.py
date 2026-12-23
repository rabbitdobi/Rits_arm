import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import arm_model
import arm_side
import cable_limits
import calibrate
import go_pose
import linux_teleop as lt
import lock_pose
import xm430_arm_demo as x
from test_arm_mirror import Rig, world
from test_lock_pose import LIMITS, Bus

# Bench 2026-12-23 15:48, arm held over the top: raw motor counts.
RAW = {1: 1950, 2: 2794, 3: 1515, 4: 3207}


def motors(raw, over=True):
    """An ArmBus over simulated motor registers {(motor, address): value}."""
    regs = {(m, x.PRESENT_POSITION): v & 0xFFFFFFFF for m, v in raw.items()}
    regs.update({(m, x.HARDWARE_ERROR): 0 for m in raw})
    bus = x.ArmBus.__new__(x.ArmBus)
    bus.over, bus.port, sent = over, None, {}

    def write(port, m, address, value):
        regs[m, address] = value
        return 0, 0

    class Writer:
        def __init__(self, *a):
            pass

        def addParam(self, m, data):
            sent[m] = int.from_bytes(bytes(data), "little")
            return True

        def txPacket(self):
            regs.update({(m, x.GOAL_POSITION): v for m, v in sent.items()})
            return 0
    read = lambda port, m, address: (regs[m, address], 0, 0)
    bus.packet = Mock(read1ByteTxRx=read, read4ByteTxRx=read, write1ByteTxRx=write, write4ByteTxRx=write)
    sync = Mock()
    sync.txRxPacket.return_value = 0
    sync.getData.side_effect = lambda m, a, n: {x.PRESENT_CURRENT: 65536 - 100, x.PRESENT_VOLTAGE: 119,
                                                x.PRESENT_TEMPERATURE: 30}.get(a, regs.get((m, a)))
    bus.sdk = Mock(COMM_SUCCESS=0, GroupSyncWrite=Writer, GroupSyncRead=Mock(return_value=sync))
    return bus, regs


class TurnTests(unittest.TestCase):
    def test_only_the_shoulder_is_turned_and_all_ways_agree(self):
        bus, regs = motors(RAW)
        want = {**RAW, 2: 1301}
        self.assertEqual(bus.positions(), want)
        self.assertEqual(bus.fast_positions(), want)
        self.assertEqual((bus.telemetry[2]["current_ma"], bus.telemetry[3]["current_ma"]), (269.0, -269.0))
        bus.send_pose(want)
        self.assertEqual({m: regs[m, x.GOAL_POSITION] for m in RAW}, RAW)      # hold = no motion
        bus.verify_hold(want)
        bus.write(2, x.GOAL_POSITION, 1401, 4)
        self.assertEqual(regs[2, x.GOAL_POSITION], 2694)                       # up = raw count down
        self.assertEqual(bus.read(2, x.GOAL_POSITION, 4), 1401)
        bus.write(2, x.PROFILE_VELOCITY, 12, 4)
        self.assertEqual(regs[2, x.PROFILE_VELOCITY], 12)

    def test_past_the_mark_keeps_its_sign(self):
        self.assertEqual(motors({**RAW, 2: 4200})[0].positions()[2], -105)
        self.assertEqual(motors({**RAW, 2: -30})[0].positions()[2], 4125)

    def test_under_is_unchanged(self):
        self.assertEqual(motors(RAW, over=False)[0].positions(), RAW)


class SideTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.dir = Path(folder.name)
        for module, name in ((arm_side, "arm_side"), (cable_limits, "cable_limits"), (go_pose, "start_pose"),
                             (lock_pose, "locked_pose"), (arm_model, "arm_model")):
            p = patch.object(module, "PATH", self.dir / f"{name}.json")
            p.start()
            self.addCleanup(p.stop)
        real = arm_side.current                      # its default path was bound before the patch
        p = patch.object(arm_side, "current", lambda path=None: real(path or self.dir / "arm_side.json"))
        p.start()
        self.addCleanup(p.stop)
        store = arm_side.store
        p = patch.object(arm_side, "store", lambda side: store(side, self.dir / "arm_side.json"))
        p.start()
        self.addCleanup(p.stop)

    def test_files_and_signs_per_side(self):
        self.assertEqual(arm_side.current(), "under")
        self.assertEqual(go_pose.load(), go_pose.DEFAULT)
        arm_side.store("over")
        self.assertEqual(cable_limits.load(), {})
        with self.assertRaisesRegex(x.DemoError, "calibrate"):
            go_pose.load()                           # never the pose of the other side
        with patch.object(sys, "argv", ["x", "mirror", "--arm-port", "p"]):
            self.assertEqual(lt.arguments().signs, (1, 1, -1, -1))
        with patch.object(sys, "argv", ["x", "mirror", "--arm-port", "p", "--signs", "1,1,1,1"]):
            self.assertEqual(lt.arguments().signs, (1, 1, 1, 1))
        (self.dir / "arm_side.json").write_text("{}")
        with self.assertRaises(RuntimeError):
            arm_side.current()

    def calibrate(self, keys, side="1", shoulders=(1950,)):
        bus, left = Bus(j3=2300, j4=3600), list(shoulders)
        bus.over, bases = False, iter([2380, 1500, 1950])
        answers = []

        def ask(text):
            answers.append(text)
            if "1 or 2" in text:
                return side
            if "leaning" in text:
                bus.pose[2] = left.pop(0)
            elif "turn it" in text or "middle" in text:
                bus.pose[1] = next(bases)
            return ""
        bus.capture = lambda limits, tolerance, joints: dict(bus.pose)
        keys, out = iter(keys), io.StringIO()
        with redirect_stdout(out):
            calibrate.run(bus, LIMITS, ask, lambda _: next(keys))
        return bus, out.getvalue()

    def measured(self):
        arm_model.save(json.loads(arm_model.BENCH.read_text())["values"], [], {})

    def set_pose(self, **pose):
        bus = Bus(**{**dict(j2=1950, j3=2500, j4=3500), **pose})
        bus.over = True
        keys, out = iter(["", "", "", "", "s", "q"]), io.StringIO()
        with redirect_stdout(out):
            lock_pose.run(bus, LIMITS, key=lambda _: next(keys), menu=False)
        return out.getvalue()

    def test_guided_calibration(self):
        self.measured()
        bus, text = self.calibrate([], shoulders=(2700, 1950))
        self.assertIn("other side", text)            # first try leaned the wrong way
        self.assertTrue(bus.over)
        self.assertEqual(arm_side.current(), "over")
        self.assertEqual(cable_limits.load(), {1: (1557, 2323)})
        self.assertFalse(arm_model.ArmModel.load().measured)        # the base sits anew
        self.assertIn("measure the arm model", text)
        self.assertIn("NOT saved", self.set_pose())                 # no start pose on guessed lengths
        self.measured()
        self.assertIn("NOT saved", self.set_pose(j2=1573, j3=1547, j4=3941))    # palm 41 cm out
        self.assertIn("Saved as the start pose", self.set_pose())
        self.assertEqual(go_pose.load(), {1: 1950, 2: 1950, 3: 2500, 4: 3500})
        self.assertFalse((self.dir / "start_pose.json").exists())

    def test_old_limits_and_start_pose_are_void(self):
        for name in ("cable_limits", "cable_limits-over"):
            cable_limits.PATH.with_name(f"{name}.json").write_text(
                '{"version": 1, "limits": {"1": [1521, 2384], "3": [1500, 4095]}}')
        lock_pose.save({1: 1900, 2: 1200, 3: 1600, 4: 3000}, self.dir / "start_pose-over.json")
        _, text = self.calibrate([])
        self.assertEqual(cable_limits.load(), {1: (1557, 2323)})       # not the old elbow limit either
        self.assertIn("void", text)
        with self.assertRaises(x.DemoError):
            go_pose.load()
        _, text = self.calibrate(["", "", "", "", "q"], side="2", shoulders=(1150,))    # changing back
        self.assertEqual((arm_side.current(), cable_limits.load()), ("under", {1: (1557, 2323)}))
        self.assertIn("NO START POSE SAVED", text)

    def test_nothing_moves_on_guessed_lengths(self):
        arm_side.store("over")
        bus = Bus(j2=1950, j3=2300, j4=3600)
        bus.over = True
        with self.assertRaisesRegex(x.DemoError, "not measured"):
            go_pose.go(bus, LIMITS, {1: 1950, 2: 1950, 3: 2300, 4: 3600}, {1: (1557, 2323)})
        self.assertEqual(sum(bus.torque.values()), 0)

    def test_broken_off_calibration_changes_nothing(self):
        bus = Bus()
        bus.over = False

        def ask(text):
            if "1 or 2" in text:
                return "1"
            raise KeyboardInterrupt
        with redirect_stdout(io.StringIO()), self.assertRaises(KeyboardInterrupt):
            calibrate.run(bus, LIMITS, ask)
        self.assertEqual((bus.over, arm_side.current()), (False, "under"))


class MotionTests(unittest.TestCase):
    def test_no_joint_goes_the_long_way_round(self):
        # Turned over by hand on 2026-12-23: wrist 3207, old start pose 455, 242 deg apart.
        with self.assertRaisesRegex(x.DemoError, "ID 004 wrist pitch would turn 24"):
            go_pose.refuse(go_pose.DEFAULT, LIMITS, {1: 1950, 2: 1301, 3: 1515, 4: 3207})
        go_pose.refuse(go_pose.DEFAULT, LIMITS, {1: 2003, 2: 837, 3: 950, 4: 1349})      # the run at 15:28

    def test_remounted_arm_is_not_started_before_calibration(self):
        # Base turned, still set to the old side: the old start pose lies over the top of the arm.
        with self.assertRaisesRegex(x.DemoError, "leans to the other side"):
            go_pose.refuse(go_pose.DEFAULT, LIMITS, {1: 1950, 2: 2794, 3: 1515, 4: 600}, {1: (1521, 2384)})

    def test_over_the_top_lifts_with_the_shoulder_first(self):
        low, high = {1: 0, 2: 900, 3: 2000, 4: 0}, {1: 0, 2: 1300, 3: 1500, 4: 0}
        self.assertEqual(go_pose.order(low, high, over=True), [2, 3, 4, 1])
        self.assertEqual(go_pose.order(high, low, over=True), [3, 2, 4, 1])

    def test_base_range_is_required_over_the_top(self):
        bus = Bus()
        bus.over = True
        with self.assertRaisesRegex(x.DemoError, "base range"):
            go_pose.go(bus, LIMITS, dict(go_pose.DEFAULT), {})

    def test_raising_the_forearm_unfolds_the_elbow(self):
        for signs, way in (((1, 1, 1, 1), 1), (arm_side.signs("over"), -1)):
            r = Rig(joints=(3,), range_deg=90, speed_deg=150, signs=signs).run([world(60)] * 20)
            self.assertEqual(r.c.state, "LIVE")
            before = r.c.goal[3]
            r.run([world(60 + min(i, 25)) for i in range(40)])
            self.assertGreater(way * (r.c.goal[3] - before), 150)


if __name__ == "__main__":
    unittest.main()
