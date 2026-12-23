import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from test_arm_mirror import Rig, world
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cable_limits as cl
import linux_teleop as lt
from xm430_arm_demo import ArmBus, DemoError

FULL = {m: (0, 4095) for m in (1, 2, 3, 4)}


class FakeBus:
    def __init__(self, readings):
        self.readings = iter(readings)

    def capture(self, limits, tolerance, joints):
        return dict.fromkeys(FULL, next(self.readings))


class CableLimitTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "calibration" / "cable_limits.json"

    def measure(self, readings, joints=(1,)):
        with patch("builtins.print"):
            return cl.measure(FakeBus(readings), FULL, joints, self.path, ask=lambda _: "")

    def test_measure_save_and_load(self):
        self.measure([2600, 1500, 2000])
        self.assertEqual(cl.load(self.path), {1: (1557, 2543)})   # 5 deg inside both ends
        self.measure([900, 1800, 1300], joints=(3,))              # joint 1 is kept
        self.assertEqual(cl.load(self.path), {1: (1557, 2543), 3: (957, 1743)})

    def test_loose_wrist_does_not_stop_a_base_measurement(self):
        bus = ArmBus.__new__(ArmBus)                               # bench 2026-12-23: ID 004 read -64
        poses = [{1: b, 2: 837, 3: 1048, 4: w} for b, w in
                 ((1492, 23), (1492, 60), (2600, -64), (2600, -120), (2000, -64), (2000, -64))]
        with patch.object(bus, "read", return_value=0), patch("time.sleep"), \
                patch.object(bus, "positions", side_effect=poses), patch("builtins.print") as out:
            cl.measure(bus, FULL, (1,), self.path, ask=lambda _: "")
        self.assertEqual(cl.load(self.path), {1: (1549, 2543)})
        self.assertIn("ID 004", str(out.call_args_list[-1]))
        for pose in ({1: -5, 2: 9, 3: 9, 4: 9}, {1: 9, 2: 9, 3: 9, 4: -64}):
            joints = (1,) if pose[1] < 0 else None                 # the measured one; or all, as before a run
            with patch.object(bus, "read", return_value=0), patch("time.sleep"), \
                    patch.object(bus, "positions", return_value=pose), self.assertRaises(DemoError):
                bus.capture(FULL, **({"joints": joints} if joints else {}))

    def test_bad_measurements_save_nothing(self):
        for readings in ([2000, 2050], [3900, 300, 4050]):        # a slip; across 0/4095
            with self.subTest(readings=readings), self.assertRaises(DemoError):
                self.measure(readings)
        self.assertFalse(self.path.exists())

    def test_damaged_file_stops_the_run(self):
        self.path.parent.mkdir(parents=True)
        for text in ("{", "[]", '{"version": 1, "limits": {"1": [2000, 100]}}', '{"version": 1, "limits": {"1": [5]}}'):
            self.path.write_text(text)
            with self.subTest(text=text), self.assertRaises(DemoError):
                cl.load(self.path)

    def test_limits_only_tighten(self):
        self.assertEqual(cl.tighten({1: (1000, 3000), 2: (0, 4095)}, {1: (500, 2500)}), {1: (1000, 2500), 2: (0, 4095)})

    def test_only_the_base_needs_a_measurement(self):
        self.assertEqual(cl.default_ranges({1: (0, 9)}), (120, 120, 120, 120))
        self.assertEqual(cl.default_ranges({}), (45, 120, 120, 120))
        with patch.object(sys, "argv", ["x", "cable-limits", "--arm-port", "p"]):
            self.assertEqual(lt.arguments().joints, (1,))

    def test_start_outside_is_refused(self):
        cl.check_start({1: 2000}, {1: (1500, 2500)}, {1: 0})
        for value, way in ((1400, "up"), (2600, "down")):
            with self.assertRaisesRegex(DemoError, f"goes {way}"):
                cl.check_start({1: value}, {1: (1500, 2500)}, {1: 0})

    def test_start_keeps_room_for_hand_drift(self):
        with self.assertRaises(DemoError):
            cl.check_start({1: 1510}, {1: (1500, 2500)}, {1: 0}, inside=25)
        cl.check_start({1: 5}, {1: (0, 4095)}, {}, inside=25)          # unmeasured: as before

    def test_full_measurement_replaces_a_damaged_file(self):
        self.path.parent.mkdir(parents=True)
        self.path.write_text("{")
        with self.assertRaises(DemoError):
            self.measure([2600, 1500, 2000])
        self.measure([2600, 1500, 2000] * 4, joints=(1, 2, 3, 4))
        self.assertEqual(len(cl.load(self.path)), 4)

    def test_unmeasured_joints_keep_a_range_in_absolute_mode(self):
        out = cl.fallback(FULL, {1: (0, 9)}, dict.fromkeys(FULL, 2000), (120, 45, 45, 45))
        self.assertEqual((out[1], out[3]), ((0, 4095), (1488, 2512)))

    def test_sagging_motor_does_not_pull_the_goal_past_the_limit(self):
        r = Rig(joints=(2,), range_deg=120, speed_deg=5)
        r.c.limits = dict(FULL)
        r.c.limits[2] = (2048, 3000)
        r.run([world()] * 18)
        self.assertEqual(r.c.state, "LIVE")
        r.bus.send_pose.side_effect = lambda pose: None
        r.state[2] = 2018
        r.run([world(raise_deg=-20)] * 6)
        for call in r.bus.send_pose.call_args_list:
            self.assertGreaterEqual(call.args[0][2], 2048)

    def test_mirroring_never_commands_past_the_limit(self):
        r = Rig(joints=(1, 2, 3, 4), range_deg=120, speed_deg=150)
        limits = {m: (1960, 2140) for m in FULL}
        r.c.limits = limits
        r.run([world(60)] * 18)
        self.assertEqual(r.c.state, "LIVE")
        r.run([world(elbow_deg=60 + min(i, 60), raise_deg=-min(i, 50), yaw_deg=min(i, 70)) for i in range(90)])
        r.run([world(elbow_deg=max(5, 120 - i), raise_deg=min(i - 50, 40), yaw_deg=70 - i) for i in range(120)])
        sent = [c.args[0] for c in r.bus.send_pose.call_args_list]
        for m in FULL:
            self.assertGreaterEqual(min(p[m] for p in sent), 1960)
            self.assertLessEqual(max(p[m] for p in sent), 2140)
        self.assertTrue(any(p[3] in (1960, 2140) for p in sent))  # the limit was really reached

    def test_arguments(self):
        with patch.object(sys, "argv", ["x", "cable-limits", "--arm-port", "p", "--joints", "1,3"]):
            self.assertEqual(lt.arguments().joints, (1, 3))
        with patch.object(sys, "argv", ["x", "mirror", "--arm-port", "p"]):
            self.assertIsNone(lt.arguments().range_deg)           # chosen per joint after loading
        with patch.object(sys, "argv", ["x", "mirror", "--arm-port", "p", "--range-deg", "30"]):
            self.assertEqual(lt.arguments().range_deg, (30,) * 4)


if __name__ == "__main__":
    unittest.main()
