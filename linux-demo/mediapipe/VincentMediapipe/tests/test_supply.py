"""Low supply voltage, shoulder push while moving, and motor error codes (run 12-22 19:35)."""
import json
import unittest
from unittest.mock import Mock

from test_arm_mirror import Rig, world
import xm430_arm_demo as x


def rig(volts=12.0):
    r = Rig(joints=(1, 2, 3, 4), range_deg=120, speed_deg=150)
    r.volts = volts
    r.bus.fast_positions.side_effect = lambda: (setattr(r.bus, "telemetry", {
        m: dict(current_ma=100, voltage_v=r.volts, temperature_c=30) for m in r.state}), dict(r.state))[1]
    return r.run([world(60)] * 18)


class SupplyTests(unittest.TestCase):
    def test_one_shallow_dip_does_not_pause(self):
        r = rig()
        r.volts = 9.7
        r.run([world(60)])
        r.volts = 11.5
        r.run([world(60)])
        self.assertIsNone(r.c.volt_hold)
        self.assertEqual(r.c.tracking, "LIVE")

    def test_pause_and_slow_return(self):
        r = rig()
        r.volts = 9.0
        r.run([world(60)])
        self.assertEqual((r.c.state, r.c.tracking), ("LIVE", "HOLD"))
        self.assertIn("9.0 V", r.c.view_issue)
        goal = dict(r.c.goal)
        r.volts = 11.5
        r.run([world(90)] * 8)                     # 0.56 s: still resting
        self.assertEqual(r.c.goal, goal)
        r.run([world(90)] * 12)
        self.assertEqual(r.c.tracking, "PARTIAL")  # moving again (this pose has no wrist angle)
        self.assertIn("elbow", r.c.catching_up)
        self.assertNotEqual(r.c.goal[3], goal[3])
        self.assertTrue(json.loads(r.lines[-14])["supply_hold"])

    def test_supply_that_stays_low_stops(self):
        r = rig()
        r.volts = 9.6
        r.run([world(60)] * 90)
        self.assertEqual(r.c.state, "STOPPED")
        self.assertIn("supply voltage low", r.c.reason)
        r.volts = 11.8
        r.run([world(60)] * 40, key_at=0)          # charged: G resumes
        self.assertEqual(r.c.state, "LIVE")

    def test_g_does_not_resume_on_a_low_supply(self):
        r = rig()
        r.volts = 9.6
        r.run([world(60)] * 90)
        r.volts = 10.2
        r.run([world(60)] * 40, key_at=0)
        self.assertEqual(r.c.state, "WAIT")
        r.volts = 11.8
        r.run([world(60)] * 40)
        self.assertEqual(r.c.state, "LIVE")

    def test_lost_stop_write_is_repeated_until_verified(self):
        r = rig()
        r.bus.verify_hold.side_effect = [x.DemoError("lost"), None]
        r.c.volt_holds = [r.t, r.t]
        r.volts = 9.0
        r.bus.send_pose.reset_mock()
        r.run([world(60)])
        self.assertEqual((r.c.state, r.bus.send_pose.call_count), ("STOPPED", 2))
        r = rig()
        r.bus.verify_hold.side_effect = x.DemoError("lost")
        r.c.volt_holds = [r.t, r.t]
        r.volts = 9.0
        with self.assertRaises(x.DemoError):
            r.run([world(60)])

    def test_third_pause_in_a_row_stops(self):
        r = rig()
        for _ in range(3):
            self.assertEqual(r.c.state, "LIVE")
            r.volts = 9.0
            r.run([world(60)])
            r.volts = 11.8
            r.run([world(60)] * 20)
        self.assertEqual(r.c.state, "STOPPED")

    def test_sagging_arm_is_not_walked_down_while_paused(self):
        r = rig()
        r.volts, r.c.goal[2], r.state[2] = 9.0, 1100, 1000
        sent = r.bus.send_pose
        sent.side_effect = lambda pose: r.state.update({2: pose[2] - 50})   # needs 50 counts of lag
        r.run([world(60)] * 30)
        self.assertEqual(r.c.goal[2], 1034)

    def test_low_voltage_slows_down(self):
        steps = []
        for volts in (12.0, 10.0):
            r = rig(volts)
            before = r.c.goal[3]
            r.run([world(100)] * 5)
            steps.append(abs(r.c.goal[3] - before))
        self.assertLess(steps[1], .75 * steps[0])   # the angle filter limits both
        self.assertGreater(steps[1], 0)

    def test_moving_shoulder_push_is_limited(self):
        r = rig()
        r.bus.send_pose.side_effect = lambda pose: r.state.update(
            {m: v if m != 2 else r.state[2] + 20 for m, v in pose.items()})  # rises, but slowly
        sent = r.bus.send_pose
        sent.reset_mock()
        r.run([world(60, raise_deg=min(60, 5 * i)) for i in range(25)])
        where = 2048
        for call in sent.call_args_list:
            self.assertLessEqual(call.args[0][2] - where, 68)
            where += 20


class ErrorCodeTests(unittest.TestCase):
    def bus(self, code, torque=1):
        bus = x.ArmBus.__new__(x.ArmBus)
        bus.port, bus.sdk = Mock(), Mock(COMM_SUCCESS=0)
        alert = x.ALERT if code else 0
        table = {x.HARDWARE_ERROR: code, x.TORQUE_ENABLE: torque}
        bus.packet = Mock(read1ByteTxRx=lambda p, m, a: (table[a], 0, alert),
                          read4ByteTxRx=lambda p, m, a: (900, 0, alert),
                          getRxPacketError=lambda e: f"error {e}")
        return bus

    def test_code_is_named(self):
        with self.assertRaisesRegex(x.DemoError, "0x01 .input voltage"):
            self.bus(0x01).check_hardware(1)
        with self.assertRaisesRegex(x.DemoError, "input voltage, overload"):
            self.bus(0x21).check_hardware(1)
        self.bus(0).check_hardware(1)

    def test_hold_is_verified_during_an_error(self):
        self.bus(0x01).verify_hold({1: 900})
        with self.assertRaises(x.DemoError):
            self.bus(0x01).verify_hold({1: 901})
        self.assertEqual(self.bus(0x20, torque=0).health()[1], dict(error=0x20, torque=0))

    def test_real_packet_errors_still_raise(self):
        bus = self.bus(0)
        bus.packet.read1ByteTxRx = lambda p, m, a: (0, 0, 0x03)
        with self.assertRaises(x.DemoError):
            bus.read_any(1, x.HARDWARE_ERROR)


if __name__ == "__main__":
    unittest.main()
