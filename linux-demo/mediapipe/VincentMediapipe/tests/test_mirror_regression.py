"""12/21 bench regressions. Synthetic inputs only, no serial devices."""
import json
import unittest
from unittest.mock import Mock

from test_arm_mirror import Rig, world, hide_wrist
from arm_mirror import Fusion
from test_hand_link import HandLink, MirrorWithHand, FakePort, frame
from test_hand_roi import finder, pose
import xm430_arm_demo as x


class StallTests(unittest.TestCase):
    def test_failed_hold_readback_preserves_fault_sample(self):
        r = Rig(joints=(2,), range_deg=120, speed_deg=150).run([world()] * 18)
        r.c.home[2] = 934
        r.c.goal[2] = 906
        r.state[2] = 847
        r.c.stall[2] = (r.t - 1.1, 847, 1)
        r.bus.telemetry = {2: dict(current_ma=269, voltage_v=12, temperature_c=28)}
        r.bus.verify_hold.side_effect = x.DemoError("readback failed")
        with self.assertRaises(x.DemoError):
            r.run([world()])
        row = json.loads(r.lines[-1])
        self.assertEqual(row["telemetry"]["2"]["current_ma"], 269)
        self.assertEqual(row["fault"]["proposed_high"], 825)
        self.assertEqual(row["tracking"], "STOPPED")
        self.assertEqual(row["stall_check_t"], r.t)

    def test_conflict_stops_before_next_target_and_hand_send(self):
        r = Rig(joints=(2,), range_deg=120, speed_deg=150).run([world()] * 18)
        r.c.home[2] = 934
        r.c.goal[2] = 906
        r.state[2] = 847
        r.c.stall[2] = (r.t - 1.1, 847, 1)
        r.bus.send_pose.reset_mock()
        port = FakePort()
        live = MirrorWithHand(r.c, HandLink(port))
        live.frame(dict(world(), **frame(101)), -1, r.t, r.t)
        self.assertEqual(live.tracking, "STOPPED")
        self.assertEqual(port.written, [])
        r.bus.send_pose.assert_called_once_with(r.state)
        r.bus.verify_hold.assert_called_once_with(r.state)
        self.assertIsNone(json.loads(r.lines[-1])["target"])

    def test_second_upward_stall_near_board_stops_and_latches(self):
        for top, bottom in [(928, 847), (917, 848)]:
            with self.subTest(position=bottom):
                r = Rig(joints=(2,), range_deg=120, speed_deg=150)
                c = r.c
                r.run([world()] * 15)
                c.home[2] = 934
                for measured, target in [(top, top + 70), (bottom, top - 22)]:
                    c.goal[2] = target
                    r.state[2] = measured
                    c.present = dict(r.state)
                    c._check_stall(r.t)
                    r.t += 1.1
                    c._check_stall(r.t)
                    r.t += .1
                self.assertEqual(c.state, "STOPPED")
                self.assertEqual(c.goal[2], bottom)
                self.assertEqual((c.floor[2], c.ceiling[2]), (850, top - 22))
                self.assertEqual(c.fault["proposed_high"], bottom - 22)
                r.bus.send_pose.reset_mock()
                for key in "gRGS":
                    c.frame(world(), ord(key), r.t, r.t)
                    r.t += .1
                self.assertEqual(c.state, "STOPPED")
                r.bus.send_pose.assert_not_called()
                self.assertEqual(json.loads(r.lines[-1])["fault"]["motor"], 2)

    def test_range_exhaustion_on_lower_obstacle(self):
        r = Rig(joints=(3,), range_deg=5, speed_deg=150)
        r.run([world()] * 16)
        r.state[3] = 2090
        r.c.present = dict(r.state)
        r.c.goal[3] = 2000
        r.c._check_stall(1)
        r.c._check_stall(2.1)
        self.assertEqual(r.c.state, "STOPPED")
        self.assertEqual(r.c.goal[3], 2090)


class HandTests(unittest.TestCase):
    def test_partial_shoulders_still_allow_finger_motion(self):
        r = Rig(joints=(2, 3)).run([world()] * 16)
        port = FakePort()
        live = MirrorWithHand(r.c, HandLink(port))
        live.frame(dict(hide_wrist(world()), **frame(1)), -1, r.t, r.t)
        self.assertEqual(live.tracking, "PARTIAL")
        self.assertEqual(len(port.written), 1)

    def test_loss_and_duplicate_suspend_hand(self):
        r = Rig(joints=(2, 3))
        port = FakePort()
        live = MirrorWithHand(r.c, HandLink(port))
        r.run([world()] * 15)
        for i, (arm, number) in enumerate([(world(), 21), ({}, 22), (world(), 22), (world(), 23)]):
            live.frame(dict(arm, **frame(i), depth={"color_frame_number": number}), -1, r.t, r.t)
            r.t += .1
        self.assertEqual(len(port.written), 2)
        self.assertEqual(json.loads(r.lines[-2])["tracking"], "HOLD")

    def test_wrist_median_and_clear_on_pause_or_missing(self):
        link = HandLink(FakePort(), wrist_cal=dict(palm=0, back=180, neutral=90))
        for i, deg in enumerate([90, 90, 165]):
            link.update(frame(i, twist_deg=deg), i * .1)
        self.assertEqual(link.wrist_value, 90)
        link.update(frame(3, twist_deg=30), .3, paused=True)
        link.update(frame(4, twist_deg=0), .4)
        self.assertEqual(link.wrist_value, 84)
        link.update(frame(5), .5)
        link.update(frame(6, twist_deg=180), .6)
        self.assertEqual(link.wrist_value, 90)

    def test_full_scan_seeds_next_crop(self):
        f = finder(lambda n: False, lambda n: True)
        from test_hand_roi import Finder
        result = f.find(Finder.image, pose(), 1, mp_full=object())
        self.assertIs(f.last_hand, result.hand_landmarks[0])

    def test_pose_corrects_a_drifting_crop(self):
        from test_hand_roi import Finder
        from types import SimpleNamespace
        f = finder(lambda n: True, lambda n: True)
        f.last_hand = [SimpleNamespace(x=.56, y=.5)] * 21
        result = f.find(Finder.image, pose(), 1, mp_full=object())
        self.assertEqual(f.source, "full")
        self.assertAlmostEqual(f.last_hand[0].x, .5)


class TelemetryTests(unittest.TestCase):
    def test_failed_goal_readback_raises_without_moving(self):
        bus = x.ArmBus.__new__(x.ArmBus)
        bus.read = Mock(return_value=906)
        with self.assertRaises(x.DemoError):
            bus.verify_hold({2: 847})

    def test_combined_read_has_signed_current_voltage_temperature_and_position(self):
        bus = x.ArmBus.__new__(x.ArmBus)
        bus.port, bus.packet = Mock(), Mock()
        sync = Mock()
        bus.sdk = Mock(COMM_SUCCESS=0, GroupSyncRead=Mock(return_value=sync))
        bus.read = Mock(return_value=0)
        sync.txRxPacket.return_value = 0
        sync.getData.side_effect = lambda m, a, n: {126: 65534, 132: 980, 144: 119, 146: 35}[a]
        self.assertEqual(bus.fast_positions()[2], 980)
        bus.sdk.GroupSyncRead.assert_called_once_with(bus.port, bus.packet, 126, 21)
        self.assertEqual(bus.telemetry[2], dict(current_ma=-5.38, voltage_v=11.9, temperature_c=35))
        sync.isAvailable.return_value = False
        with self.assertRaises(x.DemoError):
            bus.fast_positions()
        self.assertIsNone(bus.telemetry)


class ConsensusTests(unittest.TestCase):
    def test_consensus_needs_continuity_and_current_depth_evidence(self):
        for checked, expected in [(None, "world"), (70, "world"), (92, "depth_consensus")]:
            f = Fusion()
            f({"elbow": 73.26}, {"elbow": 90.64})
            angles, src = f({"elbow": 84.69}, {"elbow": 91.22}, checked_depth=checked)
            self.assertEqual(src["elbow"], expected)
            if checked == 92:
                self.assertEqual(angles["elbow"], 91.22)
            f(None, {})
            _, src = f({"elbow": 84.69}, {"elbow": 91.22}, checked_depth=92)
            self.assertNotEqual(src["elbow"], "depth_consensus")

    def test_consensus_does_not_bias_next_skeleton_fallback(self):
        old, new = Fusion(), Fusion()
        for f in (old, new):
            f({"elbow": 73.26}, {"elbow": 90.64})
        old({"elbow": 84.69}, {"elbow": 91.22})
        new({"elbow": 84.69}, {"elbow": 91.22}, checked_depth=92)
        self.assertEqual(old({"elbow": 55}, {}), new({"elbow": 55}, {}))
