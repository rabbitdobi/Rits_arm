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
        r.c.goal[2] = 850       # the lowest allowed goal, and the shoulder is stuck far below it
        r.state[2] = 760
        r.c.stall[2] = (r.t - 1.1, 760, 1)
        r.bus.telemetry = {2: dict(current_ma=269, voltage_v=12, temperature_c=28)}
        r.bus.verify_hold.side_effect = x.DemoError("readback failed")
        with self.assertRaises(x.DemoError):
            r.run([world()])
        row = json.loads(r.lines[-1])
        self.assertEqual(row["telemetry"]["2"]["current_ma"], 269)
        self.assertEqual(row["fault"]["proposed_high"], 828)
        self.assertEqual(row["tracking"], "STOPPED")
        self.assertEqual(row["stall_check_t"], r.t)

    def test_conflict_stops_before_next_target_and_hand_send(self):
        r = Rig(joints=(2,), range_deg=120, speed_deg=150).run([world()] * 18)
        r.c.home[2] = 934
        r.c.goal[2] = 850       # the lowest allowed goal, and the shoulder is stuck far below it
        r.state[2] = 760
        r.c.stall[2] = (r.t - 1.1, 760, 1)
        r.bus.send_pose.reset_mock()
        port = FakePort()
        live = MirrorWithHand(r.c, HandLink(port))
        live.frame(dict(world(), **frame(101)), -1, r.t, r.t)
        self.assertEqual(live.tracking, "STOPPED")
        self.assertEqual(port.written, [])
        r.bus.send_pose.assert_called_once_with(r.state)
        r.bus.verify_hold.assert_called_once_with(r.state)
        self.assertIsNone(json.loads(r.lines[-1])["target"])

    def shoulder(self, goal, present, ma=580):
        """LIVE rig whose shoulder is stuck at `present` while the operator asks for `goal`."""
        r = Rig(joints=(2,), range_deg=120, speed_deg=150).run([world()] * 18)
        c = r.c
        self.assertEqual(c.state, "LIVE")
        r.state[2], c.goal[2], c.home[2], c.start[2] = present, goal, 1051, goal
        r.bus.send_pose.side_effect = lambda pose: r.state.update({k: v for k, v in pose.items() if k != 2})
        r.bus.telemetry = {2: dict(current_ma=ma, voltage_v=11.5, temperature_c=30)}
        return r

    def test_heavy_shoulder_is_not_an_obstacle(self):
        # 12-22 19:07 run: lag 56 lowered the ceiling to 877, then lag 35 latched a stop.
        for goal, present in ((955, 899), (877, 842), (906, 847)):
            with self.subTest(present=present):
                r = self.shoulder(goal, present)
                r.run([world()] * 60)
                self.assertEqual((r.c.state, r.c.goal[2]), ("LIVE", goal))
                self.assertEqual((r.c.blocked, r.c.fault, r.c.lift), ({}, None, None))
                self.assertGreater(r.c.ceiling[2], 4095)

    def test_large_upward_lag_is_capped_and_released(self):
        r = self.shoulder(1100, 900)
        r.run([world()] * 12)
        self.assertEqual(r.c.lift, dict(at=900, cap=968))
        self.assertEqual(r.c.goal[2], 968)       # no more push than this
        r.run([world()] * 30)
        self.assertEqual((r.c.state, r.c.goal[2]), ("LIVE", 968))
        self.assertEqual(json.loads(r.lines[-1])["lift"]["cap"], 968)
        r.c.start[2] = 890                       # the operator lowers the arm: free again
        r.run([world()] * 5)
        self.assertIsNone(r.c.lift)
        r.c.start[2] = 940                       # and may go up again
        r.run([world()] * 5)
        self.assertEqual(r.c.goal[2], 940)

    def test_cap_ends_when_the_shoulder_gets_higher(self):
        r = self.shoulder(1100, 900)
        r.run([world()] * 12)
        r.state[2] = 930                         # e.g. the elbow folded in
        r.run([world()] * 3)
        self.assertIsNone(r.c.lift)
        self.assertGreater(r.c.goal[2], 968)

    def test_long_strain_eases_off(self):
        for ma in (900, None):
            with self.subTest(ma=ma):
                r = self.shoulder(955, 899, ma)
                if ma is None:
                    r.bus.telemetry = None
                r.run([world()] * 60)            # 4.2 s: a hard lift may take this long
                self.assertEqual(r.c.goal[2], 955)
                r.run([world()] * 20)
                self.assertEqual((r.c.state, r.c.goal[2]), ("LIVE", 899 + 34))

    def carry(self, load_ma, seconds, goal=1300, present=1100):
        """The shoulder carries a load: it sinks at up to 150 counts/s until its push matches it."""
        r = self.shoulder(goal, present)
        push = lambda: 12 * max(0, r.c.goal[2] - r.state[2]) + 80
        def read():
            miss = load_ma(r.state[2]) - push()
            r.state[2] -= max(-10, min(10, round(miss / 12)))
            r.bus.telemetry = {2: dict(current_ma=push(), voltage_v=11.5, temperature_c=30)}
            return dict(r.state)
        r.bus.fast_positions.side_effect = read
        rows = []
        for _ in range(int(seconds / .07)):
            r.run([world()])
            rows.append((r.t, r.state[2], push(), r.c.tired))
        return r, rows

    def test_steady_overload_sinks_in_steps_instead_of_tripping(self):
        # 14:45 run: 920 mA at full push for 8 s and more, never eased off.
        r, rows = self.carry(lambda pos: min(900, 400 + 4 * max(0, pos - 900)), 60)
        self.assertEqual((r.c.state, r.c.fault), ("LIVE", None))
        hard = longest = 0
        for _, _, ma, _ in rows:
            hard = hard + .07 if ma > 700 else 0
            longest = max(longest, hard)
        self.assertLess(longest, 7)
        self.assertLess(r.state[2], 960)                    # came down to where it can hold
        falls = [a[1] - b[1] for a, b in zip(rows, rows[14:])]
        self.assertLess(max(falls), 90)                     # under 8 deg in one second
        self.assertTrue(any(row[3] for row in rows))
        self.assertFalse(rows[-1][3])                       # and rested in the end

    def test_normal_load_is_never_tired(self):
        r, rows = self.carry(lambda pos: 600, 60)
        self.assertFalse(any(row[3] for row in rows))
        self.assertIsNone(r.c.fault)

    def test_interrupted_strain_adds_up(self):
        r = self.shoulder(955, 899, 900)
        for i in range(60):                                  # 4 s hard, 1 s light: never 5 s in a row
            r.bus.telemetry = {2: dict(current_ma=900 if i % 5 else 300, voltage_v=11.5, temperature_c=30)}
            r.run([world()] * 14)
            if r.c.tired:
                break
        self.assertTrue(r.c.tired)
        self.assertLess(r.t, 45)
        r.bus.telemetry = {2: dict(current_ma=300, voltage_v=11.5, temperature_c=30)}
        r.run([world()] * 200)
        self.assertFalse(r.c.tired)

    def test_waiting_with_a_loaded_shoulder_gives_way_too(self):
        r, _ = self.carry(lambda pos: min(900, 400 + 4 * max(0, pos - 900)), 1)
        r.run([{}] * 600)                                    # out of view for 42 s
        self.assertEqual((r.c.state, r.c.fault), ("WAIT", None))
        self.assertLess(r.state[2], 960)
        self.assertFalse(r.c.tired)

    def test_tired_narrows_an_old_wide_cap(self):
        r = self.shoulder(1100, 1000, 480)
        r.c.goal[2], r.c.lift = 1040, dict(at=1000, cap=1068)
        r.c.effort, r.c.tired = (r.t, 800.0 ** 2), True
        r.run([world()] * 5)
        self.assertTrue(r.c.tired)
        self.assertLessEqual(r.c.goal[2], 1034)

    def test_easing_off_stops_at_the_lowest_goal(self):
        r = self.shoulder(900, 850, 600)
        r.c.floor[2] = 900
        r.c.effort, r.c.tired = (r.t, 800.0 ** 2), True
        r.run([world()] * 40)
        self.assertEqual((r.c.state, r.c.fault, r.c.goal[2]), ("LIVE", None, 900))

    def test_lost_frame_keeps_a_tired_shoulder_supported(self):
        r = self.shoulder(1051, 990, 700)
        r.c.effort, r.c.tired = (r.t, 800.0 ** 2), True
        r.run([{}])
        self.assertEqual(r.c.goal[2], 990 + 34)

    def test_unseen_time_is_not_rest(self):
        r = self.shoulder(955, 940, 300)
        r.c.effort, r.c.tired = (r.t - 25, 850.0 ** 2), True
        r.run([world()])
        self.assertTrue(r.c.tired)

    def test_lost_ease_off_is_sent_again(self):
        r = self.shoulder(955, 899, 900)
        r.run([world()] * 80)
        r.bus.send_pose.reset_mock()
        r.run([world()] * 80)                    # still pushing hard: the write never arrived
        r.bus.send_pose.assert_called()
        self.assertEqual(r.c.goal[2], 933)

    def test_cap_survives_a_pause_and_lost_cap_is_resent(self):
        r = self.shoulder(1100, 900, 650)
        r.run([world()] * 12)
        r.bus.send_pose.reset_mock()
        r.run([world()] * 20)                    # 1.4 s at the cap
        self.assertGreaterEqual(r.bus.send_pose.call_count, 2)
        r.run([{}] * 20)                         # out of view: WAIT
        self.assertEqual(r.c.state, "WAIT")
        r.bus.send_pose.reset_mock()
        r.run([world()] * 40)
        self.assertEqual(r.c.state, "LIVE")
        self.assertLessEqual(max(x.args[0][2] for x in r.bus.send_pose.call_args_list), 968)

    def test_board_contact_still_backs_off(self):
        r = self.shoulder(860, 930)              # pushing down against something at 930
        r.c.start[2] = 860
        r.run([world()] * 20)
        self.assertEqual(r.c.blocked, {2: 930})
        self.assertEqual(r.c.floor[2], 952)

    def test_stuck_below_the_board_line_latches(self):
        r = self.shoulder(850, 760)
        r.run([world()] * 12)
        self.assertEqual((r.c.state, r.c.fault["motor"]), ("STOPPED", 2))
        for key in "gRGS":
            r.c.frame(world(), ord(key), r.t, r.t)
        self.assertEqual(r.c.state, "STOPPED")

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
        link = HandLink(FakePort(), steady=False, wrist_cal=dict(palm=0, back=180, neutral=90))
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
        bus.read_any = Mock(return_value=906)
        with self.assertRaises(x.DemoError):
            bus.verify_hold({2: 847})

    def test_combined_read_has_signed_current_voltage_temperature_and_position(self):
        bus = x.ArmBus.__new__(x.ArmBus)
        bus.port, bus.packet = Mock(), Mock()
        sync = Mock()
        bus.sdk = Mock(COMM_SUCCESS=0, GroupSyncRead=Mock(return_value=sync))
        bus.read_any = Mock(return_value=0)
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
