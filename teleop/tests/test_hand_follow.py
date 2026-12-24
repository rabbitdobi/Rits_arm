"""The robot's palm copies the path of the operator's hand (arm over the top)."""
import json
import math
import random
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import arm_side
import linux_teleop
from arm_mirror import MirrorControl
from arm_model import BENCH, CLEAR, GOOD_START, REACH, TURN, ArmModel
from hand_follow import HandFollow, hand_at, tilt
from test_arm_mirror import IdentityElbow, Rig, hide_wrist, world

START = {1: 1450, **GOOD_START}
POSE = dict(elbow_deg=70, raise_deg=-40)          # upper arm down in front, forearm a little up


def model():
    m = ArmModel(**json.loads(BENCH.read_text())["values"], measured=True)
    m.set_hand([180] * 5, 90)
    return m


def palm(pose):
    out, up = model().points(pose)["palm"]
    turn = (pose[1] - START[1]) * TURN
    return out * math.cos(turn), out * math.sin(turn), up


def moved_to(away=0.0, side=0.0, up=0.0):
    """Operator frame with the hand moved by this much (metres) from POSE."""
    x, y, z = hand_at(0, 0, 0)[0], 0, 0
    reach0 = world(**POSE)["human_arm"]["world_points"]
    s, w = reach0["Right_Shoulder"], reach0["Right_Wrist"]
    x, y, z = -(w["z"] - s["z"]) + away, (w["x"] - s["x"]) + side, -(w["y"] - s["y"]) + up
    flat, length = math.hypot(x, y), math.dist((0, 0, 0), (x, y, z))
    bend = math.degrees(math.acos((length ** 2 - .28 ** 2 - .25 ** 2) / (2 * .28 * .25)))
    line = math.degrees(math.atan2(z, flat))
    inner = math.degrees(math.atan2(.25 * math.sin(math.radians(bend)), .28 + .25 * math.cos(math.radians(bend))))
    return world(elbow_deg=bend, raise_deg=line - inner, yaw_deg=math.degrees(math.atan2(y, x)))


class GeometryTests(unittest.TestCase):
    def test_joints_for_a_palm_place_and_back(self):
        m, rng = model(), random.Random(1)
        n = 0
        while n < 300:
            pose = {1: 0, 2: rng.randint(1000, 2200), 3: rng.randint(1100, 2850), 4: rng.randint(2000, 4050)}
            q = m.points(pose)["palm"]
            again = m.pose_for(*q, m.pitch(pose))
            self.assertIsNotNone(again)
            for name in ("wrist", "palm", "tips"):
                self.assertLess(math.dist(m.points({1: 0, **again})[name], m.points(pose)[name]), .002)
            n += 1

    def test_any_wish_gives_an_allowed_level_pose_without_jumps(self):
        for fingers, turn in (([180] * 5, 90), ([0] * 5, 0), ([60] * 5, 45)):
            m = model()
            m.set_hand(fingers, turn)
            follow, last = HandFollow(m), None
            for i in range(721):
                a = math.radians(i / 2)
                out, up = .29 + .25 * math.cos(a), .16 + .25 * math.sin(a)
                pose = follow.reachable(out, up, m.pitch(START))
                self.assertIsNotNone(pose)
                self.assertEqual(m.blocked({1: 0, **pose}), [])
                self.assertAlmostEqual(m.pitch(pose), m.pitch(START) + tilt(m.points({1: 0, **pose})["palm"][1]), delta=.006)
                if last:
                    self.assertLess(max(abs(pose[j] - last[j]) for j in pose), 80, (i, pose, last))
                last = pose


class FollowRig(IdentityElbow):
    def rig(self, delay=0):
        r = Rig(joints=(1, 2, 3, 4))
        r.state.update(START)
        r.m = model()
        r.c = MirrorControl(r.bus, {m: (0, 4095) for m in START}, (1, 2, 3, 4), arm_side.signs("over"),
                            range_deg=120, speed_deg=150, goal=dict(START), clock=lambda: r.t, log=r.lines.append,
                            model=r.m, follow_hand=.6, base_band_deg=2)
        r.run([world(**POSE)] * 25)
        self.assertEqual(r.c.state, "LIVE", r.c.view_issue)
        return r


class FollowTests(FollowRig):
    def test_a_still_hand_leaves_the_arm_at_the_start_pose(self):
        r = self.rig()
        for m in START:
            self.assertAlmostEqual(r.state[m], START[m], delta=3)

    def test_each_direction_goes_the_same_way(self):
        start = palm(START)
        for name, move, want in (("up", dict(up=.08), (0, 0, .048)), ("down", dict(up=-.08), (0, 0, -.048)),
                                 ("away", dict(away=.05), (.03, 0, 0)), ("nearer", dict(away=-.05), (-.03, 0, 0)),
                                 ("side", dict(side=.10), (0, .06, 0)), ("other side", dict(side=-.10), (0, -.06, 0))):
            with self.subTest(name):
                r = self.rig()
                r.run([moved_to(**{k: v * i / 12 for k, v in move.items()}) for i in range(13)]
                      + [moved_to(**move)] * 40, dt=.05)
                now = palm(r.state)
                for got, begin, d in zip(now, start, want):
                    self.assertAlmostEqual(got - begin, d, delta=.008)
                self.assertAlmostEqual(model().pitch(r.state), model().pitch(START) + tilt(now[2]), delta=.02)

    def test_going_far_slides_along_the_limits(self):
        r, seen = self.rig(), set()
        for i in range(60):
            r.run([moved_to(up=-.004 * min(i, 35), away=.002 * min(i, 30))], dt=.05)
            seen |= set(r.c.edge)
            self.assertGreaterEqual(r.m.height(r.state), CLEAR - .003)
            self.assertLessEqual(r.m.points(r.state)["palm"][0], REACH + .003)
        self.assertTrue(seen & {"table", "reach"}, seen)
        self.assertLess(r.m.height(r.state), CLEAR + .015)

    def test_turning_back_at_a_limit_works_at_once(self):
        r = self.rig()
        r.run([moved_to(up=-.006 * min(i, 35)) for i in range(60)], dt=.05)      # 21 cm down: far too low
        low = palm(r.state)[2]
        r.run([moved_to(up=-.21 + .005 * i) for i in range(11)] + [moved_to(up=-.16)] * 10, dt=.05)
        self.assertAlmostEqual(palm(r.state)[2] - low, .03, delta=.01)           # 5 cm up again

    def test_limits_near_and_far_do_not_cost_height(self):
        # 2026-12-24: each frame at such a limit took 2 mm of height, 7-11 cm in a run.
        r = self.rig()
        r.run([moved_to(up=.01 * min(i, 12)) for i in range(40)], dt=.05)
        high, seen = palm(r.state)[2], set()
        for i in range(241):
            r.run([moved_to(up=.12, away=.09 * math.sin(i * math.pi / 20))], dt=.05)
            seen |= set(r.c.edge)
        r.run([moved_to(up=.12)] * 20, dt=.05)
        self.assertIn("reach", seen)
        self.assertGreater(palm(r.state)[2], high - .015)

    def test_a_short_wrong_reading_shifts_the_arm_little(self):
        r = self.rig()
        r.run([moved_to(up=-.21)] * 5 + [moved_to()] * 40, dt=.05)
        self.assertAlmostEqual(palm(r.state)[2], palm(START)[2], delta=.04)

    def test_lost_wrist_holds_every_joint(self):
        r = self.rig()
        r.run([moved_to(up=.05)] * 20, dt=.05)
        r.run([hide_wrist(moved_to(up=.05))], dt=.05)
        goal = dict(r.c.goal)
        r.run([hide_wrist(moved_to(up=.05, side=.1))] * 8, dt=.05)
        self.assertEqual(r.c.goal, goal)

    def test_a_slow_joint_does_not_take_the_hand_into_the_table(self):
        for lazy in (2, 3, 4):
            r = self.rig()
            r.bus.send_pose.side_effect = lambda p: r.state.update(
                {m: r.state[m] + max(-(25 if m == lazy else 400), min(25 if m == lazy else 400, v - r.state[m]))
                 for m, v in p.items()})
            low = 1
            for i in range(160):
                r.run([moved_to(up=-.07 + .06 * math.sin(i / 4), away=.03 * math.sin(i / 7))], dt=.05)
                low = min(low, r.m.height(r.state))
            self.assertGreater(low, CLEAR - .006, lazy)

    def test_robot_wrist_does_not_need_the_operators_wrist_angle(self):
        r = self.rig()
        frame = moved_to(up=.05)
        for n in ("Right_Index", "Right_Pinky"):
            frame["human_arm"]["world_points"][n]["visibility"] = .1
        r.run([frame] * 30, dt=.05)
        self.assertGreater(palm(r.state)[2], palm(START)[2] + .02)
        self.assertEqual(r.c.view_verdicts["wrist"], "ok")

    def test_needs_model_and_all_joints(self):
        for kw in (dict(joints=(1, 2, 3, 4), model=None), dict(joints=(2, 3), model=model())):
            with self.assertRaises(ValueError):
                MirrorControl(Rig().bus, {m: (0, 4095) for m in START}, goal=dict(START), follow_hand=.6, **kw)


class SlowShoulderTests(FollowRig):
    """Motors fitted to the four runs with the arm over the top (2026-12-23): the loaded shoulder hangs
    about 38 counts below its goal and rises at up to 674 counts/s. With them a replay of the 18:05 run
    gives the palm height within 0.8 cm rms and the same lowest point."""
    #        up, starts at, down, starts at, counts/s
    MOTORS = {1: (29.9, 0, 24.7, -7.5, 1110), 2: (21.1, 38.1, 18.3, -3.8, 674),
              3: (30, 0, 14.8, 19.3, 861), 4: (27.7, 0, 23, 7.3, 779)}

    def motors(self, r):
        want = dict(r.c.goal)
        r.bus.send_pose.side_effect = want.update
        exact = {m: float(v) for m, v in r.state.items()}

        def step(frame, dt=.066):
            for _ in range(6):
                for m in exact:
                    lag, (up, rises, down, sinks, most) = want[m] - exact[m], self.MOTORS[m]
                    v = up * (lag - rises) if lag > rises else down * (lag + sinks) if lag < -sinks else 0
                    exact[m] += max(-most, min(most, v)) * dt / 6
            r.state.update({m: round(v) for m, v in exact.items()})
            r.run([frame], dt=dt)
        return step

    def test_a_raised_hand_lifts_the_arm_from_the_table(self):
        # The real arm rose 1.3 cm in 2 s: wrist and elbow waited for the shoulder and held it back.
        r = self.rig()
        step = self.motors(r)
        for i in range(60):
            step(moved_to(up=-.004 * min(i, 35)))
        low = palm(r.state)[2]
        for i in range(30):
            step(moved_to(up=-.14 + .025 * min(i, 12)))
            self.assertGreaterEqual(r.m.height(r.state), CLEAR - .006)
        self.assertGreater(palm(r.state)[2] - low, .10)

    def test_wild_movements_stay_off_the_table(self):
        rng = random.Random(3)
        r = self.rig()
        step, at = self.motors(r), [0.0, 0.0, 0.0]
        for i in range(500):
            if i % 12 == 0:
                to = [rng.uniform(-.12, .05), rng.uniform(-.12, .12), rng.uniform(-.14, .16)]
            at = [a + max(-.04, min(.04, b - a)) for a, b in zip(at, to)]
            step(moved_to(away=at[0], side=at[1], up=at[2]))
            self.assertGreaterEqual(r.m.height(r.state), CLEAR - .007, i)
            self.assertLessEqual(r.m.points(r.state)["palm"][0], REACH + .012, i)


class ReviewTests(FollowRig):
    """Cases found by the review of 2026-12-23."""

    def test_repeated_supply_pauses_do_not_lower_a_loaded_shoulder(self):
        r = self.rig()
        r.bus.send_pose.side_effect = lambda p: r.state.update({m: v - (50 if m == 2 else 0) for m, v in p.items()})
        r.bus.send_pose(dict(r.c.goal))
        r.c.present = r.c._positions()
        r.t += 1
        goal = r.c.goal[2]
        for _ in range(3):
            r.c.volt_hold = dict(since=r.t, good=0)
            r.c._hold_light(r.t)
            r.c.present = r.c._positions()
            r.t += 1
        self.assertEqual(r.c.goal[2], goal)

    def test_stop_ends_a_slow_rise(self):
        r = self.rig()
        r.c.goal[2] = 2000
        r.state[2] = 1940
        for v in (1945, 1950, 1955, 1960):          # still going up well after the last write
            r.t += .15
            r.state[2] = v
            r.c._positions()
        r.c.frame(moved_to(), ord("s"), r.t, r.t)
        self.assertEqual((r.c.state, r.c.goal[2]), ("STOPPED", 1960))

    def test_large_sag_still_keeps_the_distance(self):
        r = self.rig()
        r.bus.send_pose.side_effect = lambda p: r.state.update({m: v - (50 if m == 2 else 0) for m, v in p.items()})
        low = 1
        for i in range(120):
            r.run([moved_to(up=-.002 * min(i, 70), away=.0004 * min(i, 70))], dt=.05)
            low = min(low, r.m.height(r.state))
        self.assertGreater(low, CLEAR - .004)

    def test_an_unsafe_old_goal_is_replaced(self):
        r = self.rig()
        r.c.present = {1: 1450, 2: 1810, 3: 2670, 4: 3272}
        r.c.goal = {1: 1450, 2: 1851, 3: 2708, 4: 3254}
        step = r.c._on_the_way({1: 1450, 2: 1846, 3: 2702, 4: 3229})
        low = min(r.m.height({1: 0, 2: a, 3: b, 4: c}) for a in (1810, step[2]) for b in (2670, step[3])
                  for c in (3272, step[4]))
        self.assertGreater(low, min(CLEAR, r.m.height(r.c.present)) - .0045)

    def test_a_new_operator_standing_still_does_not_move_the_arm(self):
        for pose in ({2: 2199, 3: 2011, 4: 3882}, {2: 2026, 3: 2584, 4: 3684}):
            r = self.rig()
            r.state.update(pose)
            r.c.goal.update(pose)
            before = dict(r.state)
            r.c.frame(world(**POSE), ord("r"), r.t, r.t)
            r.t += .07
            r.run([world(**POSE)] * 40)
            self.assertEqual(r.c.state, "LIVE")
            self.assertEqual(r.state, before)
            r.run([moved_to(up=-.05)] * 60, dt=.05)
            self.assertNotEqual(r.state, before)          # and it is not stuck there


class ArgumentTests(unittest.TestCase):
    def test_options(self):
        base = ["x", "mirror", "--arm-port", "/dev/a"]
        with patch.object(sys, "argv", base):
            args = linux_teleop.arguments()
        self.assertEqual((args.by_joint, args.hand_scale), (False, .6))
        with patch.object(sys, "argv", base + ["--hand-scale", "3"]), patch("sys.stderr"), self.assertRaises(SystemExit):
            linux_teleop.arguments()


if __name__ == "__main__":
    unittest.main()
