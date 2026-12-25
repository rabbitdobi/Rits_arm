"""The robot's palm copies the path of the operator's hand (arm over the top)."""
import json
import math
import random
import sys
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import arm_side
import linux_teleop
from arm_mirror import AngleFilter, MirrorControl
from arm_model import BENCH, CLEAR, GOOD_START, REACH, TURN, ArmModel
from hand_link import HandLink, MirrorWithHand
from hand_follow import CARRY_OUT, CARRY_UP, HANGS_M, Carry, grip, TILT_FREE, TILT_UP, WRIST_FOLD, ROPE_M, JUMP_M, JUMP_SIDE_M, SCALE, WIDE, Grasp, HandFollow, HandPlace, hand_at, tilt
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


class FilterTests(unittest.TestCase):
    def test_small_changes_arrive_at_once_but_a_spike_is_ignored(self):
        f = AngleFilter()
        for v in (0, 0, 0, 50):
            f.update(v)
        self.assertEqual(f.value, 0)
        for v in (0, 0, 5):
            f.update(v)
        self.assertTrue(0 < f.value < 5, f.value)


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

    def test_any_wish_gives_an_allowed_pose_without_jumps(self):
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
                height = m.points({1: 0, **pose})["palm"][1]
                extra = m.pitch(pose) - m.pitch(START) - tilt(height)
                self.assertGreater(extra, -.006)
                self.assertLess(m.pitch(pose), TILT_UP + .006)
                if extra > .006:
                    self.assertGreaterEqual(pose[4], WRIST_FOLD)
                if height < TILT_FREE[0]:
                    self.assertLess(extra, .006)             # level where it grasps
                if last:
                    self.assertLess(max(abs(pose[j] - last[j]) for j in pose), 150, (i, pose, last))
                last = pose

    def test_tilting_the_hand_opens_the_space_near_the_base(self):
        # 2026-12-24: with a level hand the palm had only 26-33 cm; the operator asked for 11-29 cm.
        m = model()
        follow = HandFollow(m)
        for up, nearest in ((.14, .27), (.24, .24), (.30, .21), (.36, .20)):
            pose = follow.reachable(.10, up, m.pitch(START))
            out, height = m.points({1: 0, **pose})["palm"]
            self.assertLess(out, nearest)
            self.assertAlmostEqual(height, up, delta=.003)
        level = HandFollow(m, tilting=False).reachable(.10, .30, m.pitch(START))
        self.assertGreater(m.points({1: 0, **level})["palm"][0], .25)

    def test_near_limit_does_not_amplify_sideways_motion(self):
        # The palm waits at 26 cm while the hand is drawn in further: the base must not turn as if it were there.
        follow = HandFollow(model())
        zero, near = dict(base=0, shoulder=0, elbow=30), dict(base=0, shoulder=0, elbow=120)
        for _ in range(50):
            before = follow.target(START, zero, near)
        for _ in range(20):                                        # moved, then still
            after = follow.target(START, zero, dict(near, base=10))
        side = WIDE * SCALE * hand_at(10, 0, 120)[1]
        self.assertAlmostEqual(palm(after)[1] - palm(before)[1], side, delta=.003)

    def test_a_start_it_cannot_keep_is_not_a_good_start(self):
        # From a review: this one was accepted, and the first movement turned the wrist by 56 deg.
        follow = HandFollow(model())
        self.assertFalse(follow.starts_well({1: 1450, 2: 1848, 3: 1866, 4: 3228}))
        self.assertTrue(HandFollow(model()).starts_well(START))

    def test_the_base_rests_while_the_hand_rests(self):
        # From a review: with the hand drawn in behind the shoulder the base went on turning by 9 deg.
        follow = HandFollow(model())
        zero = dict(base=0, shoulder=0, elbow=0)
        for i in range(21):
            follow.target(START, zero, dict(base=6 * i, shoulder=0, elbow=135 * i / 20))
        bases = [follow.target(START, zero, dict(base=120, shoulder=0, elbow=135))[1] for _ in range(80)]
        self.assertLess(max(bases) - min(bases), 12)

    def test_an_unusual_start_pose_does_not_turn_the_hand(self):
        # From a review: a start with the hand pointing up 62 deg jumped to 29 deg at the first movement.
        m = model()
        start = {1: 1450, 2: 1591, 3: 1834, 4: 3091}
        follow = HandFollow(m)
        self.assertTrue(follow.starts_well(start))
        pose = follow.target(start, dict(base=0, shoulder=0, elbow=70), dict(base=0, shoulder=0, elbow=68))
        self.assertLess(abs(m.pitch(pose) - m.pitch(start)), .06)


class SteadyTests(unittest.TestCase):
    ZERO = dict(base=0, shoulder=-20, elbow=60)

    def go(self, follow, path):
        return [follow.target(START, self.ZERO, dict(self.ZERO, shoulder=v), dt=.066) for v in path]

    def test_a_resting_hand_gives_a_resting_arm(self):
        # As measured on 2026-12-24: the resting hand reads about 1 cm (1 deg) to and fro.
        rng = random.Random(4)
        follow = HandFollow(model())
        self.go(follow, [-20 + 2 * i for i in range(6)] + [-10] * 10)
        noise = [rng.gauss(0, 1) for _ in range(202)]
        poses = self.go(follow, [-10 + .4 * sum(noise[i:i + 3]) for i in range(200)])
        ups = [palm(p)[2] for p in poses]
        hand = [SCALE * hand_at(0, -10 + .4 * sum(noise[i:i + 3]), 60)[2] for i in range(200)]
        way = lambda v: sum(abs(b - a) for a, b in zip(v, v[1:]))
        self.assertLess(way(ups), .35 * way(hand))
        self.assertLess(max(ups) - min(ups), .75 * (max(hand) - min(hand)))

    def test_a_moving_hand_does_not_shake_the_goal_more_than_itself(self):
        # 2026-12-24: running ahead of the hand made the camera's noise 1.6 times larger on its way to the goal.
        rng = random.Random(6)
        path = [-20 + 15 * math.sin(i / 12) + rng.gauss(0, .7) for i in range(300)]
        shake = lambda v: math.sqrt(sum((a - 2 * b + c) ** 2 for a, b, c in zip(v, v[1:], v[2:])))
        goal = [palm(p)[2] for p in self.go(HandFollow(model()), path)]
        self.assertLess(shake(goal), 1.05 * shake([SCALE * hand_at(0, v, 60)[2] for v in path]))

    def test_slow_small_corrections_arrive(self):
        follow = HandFollow(model())
        self.go(follow, [-20 + 2 * i for i in range(6)])
        before = palm(self.go(follow, [-10] * 20)[-1])[2]
        after = palm(self.go(follow, [-10 - .2 * i for i in range(26)] + [-15] * 20)[-1])[2]      # 5 deg in 1.7 s
        want = SCALE * (hand_at(0, -10, 60)[2] - hand_at(0, -15, 60)[2])
        self.assertAlmostEqual(before - after, want, delta=ROPE_M + .001)


class FollowRig(IdentityElbow):
    def rig(self, delay=0):
        r = Rig(joints=(1, 2, 3, 4))
        r.state.update(START)
        r.m = model()
        r.c = MirrorControl(r.bus, {m: (0, 4095) for m in START}, (1, 2, 3, 4), arm_side.signs("over"),
                            range_deg=120, speed_deg=150, goal=dict(START), clock=lambda: r.t, log=r.lines.append,
                            model=r.m, follow_hand=SCALE, base_band_deg=2)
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
        for name, move, want in (("up", dict(up=.08), (0, 0, .08)), ("down", dict(up=-.08), (0, 0, -.08)),
                                 ("away", dict(away=.05), (.05, 0, 0)), ("nearer", dict(away=-.05), (-.05, 0, 0)),
                                 ("side", dict(side=.10), (0, .10 * WIDE, 0)), ("other side", dict(side=-.10), (0, -.10, 0))):
            with self.subTest(name):
                r = self.rig()
                r.run([moved_to(**{k: v * i / 12 for k, v in move.items()}) for i in range(13)]
                      + [moved_to(**move)] * 40, dt=.05)
                now = palm(r.state)
                for got, begin, d in zip(now, start, want):
                    self.assertAlmostEqual(got - begin, SCALE * d, delta=.008)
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
        r.run([moved_to(up=-.003 * min(i, 30)) for i in range(60)], dt=.05)      # 9 cm down: 5 cm too low
        low = palm(r.state)[2]
        r.run([moved_to(up=-.09 + .005 * i) for i in range(17)] + [moved_to(up=-.01)] * 10, dt=.05)
        self.assertGreater(palm(r.state)[2] - low, .03)                          # 8 cm up again

    def test_limits_near_and_far_do_not_cost_height(self):
        # 2026-12-24: each frame at such a limit took 2 mm of height, 7-11 cm in a run.
        r = self.rig()
        r.run([moved_to(up=.01 * min(i, 12)) for i in range(40)], dt=.05)
        high, seen = palm(r.state)[2], set()
        for i in range(241):
            r.run([moved_to(up=.12, away=.09 * max(-1, min(1, 1.6 * math.sin(i * math.pi / 20))))], dt=.05)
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
        def hide_wrist(frame):
            frame["human_arm"]["points"]["Right_Wrist"].update(valid=False, visible=False)
            return frame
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
                MirrorControl(Rig().bus, {m: (0, 4095) for m in START}, goal=dict(START), follow_hand=SCALE, **kw)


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
            self.assertGreaterEqual(r.m.shaped([0] * 5, 90).height(r.state), CLEAR - .006)     # a fist here
        self.assertGreater(palm(r.state)[2] - low, .10)

    def test_a_flat_hand_pressed_down_can_still_make_a_fist(self):
        # 2026-12-24: a flat hand went down to a palm height of 8.4 cm; a fist there ended in the table.
        for speed in (.01, .04):
            r = self.rig()
            step = self.motors(r)
            hand = HandLink(Mock(write=len, in_waiting=0), wrist=True, timed_slew=True, wrist_fixed=10,
                            wrist_cal=dict(palm=0, back=180, neutral=90))
            r.c = MirrorWithHand(r.c, hand)
            for i in range(90):
                value = 180 if i < 60 else 0
                step(dict(moved_to(up=-min(.16, speed * i)), targets=dict(
                    timestamp_ms=i * 66, wrist={}, fingers=dict(valid=True, targets_0_180=[value] * 5))))
                self.assertGreater(r.m.shaped([0] * 5, 10).height(r.state), .010, (speed, i))
                self.assertNotIn("raise", hand.status)
            self.assertEqual(max(hand.fingers), 0)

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


class HeightKeepsItsPlaceTests(FollowRig):
    """2026-12-24 21:41: every push down at the table raised the zero, 23 cm in the end; no sponge was grasped."""
    def test_grasping_again_and_again_is_always_at_the_same_height(self):
        r = self.rig()
        heights = []
        for _ in range(8):
            r.run([moved_to(up=-.12)] * 30, dt=.05)                # pressed well below what the arm can do
            r.run([moved_to(up=.10)] * 30, dt=.05)
            r.run([moved_to(up=-.05)] * 30, dt=.05)                # a grasp at the usual height
            heights.append(palm(r.state)[2])
            self.assertLessEqual(abs(r.c.follow.slip[2]), .03 + 1e-9)
        self.assertLess(max(heights) - min(heights), .01)
        self.assertLess(heights[-1], .125)

    def test_after_pressing_down_the_arm_rises_soon(self):
        r = self.rig()
        r.run([moved_to(up=-.10)] * 60, dt=.05)
        low = palm(r.state)[2]
        r.run([moved_to(up=.05)] * 40, dt=.05)
        self.assertGreater(palm(r.state)[2] - low, .05)


class GraspTests(FollowRig):
    """2026-12-24 21:41 and 21:52: with a fist the wrist was measured 5-12 cm nearer to the shoulder, until the hand
    opened again, and the palm drew back while the fingers closed."""
    @staticmethod
    def hand(value, **place):
        return dict(moved_to(**place), targets=dict(fingers=dict(valid=True, targets_0_180=[value] * 5)))

    def flat(self, r):
        return palm(r.state)[:2]

    def test_the_palm_stays_while_the_hand_closes_and_opens(self):
        r = self.rig()
        r.run([self.hand(170, away=.004 * min(i, 10)) for i in range(40)], dt=.07)
        before = self.flat(r)
        for value, jump in ((5, -.08), (170, 0)) * 3:
            for _ in range(20):
                r.run([self.hand(value, away=.04 + jump)], dt=.07)
                self.assertLess(math.dist(self.flat(r), before), .008, value)

    def test_the_arm_still_follows_a_fist(self):
        r = self.rig()
        r.run([self.hand(170)] * 20, dt=.07)
        r.run([self.hand(5, away=-.08)] * 12, dt=.07)
        before = palm(r.state)
        r.run([self.hand(5, away=-.08, side=.01 * min(i, 10), up=.01 * min(i, 8)) for i in range(40)], dt=.07)
        got = [b - a for a, b in zip(before, palm(r.state))]
        self.assertAlmostEqual(got[1], WIDE * SCALE * .10, delta=.015)
        self.assertAlmostEqual(got[2], SCALE * .08, delta=.015)

    def test_from_the_sponge_to_the_bowl(self):
        # 2026-12-24 22:16, second round: 30 cm to the other side with the sponge, and the base stopped at 19 deg.
        r = self.rig()
        r.run([self.hand(170, away=.02 * i / 15, side=-.18 * i / 15, up=-.03 * i / 15) for i in range(16)]
              + [self.hand(170, away=.02, side=-.18, up=-.03)] * 10, dt=.07)
        r.run([self.hand(5, away=-.06, side=-.18, up=-.03)] * 12, dt=.07)
        self.assertLess(r.state[1], START[1] - 200)
        r.run([self.hand(5, away=-.06, side=-.18, up=-.03 + .01 * i) for i in range(14)], dt=.07)
        r.run([self.hand(5, away=-.06, side=-.18 + .30 * i / 20, up=.10) for i in range(21)]
              + [self.hand(5, away=-.06, side=.12, up=.10)] * 8, dt=.07)
        self.assertGreater((r.state[1] - START[1]) * 360 / 4096, 30)

    def test_what_was_made_up_for_stays_until_the_fist_is_lifted(self):
        grasp = Grasp()
        grasp((0, 0, .1), 170, .066)
        for _ in range(12):
            grasp((-.08, 0, .1), 5, .066)
        for i in range(40):                                                     # to and fro on the table
            place = grasp((-.08, .01 * (i % 2), .1), 5, .066)
        self.assertAlmostEqual(place[0], 0)
        for i in range(31):                                                     # lifted and carried
            place = grasp((-.08, .01 * i, .1 + .002 * i), 5, .066)
        self.assertLess(place[0], -.02)
        self.assertGreater(place[0], -.08)

    def test_the_height_follows_at_once(self):
        r = self.rig()
        r.run([self.hand(170)] * 20, dt=.07)
        before = palm(r.state)[2]
        r.run([self.hand(5, up=.02 * min(i, 5)) for i in range(7)], dt=.07)      # 0.5 s
        self.assertGreater(palm(r.state)[2] - before, .05)

    @staticmethod
    def places(frames):
        """Grasp alone: (fingers, away, side) at 15 per second."""
        grasp, out = Grasp(), []
        for fingers, away, side in frames:
            if fingers == "lost":
                grasp.lost()
            else:
                out.append(grasp((away, side, 0), fingers, .066))
        return out

    def test_what_was_made_up_for_is_given_back_with_the_hand_open(self):
        got = self.places([(170, 0, 0)] + [(5, -.06, 0)] * 20 + [(170, .02, 0)] * 100)
        self.assertAlmostEqual(got[20][0], 0)
        self.assertAlmostEqual(got[22][0], 0)
        self.assertAlmostEqual(got[-1][0], .02)

    def test_moving_sideways_or_out_while_closing_is_followed(self):
        # Found in review: 15 cm sideways while closing went the other way later.
        path = [(170, 0, 0)] + [(5, .01 * i, .02 * i) for i in range(1, 7)]
        for got, (_, away, side) in zip(self.places(path), path):
            self.assertAlmostEqual(got[0], away)
            self.assertAlmostEqual(got[1], max(0, side - JUMP_SIDE_M))

    def test_a_large_movement_is_not_held_back(self):
        self.assertAlmostEqual(self.places([(170, 0, 0), (5, -.30, 0)])[-1][0], -.30 + JUMP_M)

    def test_fingers_seen_late(self):
        got = self.places([(170, 0, 0)] * 3 + [(None, -.06, 0)] * 3 + [(5, -.06, 0)] * 5)
        self.assertAlmostEqual(got[-1][0], 0)

    def test_a_half_closed_hand_does_not_hold_the_palm(self):
        got = self.places([(170, 0, 0)] + [(110 + 9 * (-1) ** i, .01 * i, 0) for i in range(60)])
        self.assertAlmostEqual(got[-1][0], .59)
        got = self.places([(170, 0, 0)] + [(110 + 15 * (-1) ** i, -.005 * i, .01 * i) for i in range(60)])
        self.assertAlmostEqual(got[-1][1], .59, delta=JUMP_SIDE_M + .001)
        got = self.places([(170, 0, 0), (99, -.06, 0)] + [(110, -.06, 0)] * 60)
        self.assertAlmostEqual(got[-1][0], -.06)

    def test_opened_during_a_loss(self):
        # Found in review: S, open the hand, G: the palm went out by what had been made up for the fist.
        got = self.places([(170, 0, 0)] + [(5, -.09, 0)] * 12 + [("lost", 0, 0), (None, 0, 0), (170, 0, 0)])
        self.assertAlmostEqual(got[-1][0], 0)
        got = self.places([(170, 0, 0)] + [(5, -.09, 0)] * 12 + [("lost", 0, 0), (5, -.09, 0)])
        self.assertAlmostEqual(got[-1][0], 0)                                    # still a fist

    def test_a_v_sign_at_the_start_is_no_fist(self):
        self.assertAlmostEqual(self.places([(90, 0, 0), (170, .05, 0)])[-1][0], .05)

    def test_without_fingers_nothing_changes(self):
        self.assertEqual([p[0] for p in self.places([(None, x, 0) for x in (0, .1, .3)])], [0, .1, .3])


class CarryTests(FollowRig):
    """2026-12-24 22:29 to 22:58: with the sponge in the hand the palm stayed low and scraped along the bowl."""
    hand = staticmethod(GraspTests.hand)

    def rig(self, **kw):
        r = super().rig(**kw)
        r.c.follow.lifts = True
        return r

    def test_the_old_way_is_the_default_and_keeps_nothing(self):
        r = FollowRig.rig(self)
        self.assertFalse(r.c.follow.lifts)
        self.grasped(r)
        self.assertEqual((r.c.follow.carry.height, r.c.follow.carry.most_out), (None, REACH))
        r.run([self.hand(5, up=.02)] * 30, dt=.07)
        self.assertLess(palm(r.state)[2], .16)

    def grasped(self, r, up=.12):
        r.run([self.hand(170, up=-.03 * min(i, 10) / 10) for i in range(20)], dt=.07)
        r.run([self.hand(5, up=-.03)] * 12, dt=.07)
        r.run([self.hand(5, up=-.03 + (up + .03) * min(i, 15) / 15) for i in range(25)], dt=.07)
        return palm(r.state)[2]

    def test_a_sinking_hand_does_not_lower_the_sponge(self):
        r = self.rig()
        high = self.grasped(r)
        self.assertGreater(high, .20)
        for i in range(30):                                     # to the left, and 9 cm down
            r.run([self.hand(5, up=.12 - .003 * i, side=.006 * i)], dt=.07)
            self.assertGreater(palm(r.state)[2], high - .01)

    def test_it_is_never_pushed_up_and_not_kept_above_the_most(self):
        r = self.rig()
        high = self.grasped(r, up=.05)
        r.run([self.hand(5, up=.05, side=.05)] * 60, dt=.07)
        self.assertAlmostEqual(palm(r.state)[2], high, delta=.008)
        r = self.rig()
        self.grasped(r, up=.25)
        r.run([self.hand(5, up=.25 - .01 * min(i, 25)) for i in range(60)], dt=.07)
        self.assertAlmostEqual(palm(r.state)[2], CARRY_UP, delta=.01)

    def test_with_the_hand_open_it_comes_down_again(self):
        r = self.rig()
        self.grasped(r)
        r.run([self.hand(5, up=0)] * 10, dt=.07)
        r.run([self.hand(170, up=-.03)] * 60, dt=.07)
        self.assertLess(palm(r.state)[2], .125)

    def test_a_fist_on_the_table_or_closed_high_up_keeps_nothing(self):
        r = self.rig()
        r.run([self.hand(170, up=-.03)] * 20 + [self.hand(5, up=-.03 + .01 * (i % 2)) for i in range(40)], dt=.07)
        self.assertIsNone(r.c.follow.carry.height)
        r = self.rig()
        r.run([self.hand(170, up=.012 * min(i, 10)) for i in range(20)] + [self.hand(5, up=.12)] * 12
              + [self.hand(5, up=.12 + .006 * min(i, 10)) for i in range(20)], dt=.07)
        self.assertIsNone(r.c.follow.carry.height)
        r.run([self.hand(5, up=-.03)] * 40, dt=.07)
        self.assertLess(palm(r.state)[2], .125)

    def test_one_wrong_reading_does_not_raise_it(self):
        r = self.rig()
        high = self.grasped(r, up=.05)
        r.run([self.hand(5, up=.25)] + [self.hand(5, up=.05)] * 30, dt=.07)
        self.assertLess(palm(r.state)[2], high + .02)

    @staticmethod
    def unseen(**place):
        return moved_to(**place)                                # the wrist is seen, the fingers are not

    # Four sequences found by the review of 2026-12-25 (GPT).
    def test_one_reading_of_an_open_hand_does_not_drop_it(self):
        r = self.rig()
        high = self.grasped(r)
        r.run([self.hand(5, up=.02)] * 10 + [self.hand(170, up=.02)] + [self.unseen(up=.02)] * 60, dt=.07)
        self.assertGreater(palm(r.state)[2], high - .01)
        r.c.follow.lost()                                       # also over a loss
        r.run([self.hand(170, up=.02)] + [self.unseen(up=.02)] * 60, dt=.07)
        self.assertGreater(palm(r.state)[2], high - .01)
        r.run([self.hand(170, up=-.03)] * 60, dt=.07)           # really open: down
        self.assertLess(palm(r.state)[2], .125)

    def test_a_v_sign_or_a_fist_from_before_a_loss_is_no_grip(self):
        r = self.rig()
        v = dict(moved_to(up=-.03), targets=dict(fingers=dict(valid=True, targets_0_180=[170, 180, 180, 0, 0])))
        r.run([self.hand(170, up=-.03)] * 20 + [v] * 10 + [self.unseen(up=.12)] * 30, dt=.07)
        self.assertIsNone(r.c.follow.carry.height)
        r.run([self.unseen(up=-.03)] * 60, dt=.07)
        self.assertLess(palm(r.state)[2], .125)
        r.run([self.hand(5, up=-.03)] * 10, dt=.07)
        r.c.follow.lost()
        r.run([self.unseen(up=.05)] * 30, dt=.07)
        self.assertIsNone(r.c.follow.carry.height)

    def test_coming_up_from_below_the_table_limit_does_not_pull_the_sponge_along(self):
        r = self.rig()
        r.run([self.hand(170, side=.18 * min(i, 20) / 20, up=-.17 * min(i, 20) / 20) for i in range(40)], dt=.07)
        r.run([self.hand(5, side=.18, up=-.17)] * 35, dt=.07)
        low = palm(r.state)
        for i in range(60):
            r.run([self.hand(5, side=.18, up=-.17 + .0015 * i)], dt=.07)
            now = palm(r.state)
            if now[2] < low[2] + .015:
                self.assertGreater(math.hypot(*now[:2]), math.hypot(*low[:2]) - .006, i)

    def test_a_fist_that_closed_high_up_never_counts(self):
        r = self.rig()
        r.run([self.hand(170, up=.012 * min(i, 10)) for i in range(20)] + [self.hand(5, up=.12)] * 12, dt=.07)
        r.run([self.hand(5, up=.12 - .01 * min(i, 15)) for i in range(25)]
              + [self.hand(5, up=-.03 + .01 * min(i, 13)) for i in range(25)], dt=.07)
        self.assertIsNone(r.c.follow.carry.height)
        r = self.rig()                                          # the practice holds the palm up meanwhile
        r.c.follow.least_up = .19
        r.run([self.hand(170, up=-.03)] * 20 + [self.hand(5, up=-.03)] * 12 + [self.hand(5, up=.12)] * 20, dt=.07)
        self.assertIsNone(r.c.follow.carry.height)

    # Six more of the second review.
    def test_it_does_not_rise_by_itself_to_a_height_it_never_had(self):
        r = self.rig()
        self.grasped(r, up=.05)
        r.run([self.hand(5, up=.05)] * 10, dt=.07)
        high, moves = palm(r.state)[2], r.bus.send_pose.side_effect
        r.bus.send_pose.side_effect = None                      # the motors do not get there
        r.run([self.hand(5, up=.25)] * 2 + [self.hand(5, up=.05)] * 5, dt=.07)
        r.bus.send_pose.side_effect = moves
        r.run([self.hand(5, up=.05)] * 40, dt=.07)
        self.assertLess(palm(r.state)[2], high + HANGS_M + .003)

    def test_an_open_hand_seen_on_and_off_lets_it_down(self):
        r = self.rig()
        self.grasped(r)
        r.run([self.hand(170, up=-.03) if i % 5 else self.unseen(up=-.03) for i in range(100)], dt=.066)
        self.assertLess(palm(r.state)[2], .125)

    def test_a_weak_v_sign_is_no_grip(self):
        self.assertEqual([grip(v) for v in ([180, 130, 130, 0, 0], [170, 180, 180, 0, 0], [0] * 5, [180] * 5, [90] * 5,
                                            [180, 0, 60, 10, 150], [0, 170, 170, 40, 170], None, [1, 2], [None] * 5)],
                         [None, None, True, False, None, True, False, None, None, None])
        r = self.rig()
        v = lambda up: dict(moved_to(up=up), targets=dict(fingers=dict(valid=True, targets_0_180=[180, 130, 130, 0, 0])))
        r.run([self.hand(170, up=-.03)] * 20 + [v(-.03)] * 14 + [v(.12)] * 32, dt=.066)
        self.assertEqual((r.c.follow.carry.height, r.c.follow.carry.most_out), (None, REACH))
        r.run([v(-.03)] * 60, dt=.066)
        self.assertLess(palm(r.state)[2], .125)

    def test_a_short_loss_before_the_lift_needs_the_fist_again(self):
        r = self.rig()
        r.run([self.hand(170, up=-.03)] * 20 + [self.hand(5, up=-.03)] * 12 + [{"human_arm": {}}] * 9
              + [self.unseen(up=.12)] * 32, dt=.066)
        self.assertIsNone(r.c.follow.carry.height)
        r = self.rig()                                          # lifted before: it is kept
        high = self.grasped(r)
        r.run([{"human_arm": {}}] * 9 + [self.unseen(up=.02)] * 40, dt=.066)
        self.assertGreater(palm(r.state)[2], high - .01)

    def test_it_comes_in_only_while_the_arm_is_off_the_table(self):
        c = Carry()
        for _ in range(12):
            c(True, .12, .12, .12, .07)
        for real in (.12, .12, .141, .12, .12, .12):            # one reading
            c(True, .16, real, .16, .07)
        self.assertEqual((c.height, c.most_out), (None, REACH))
        for _ in range(5):
            c(True, .17, .15, .17, .07)
        self.assertIsNotNone(c.height)
        c(True, .17, .15, .17, .07)
        out = c.most_out
        self.assertLess(out, REACH)
        for _ in range(5):
            c(True, .17, .125, .17, .07)                        # sunk back
        self.assertEqual(c.most_out, out)

    def test_a_new_start_forgets_it(self):
        r = self.rig()
        self.grasped(r)
        self.assertIsNotNone(r.c.follow.carry.height)
        r.c.follow.reset()
        self.assertIsNone(r.c.follow.carry.height)

    def test_at_the_edge_of_the_reach_it_still_rises(self):
        # With motors that hang by the load as on 2026-12-24 22:54: shoulder 14 to 31 counts, elbow 23.
        for shoulder, elbow in ((14, 23), (31, 23), (31, 10), (0, 0)):
            r = self.rig()
            r.bus.send_pose.side_effect = lambda p: r.state.update(
                {m: v - (shoulder if m == 2 else -elbow if m == 3 else 0) for m, v in p.items()})
            r.run([self.hand(170, away=.009 * min(i, 10), up=-.003 * min(i, 10)) for i in range(25)], dt=.07)
            r.run([self.hand(5, away=.09, up=-.03)] * 12, dt=.07)
            low = palm(r.state)
            self.assertGreater(math.hypot(*low[:2]), .345)
            r.run([self.hand(5, away=.09, up=-.03 + .013 * min(i, 10)) for i in range(22)], dt=.07)
            high = palm(r.state)
            self.assertGreater(high[2] - low[2], .07, (shoulder, elbow))
            self.assertLess(math.hypot(*high[:2]), CARRY_OUT + .012)

    def test_it_does_not_go_out_again_when_the_hand_opens(self):
        r = self.rig()
        r.run([self.hand(170, away=.009 * min(i, 10), up=-.003 * min(i, 10)) for i in range(25)], dt=.07)
        r.run([self.hand(5, away=.09, up=-.03)] * 12, dt=.07)
        r.run([self.hand(5, away=.09, up=-.03 + .015 * min(i, 10)) for i in range(40)], dt=.07)
        before = math.hypot(*palm(r.state)[:2])
        r.run([self.hand(170, away=.09, up=.12)] * 40, dt=.07)
        self.assertAlmostEqual(math.hypot(*palm(r.state)[:2]), before, delta=.01)


class FlickerTests(FollowRig):
    def test_a_hand_seen_on_and_off_does_not_let_the_arm_sink(self):
        # Replay of 2026-12-24 19:48: at the table the arm lost its sag at each short loss and reached the board.
        r = self.rig()
        r.bus.send_pose.side_effect = lambda pose: r.state.update({m: v - (35 if m == 2 else 0) for m, v in pose.items()})
        r.run([moved_to(up=-.12)] * 60, dt=.05)
        self.assertGreater(r.m.height(r.state), CLEAR - .006)
        for i in range(60):                                     # a little up and down, and gone in between
            r.run([moved_to(up=-.05 + .02 * (i % 2))] * 2 + [{"human_arm": {}}], dt=.05)
            self.assertGreater(r.m.height(r.state), .009, i)


class WayHomeTests(FollowRig):
    def test_from_anywhere_it_goes_up_first_and_never_near_the_table(self):
        rnd = random.Random(4)
        for n in range(25):
            r = self.rig()
            r.run([moved_to(up=rnd.uniform(-.12, .1), side=rnd.uniform(-.25, .25), away=rnd.uniform(-.2, -.05))] * 50, dt=.05)
            sag = rnd.choice((0, 20, 35))
            r.bus.send_pose.side_effect = lambda pose: r.state.update(
                {m: r.state[m] + max(-60, min(60, v - (sag if m == 2 else 0) - r.state[m])) for m, v in pose.items()})
            low, base = palm(r.state)[2], r.state[1]
            r.c.go_home()
            for i in range(200):
                r.run([{"human_arm": {}}], dt=.05)
                self.assertGreater(r.m.height(r.state), .009, n)
                if abs(r.state[1] - base) > 60 and abs(r.state[1] - START[1]) > 60:
                    self.assertGreater(palm(r.state)[2], .165, n)        # it turns only high up
                if r.c.state != "HOME":
                    break
            self.assertEqual((r.c.state, r.c.goal), ("WAIT", dict(START)), n)
            self.assertLess(i, 160, n)                                   # 8 s

    def test_an_arm_that_cannot_rise_does_not_turn_over_the_bowl(self):
        # From a review: after 5 s it gave up rising and turned, 8 cm above the table.
        r = self.rig()
        r.run([moved_to(up=-.06, side=.14, away=-.05)] * 50, dt=.05)
        r.bus.send_pose.side_effect = lambda pose: r.state.update({m: v if m != 2 else min(v, r.state[2]) for m, v in pose.items()})
        base = r.state[1]
        self.assertGreater(base - START[1], 200)
        r.c.go_home()
        for _ in range(300):
            r.run([{"human_arm": {}}], dt=.05)
            self.assertLess(abs(r.state[1] - base), 60)
        self.assertNotEqual(r.c.state, "HOME")


class HandPlaceTests(FollowRig):
    """2026-12-24 21:31: the skeleton took a hand 50 cm in front of the shoulder for one at 18 cm; no sponge was reached."""
    def test_reaching_at_the_camera_reaches_out_whatever_the_skeleton_says(self):
        near, far = palm(START)[0], []
        for wrong in (False, True):
            r = self.rig()
            frame = json.loads(json.dumps(moved_to(away=.03)))
            if wrong:
                frame["human_arm"]["world_points"] = moved_to(away=-.10)["human_arm"]["world_points"]
            r.run([frame] * 60, dt=.05)
            far.append(palm(r.state)[0])
        self.assertGreater(far[0] - near, .015)
        self.assertAlmostEqual(far[0], far[1], delta=.002)

    def test_the_elbow_is_not_needed(self):
        r = self.rig()
        frame = json.loads(json.dumps(moved_to(up=.05)))
        frame["human_arm"]["points"]["Right_Elbow"].update(visible=False, valid=False)
        frame["human_arm"]["world_points"]["Right_Elbow"]["visibility"] = .1
        before = palm(r.state)[2]
        r.run([frame] * 60, dt=.05)
        self.assertEqual(r.c.state, "LIVE")
        self.assertGreater(palm(r.state)[2] - before, .02)

    def test_someone_who_moves_nearer_is_measured_anew(self):
        place = HandPlace()
        frame = world(**POSE)
        nearer = json.loads(json.dumps(frame))
        for p in nearer["human_arm"]["points"].values():
            p.update({k: p[k] * (1.1 / 1.4) for k in ("X_m", "Y_m", "Z_m")})
        for i in range(30):
            place(frame, i * .07)
        for i in range(30, 75):
            got = place(nearer, i * .07)
        self.assertAlmostEqual(place._depth(), nearer["human_arm"]["points"]["Right_Shoulder"]["Z_m"], delta=.01)
        self.assertIsNotNone(got["elbow"])

    def test_someone_behind_taken_for_a_moment_leaves_no_depth(self):
        # 2026-12-25 13:30: with the depth of someone 60 cm further back a bent elbow was "straight".
        place, frame = HandPlace(), world(**POSE)
        want = place(frame, 0.0)["elbow"]
        other = json.loads(json.dumps(frame))
        for p in other["human_arm"]["points"].values():
            z = p["Z_m"] + .64
            p.update(X_m=(p["X_m"] / p["Z_m"] - .9) * z, Y_m=p["Y_m"] / p["Z_m"] * z, Z_m=z)
        for i in range(1, 30):
            place(other, i * .07)
        for i in range(30, 34):
            got = place(frame, i * .07)
        self.assertAlmostEqual(got["elbow"], want, delta=1)

    @staticmethod
    def shoulder_at(frame, z):
        """The same frame with the shoulder, seen at the same place in the picture, at this depth."""
        out = json.loads(json.dumps(frame))
        p = out["human_arm"]["points"]["Right_Shoulder"]
        p.update(X_m=p["X_m"] / p["Z_m"] * z, Y_m=p["Y_m"] / p["Z_m"] * z, Z_m=z)
        return out

    def test_the_wall_behind_dark_clothes_is_no_shoulder(self):
        # 2026-12-25 14:09: 2.7 m instead of 1.5 stayed in memory, and nobody could start for 79 s.
        place, frame = HandPlace(), world(**POSE)
        want, real = place(frame, 0.0)["elbow"], frame["human_arm"]["points"]["Right_Shoulder"]["Z_m"]
        for i in range(1, 60):
            got = place(self.shoulder_at(frame, real + 1.2), i * .07)
        self.assertAlmostEqual(got["elbow"], want, delta=1)

    def test_a_wrong_far_depth_goes_with_the_hand_beside_the_shoulder(self):
        # The hand was as far from the camera as the shoulder: the right depth never counted.
        place, frame = HandPlace(), json.loads(json.dumps(world(**POSE)))
        points = frame["human_arm"]["points"]
        z = points["Right_Shoulder"]["Z_m"]
        for name, side in (("Right_Elbow", .22), ("Right_Wrist", .25)):
            points[name].update(X_m=points["Right_Shoulder"]["X_m"] - side, Z_m=z - .05)
        want = HandPlace()(frame, 0.0)["elbow"]
        for i in range(30):
            place(self.shoulder_at(frame, z + .35), i * .07)
        for i in range(30, 65):
            got = place(frame, i * .07)
        self.assertAlmostEqual(place._depth(), z, delta=.01)
        self.assertAlmostEqual(got["elbow"], want, delta=1)

    def test_a_hand_held_before_the_shoulder_for_long_is_no_new_shoulder(self):
        place, frame = HandPlace(), world(**POSE)
        for i in range(30):
            place(frame, i * .07)
        hidden = json.loads(json.dumps(frame))
        p = hidden["human_arm"]["points"]
        s, z = p["Right_Shoulder"], p["Right_Wrist"]["Z_m"] - .02
        s.update(X_m=s["X_m"] / s["Z_m"] * z, Y_m=s["Y_m"] / s["Z_m"] * z, Z_m=z)
        for i in range(30, 200):
            place(hidden, i * .07)
        self.assertAlmostEqual(place._depth(), frame["human_arm"]["points"]["Right_Shoulder"]["Z_m"], delta=.01)

    def test_bad_data_gives_no_place(self):
        for frame in ({}, {"human_arm": None}, {"human_arm": {"points": {"Right_Wrist": {"valid": True}}}},
                      {"human_arm": {"points": {"Right_Shoulder": dict(valid=True, visible=True, X_m=0., Y_m=0., Z_m=float("nan"))}}},
                      {"human_arm": {"points": {n: dict(valid=True, visible=True, X_m=9., Y_m=1., Z_m=65.535)
                                                for n in ("Right_Shoulder", "Right_Wrist")}}}):
            got = HandPlace()(frame, 1.0)
            self.assertTrue(got is None or all(v is None for v in got.values()), frame)


class CoveredShoulderTests(FollowRig):
    """2026-12-24 21:23: reaching at the camera puts the wrist in front of the shoulder; the arm froze there."""
    @staticmethod
    def covered(frame):
        frame = json.loads(json.dumps(frame))
        points = frame["human_arm"]["points"]
        for name, xy in dict(Left_Shoulder=(.45, .5), Right_Shoulder=(.62, .5), Right_Elbow=(.52, .6),
                             Right_Wrist=(.63, .48)).items():
            points.setdefault(name, dict(visible=True)).update(image_x=xy[0], image_y=xy[1])
        s, z = points["Right_Shoulder"], points["Right_Wrist"]["Z_m"]            # the hand is what it measures
        s.update(X_m=s["X_m"] / s["Z_m"] * z, Y_m=s["Y_m"] / s["Z_m"] * z, Z_m=z)
        return frame

    def test_the_arm_keeps_following(self):
        from arm_mirror import shoulder_covered
        self.assertTrue(shoulder_covered(self.covered(world(**POSE))["human_arm"]["points"]))
        r = self.rig()
        before = palm(r.state)
        r.run([self.covered(moved_to(up=.08))] * 100, dt=.05)      # for much longer than the memory
        self.assertEqual(r.c.state, "LIVE")
        self.assertAlmostEqual(palm(r.state)[2] - before[2], SCALE * .08, delta=.01)


class LoadedElbowTests(FollowRig):
    """2026-12-24 20:49: a raised hand let the elbow hang 4 deg low; it was taken for an obstacle until the end."""
    def test_it_is_forgotten_once_the_elbow_is_elsewhere(self):
        r = self.rig()
        c = r.c
        c.present, c.goal[3] = dict(r.state), r.state[3] - 44
        at = r.state[3]
        c._retreat(3, r.t)
        self.assertEqual((c.blocked[3], c._bounds(3)[0]), (at, at + 22))
        for i in range(120):                                   # still there: it stays known
            r.state[3] = at + 25
            c.present = dict(r.state)
            c._forget_blocks(r.t + i * .066)
        self.assertIn(3, c.blocked)
        c.present[3] = at + 80
        c._forget_blocks(r.t + 10)
        c._forget_blocks(r.t + 12)
        self.assertIn(3, c.blocked)
        c._forget_blocks(r.t + 13.1)
        self.assertEqual((c.blocked, c._bounds(3)[0] < at), ({}, True))

    def test_the_shoulder_and_joint_by_joint_stay_as_they_were(self):
        r = self.rig()
        r.c.present, r.c.blocked = {m: v + 500 for m, v in r.state.items()}, {2: r.state[2]}
        for t in (0, 5, 10):
            r.c._forget_blocks(t)
        self.assertEqual(set(r.c.blocked), {2})
        r.c.follow, r.c.blocked = None, {3: 0, 1: 0}
        for t in (0, 5, 10):
            r.c._forget_blocks(t)
        self.assertEqual(set(r.c.blocked), {1, 3})


class BaseAtTheBowlTests(FollowRig):
    """2026-12-25 14:48: the base met the bowl once and could not turn past it for the rest of the run."""
    def stuck(self):
        r = self.rig()
        c = r.c
        c.present, c.goal[1] = dict(r.state), r.state[1] + 66
        at = r.state[1]
        c._retreat(1, r.t)
        self.assertEqual((c.blocked[1], c._bounds(1)[1]), (at, at - 22))
        return r, c, at

    def test_forgotten_once_the_base_is_elsewhere(self):
        r, c, at = self.stuck()
        for i in range(120):                                   # still there: it stays known
            c.present[1] = at - 25
            c._forget_blocks(r.t + i * .066)
        self.assertIn(1, c.blocked)
        c.present[1] = at - 200                                # as on the way back to the start
        c._forget_blocks(r.t + 10)
        c._forget_blocks(r.t + 12)
        self.assertIn(1, c.blocked)
        c._forget_blocks(r.t + 13.1)
        self.assertEqual(c.blocked, {})
        self.freed(c, r.t + 13.1, at)

    def freed(self, c, t, at):
        """The room comes back within a second, but not all at once."""
        rooms = []
        for i in range(1, 120):
            c._forget_blocks(t + i * .066)
            rooms.append(c._bounds(1)[1])
        self.assertLess(max(b - a for a, b in zip([at - 22] + rooms, rooms)), 40)
        self.assertGreater(rooms[15], at + 400)
        self.assertIsNone(c.widened)

    def test_forgotten_at_once_when_the_hand_goes_over_the_rim(self):
        r, c, at = self.stuck()
        high = {**r.state, **c.model.pose_for(.29, palm(r.state)[2] + .03, 0)}
        c.present = {**high, 1: at - 22}
        c._forget_blocks(r.t + .1)
        self.assertIn(1, c.blocked)                            # not high enough yet
        c.present = {**r.state, **c.model.pose_for(.29, palm(r.state)[2] + .08, 0), 1: at - 22}
        c._forget_blocks(r.t + .2)
        self.assertEqual(c.blocked, {})
        self.freed(c, r.t + .2, at)

    def test_going_home_gets_past_it(self):
        """2026-12-25 16:29: found stuck beyond the bowl, it could not come back: "could not reach the start pose"."""
        r = self.rig()
        r.run([moved_to(side=.2 * min(1, i / 25), up=.10 * min(1, i / 10)) for i in range(60)], dt=.066)
        c, at = r.c, r.state[1]
        self.assertGreater(at, START[1] + 300)
        c.present, c.goal[1] = dict(r.state), at - 100
        c._retreat(1, r.t)
        self.assertEqual(c._bounds(1)[0], at + 22)
        c.go_home()
        while c.state == "HOME":
            r.run([moved_to()], dt=.066)
        self.assertEqual((c.reason, c.blocked), ("at the start pose", {}))
        self.assertAlmostEqual(r.state[1], START[1], delta=5)

    def test_still_in_the_way_is_found_again(self):
        r, c, at = self.stuck()
        c.present[1] = at - 200
        c._forget_blocks(r.t + 10)
        c._forget_blocks(r.t + 13.1)
        c.present, c.goal[1] = {**r.state, 1: at}, at + 66
        c._retreat(1, r.t + 14)
        self.assertEqual((c.blocked[1], c._bounds(1)[1]), (at, at - 22))



class DirectionNotSeenTests(FollowRig):
    """2026-12-25 16:29: seen again without a direction, the arm swept back from the bowl as if the hand were at the start."""
    def after_a_loss(self, *bases):
        r = self.rig()
        r.run([moved_to(side=.2 * min(1, i / 25), up=.10) for i in range(60)], dt=.066)
        at, real, frame = r.state[1], r.c.place, moved_to(side=.2, up=.10)
        r.c.place = lambda *_: None
        r.run([frame] * 20, dt=.066)
        self.assertEqual(r.c.state, "WAIT")
        for base in bases:
            r.c.place = lambda f, now: {**real(f, now), "base": base if base != "seen" else real(f, now)["base"]}
            r.run([frame], dt=.066)
        return r, at

    def test_the_last_direction_stays(self):
        r, at = self.after_a_loss(*[None] * 40)
        self.assertEqual(r.c.state, "LIVE")
        self.assertAlmostEqual(r.state[1], at, delta=25)

    def test_one_far_reading_does_not_count(self):
        r, at = self.after_a_loss(*[None] * 25, 153.8, *[None] * 25)
        self.assertEqual(r.c.state, "LIVE")
        self.assertAlmostEqual(r.state[1], at, delta=25)

    def test_it_follows_again_once_seen(self):
        back = [moved_to(side=.2 - .2 * min(1, i / 25), up=.10) for i in range(70)]
        r, at = self.after_a_loss(*[None] * 25, *["seen"] * 25)
        r.run(back, dt=.066)
        never_lost = self.rig()
        never_lost.run([moved_to(side=.2 * min(1, i / 25), up=.10) for i in range(60)] + back, dt=.066)
        self.assertLess(r.state[1], at - 400)
        self.assertAlmostEqual(r.state[1], never_lost.state[1], delta=25)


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

    def test_a_new_operator_gets_a_level_hand_even_if_it_was_tilted(self):
        r = self.rig()
        drawn_in = moved_to(up=.20, away=-.20)
        r.run([moved_to(up=.20 * i / 20, away=-.20 * i / 20) for i in range(21)] + [drawn_in] * 30, dt=.05)
        height = palm(r.state)[2]
        self.assertGreater(r.m.pitch(r.state) - r.m.pitch(START) - tilt(height), math.radians(8))      # tilted
        r.c.frame(dict(world(**POSE), depth={"color_frame_number": 10 ** 6}), ord("r"), r.t, r.t)
        r.n = 10 ** 6
        r.t += .05
        r.run([world(**POSE)] * 40, dt=.05)
        self.assertEqual(r.c.state, "LIVE")
        r.run([moved_to(up=-.01 * min(i, 22)) for i in range(80)], dt=.05)
        self.assertLess(palm(r.state)[2], .15)
        self.assertAlmostEqual(r.m.pitch(r.state), r.m.pitch(START), delta=math.radians(3))

    def test_unusual_starts_are_left_slowly(self):
        # From a review: the wrist turned by 59 deg in 0.6 s, and the palm fell by 12 cm for 1 cm of hand.
        for start, move in (({1: 1450, 2: 1848, 3: 1866, 4: 3228}, .015), ({1: 1450, 2: 2173, 3: 1435, 4: 3996}, -.01)):
            r = Rig(joints=(1, 2, 3, 4))
            r.state.update(start)
            r.c = MirrorControl(r.bus, {m: (0, 4095) for m in start}, (1, 2, 3, 4), arm_side.signs("over"),
                                range_deg=120, speed_deg=150, goal=dict(start), clock=lambda: r.t, log=r.lines.append,
                                model=model(), follow_hand=SCALE, base_band_deg=2)
            r.run([world(**POSE)] * 25)
            self.assertEqual(r.c.goal, start)
            for _ in range(20):
                before = dict(r.c.goal)
                r.run([moved_to(up=move)], dt=.05)
                self.assertLessEqual(max(abs(r.c.goal[m] - before[m]) for m in start), 24)       # 30 deg/s, 70 ms
            r.run([moved_to(up=move)] * 120, dt=.05)
            if move > 0:
                self.assertFalse(r.c.catching_up)        # there, at normal speed again

    def test_a_sagging_arm_too_far_out_finds_its_way_back(self):
        # From a review: goal and sag together were outside two limits, and no step was allowed any more.
        r = self.rig()
        goal = {1: 1450, 2: 1565, 3: 2280, 4: 3300}
        r.c.goal, r.c.present = dict(goal), {**goal, 2: goal[2] - 34}
        for _ in range(60):
            step = {m: g + max(-100, min(100, START[m] - g)) for m, g in r.c.goal.items()}
            step = r.c._on_the_way(r.c._inside(step))
            r.c.goal = dict(step)
            r.c.present = {**step, 2: step[2] - 34}
        for m in START:
            self.assertAlmostEqual(r.c.goal[m], START[m], delta=3)

    def test_a_fast_elbow_cannot_take_the_palm_too_far_out(self):
        r = self.rig()
        here = {1: 1450, 2: 1740, 3: 2380, 4: 3500}
        r.c.present, r.c.goal = here, dict(here)
        target = {**here, 2: 1820, 3: 2300}
        self.assertFalse(r.m.blocked(target))
        step = r.c._on_the_way(target)
        self.assertGreater(step[2], here[2])
        self.assertLessEqual(r.m.points({**here, 3: step[3]})["palm"][0], REACH)

    def test_a_fast_shoulder_cannot_take_the_wrist_into_the_base(self):
        r = self.rig()
        here = {1: 1450, 2: 2020, 3: 2700, 4: 3400}
        r.c.present, r.c.goal = here, dict(here)
        target = {**here, 2: 2100, 3: 2620}
        self.assertFalse(r.m.blocked(target))
        step = r.c._on_the_way(target)
        for a in (here[2], step[2]):
            for b in (here[3], step[3]):
                self.assertGreaterEqual(r.m.margins({**step, 2: a, 3: b})["base"], 0)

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
        self.assertEqual((args.by_joint, args.hand_scale, args.level_hand), (False, .8, False))
        with patch.object(sys, "argv", base + ["--hand-scale", "3"]), patch("sys.stderr"), self.assertRaises(SystemExit):
            linux_teleop.arguments()


if __name__ == "__main__":
    unittest.main()
