import json
import math
from pathlib import Path
import sys
import unittest
from unittest.mock import Mock

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from arm_mirror import wrap
from arm_mirror import COUNTS_PER_DEG, AngleFilter, MirrorControl, depth_angles, fuse, operator_distance, world_angles

import arm_mirror

LIMITS = {m: (0, 4095) for m in (1, 2, 3, 4)}


class IdentityElbow(unittest.TestCase):
    """Control tests use synthetic skeletons as ground truth: no elbow calibration."""

    def setUp(self):
        self._table = arm_mirror.ELBOW_CALIBRATION
        arm_mirror.ELBOW_CALIBRATION = ((1, 1), (200, 200))

    def tearDown(self):
        arm_mirror.ELBOW_CALIBRATION = self._table


def world(elbow_deg=90.0, raise_deg=0.0, yaw_deg=0.0, wrist_deg=0.0, vis=0.99, depth_error=0.0):
    """Right-arm world points: upper arm raised `raise_deg`, forearm bent upward by the elbow."""
    s = [0.0, -0.45, 0.0]
    up, yaw = math.radians(raise_deg), math.radians(yaw_deg)

    def direction(elev):
        return [math.cos(elev) * math.sin(yaw), -math.sin(elev), -math.cos(elev) * math.cos(yaw)]
    e = [a + 0.28 * b for a, b in zip(s, direction(up))]
    fore = direction(up + math.radians(elbow_deg))
    w = [a + 0.25 * b for a, b in zip(e, fore)]
    hand = direction(up + math.radians(elbow_deg + wrist_deg))
    k = [a + 0.08 * b for a, b in zip(w, hand)]
    pts = {"Right_Shoulder": s, "Right_Elbow": e, "Right_Wrist": w, "Right_Index": k, "Right_Pinky": k}
    # Same arm as the D455 would measure it, 1.4 m away (optionally with an elbow depth error).
    cam = {n: dict(valid=True, visible=True, X_m=p[0], Y_m=p[1], Z_m=p[2] + 1.4 + (depth_error if n == "Right_Elbow" else 0))
           for n, p in pts.items() if n in ("Right_Shoulder", "Right_Elbow", "Right_Wrist")}
    return {"human_arm": {"world_points": {n: dict(x=p[0], y=p[1], z=p[2], visibility=vis)
                                           for n, p in pts.items()},
                          "points": cam}}


def hide_wrist(frame):
    import copy
    f = copy.deepcopy(frame)
    for n in ("Right_Wrist", "Right_Index", "Right_Pinky"):
        f["human_arm"]["world_points"][n]["visibility"] = 0.1
    return f


def make_bus(start=2048):
    bus = Mock()
    state = {m: start for m in (1, 2, 3, 4)}
    bus.positions.side_effect = lambda: dict(state)
    bus.fast_positions.side_effect = lambda: dict(state)
    bus.send_pose.side_effect = lambda pose: state.update(pose)
    return bus, state


class Rig:
    def __init__(self, joints=(3,), **kw):
        self.bus, self.state = make_bus()
        self.t, self.n, self.lines = 0.0, 0, []
        self.c = MirrorControl(self.bus, LIMITS, joints, goal=dict(self.state),
                               clock=lambda: self.t, log=self.lines.append, **kw)

    def run(self, frames, key_at=None, dt=0.07):
        for i, f in enumerate(frames):
            self.n += 1
            f = dict(f, depth={"color_frame_number": self.n})
            self.c.frame(f, ord("g") if key_at == i else 0xFF, self.t, self.t)
            self.t += dt
        return self


class AngleTests(unittest.TestCase):
    def test_angles(self):
        a = world_angles(world(elbow_deg=40, raise_deg=10, yaw_deg=20, wrist_deg=15)["human_arm"]["world_points"])
        self.assertAlmostEqual(a["elbow"], 40, delta=0.5)
        self.assertAlmostEqual(a["shoulder"], 10, delta=0.5)
        self.assertAlmostEqual(abs(a["wrist"]), 15, delta=0.5)
        self.assertIsNotNone(a["base"])

    def test_low_visibility_is_unusable(self):
        self.assertIsNone(world_angles(world(vis=0.2)["human_arm"]["world_points"]))

    def test_wrist_sign_is_consistent_between_straight_and_bent_arm(self):
        signs = {math.copysign(1, world_angles(world(elbow_deg=e, wrist_deg=20)["human_arm"]["world_points"])["wrist"])
                 for e in (0, 5, 17, 18, 30, 40)}
        self.assertEqual(len(signs), 1)

    def test_filter_drops_single_outlier_but_follows_real_move(self):
        f = AngleFilter()
        f.update(90)
        self.assertEqual(f.update(150), "outlier")
        self.assertAlmostEqual(f.value, 90)
        for _ in range(12):
            verdict = f.update(130)
        self.assertEqual(verdict, "ok")
        self.assertAlmostEqual(f.value, 130, delta=1)

    def test_filter_follows_a_fast_continuous_bend(self):
        # Recorded on the bench: elbow 40 -> 92 deg in about one second.
        f = AngleFilter()
        verdicts = [f.update(v) for v in (37.7, 47.6, 68.4, 71.5, 72.9, 83.2, 76.9, 87.7, 92.3)]
        self.assertNotIn("outlier", verdicts)


class AbsoluteTests(IdentityElbow):
    ZERO = {"1": 2048, "2": 1500, "3": 1800, "4": 2048}

    def test_bent_operator_elbow_makes_a_bent_robot_elbow_slowly(self):
        r = Rig(joints=(3,), robot_zero=self.ZERO)
        previous, biggest = r.state[3], 0
        for _ in range(120):
            r.run([world(120)])
            biggest = max(biggest, abs(r.state[3] - previous))
            previous = r.state[3]
        self.assertEqual(r.c.state, "LIVE")
        self.assertAlmostEqual(r.state[3], 1800 + 120 * COUNTS_PER_DEG, delta=2 * COUNTS_PER_DEG)
        self.assertLessEqual(biggest, int(30 * 0.15 * COUNTS_PER_DEG) + 1)  # matched slowly

    def test_absolute_limits_clamp(self):
        r = Rig(joints=(3,), robot_zero=self.ZERO).run([world(170)] * 150)
        self.assertLessEqual(r.state[3], 1800 + int(140 * COUNTS_PER_DEG) + 1)

    def test_shoulder_copies_elevation(self):
        r = Rig(joints=(2,), robot_zero=self.ZERO).run([world(60, raise_deg=30)] * 150)
        self.assertAlmostEqual(r.state[2], 1500 + 30 * COUNTS_PER_DEG, delta=2 * COUNTS_PER_DEG)


class PerJointTests(IdentityElbow):
    def test_hidden_wrist_holds_elbow_but_shoulder_keeps_following(self):
        r = Rig(joints=(2, 3)).run([world(90, raise_deg=0)] * 15)
        elbow = r.state[3]
        r.run([hide_wrist(world(60, raise_deg=20))] * 40)   # 2.8 s with the wrist hidden
        self.assertEqual(r.c.state, "LIVE")
        self.assertAlmostEqual(r.state[2] - 2048, 20 * COUNTS_PER_DEG, delta=2 * COUNTS_PER_DEG)
        self.assertEqual(r.state[3], elbow)

    def test_joint_returning_after_long_gap_catches_up_slowly(self):
        r = Rig(joints=(2, 3), range_deg=90).run([world(90)] * 15)
        r.run([hide_wrist(world(90))] * 30)
        previous, biggest = r.state[3], 0
        for _ in range(60):
            r.run([world(140)])
            biggest = max(biggest, abs(r.state[3] - previous))
            previous = r.state[3]
        self.assertAlmostEqual(r.state[3] - 2048, 50 * COUNTS_PER_DEG, delta=2 * COUNTS_PER_DEG)
        self.assertLessEqual(biggest, int(30 * 0.15 * COUNTS_PER_DEG) + 1)

    def test_joint_unseen_at_resume_is_not_pulled_to_the_start_pose(self):
        r = Rig(joints=(2, 3)).run([world(90)] * 15)
        r.run([world(130)] * 40)
        bent = r.state[3]
        r.run([{"human_arm": {}}] * 20)                     # everything lost: WAIT
        r.run([hide_wrist(world(130))] * 15)                # resumes with the wrist hidden
        self.assertEqual(r.c.state, "LIVE")
        self.assertEqual(r.state[3], bent)


class BaseTests(IdentityElbow):
    def test_elbow_bend_with_heading_drift_does_not_turn_the_base(self):
        # The skeleton heading drifts ~15 deg (median, 14 bench runs) when the elbow bends: the
        # skeleton-only mode absorbs it with its wide band. The depth heading does not drift
        # (test_base_depth.py checks that mode with a drifting skeleton).
        r = Rig(joints=(1, 3), base_depth=False).run([world(40, raise_deg=-20, yaw_deg=0)] * 15)
        self.assertEqual(r.c.state, "LIVE")
        # elbow 40 -> 110 deg quickly while the measured heading drifts 20 deg
        for i in range(10):
            r.run([world(40 + 7 * (i + 1), raise_deg=-20, yaw_deg=2 * (i + 1))])
        self.assertLessEqual(abs(r.state[1] - 2048), 3 * COUNTS_PER_DEG)

    def test_deliberate_swing_turns_the_base_and_settles(self):
        r = Rig(joints=(1, 3)).run([world(60, raise_deg=-20, yaw_deg=0)] * 15)
        for yaw in range(0, 31, 2):
            r.run([world(60, raise_deg=-20, yaw_deg=yaw)] * 2)
        r.run([world(60, raise_deg=-20, yaw_deg=30)] * 60)  # hold still: the band gap closes
        self.assertAlmostEqual(abs(r.state[1] - 2048), 30 * COUNTS_PER_DEG, delta=2.5 * COUNTS_PER_DEG)


    def test_elbow_bend_alone_does_not_change_the_heading(self):
        # Bench 2026-12-16: the shoulder->wrist heading swung ~70 deg between a straight and
        # a bent elbow. The upper-arm heading only depends on the upper arm.
        straight = world_angles(world(10, raise_deg=20, yaw_deg=25)["human_arm"]["world_points"])
        bent = world_angles(world(150, raise_deg=20, yaw_deg=25)["human_arm"]["world_points"])
        self.assertAlmostEqual(straight["base"], 25, delta=0.5)
        self.assertAlmostEqual(bent["base"], 25, delta=0.5)

    def test_hanging_upper_arm_starts_without_base_then_base_joins(self):
        r = Rig(joints=(1, 3)).run([world(90, raise_deg=-88)] * 15)
        self.assertEqual(r.c.state, "LIVE")                 # no heading, but it starts
        self.assertIsNone(r.c.zero["base"])
        r.run([world(90, raise_deg=-20, yaw_deg=0)] * 30)    # upper arm lifted: base joins here
        self.assertEqual(r.c.state, "LIVE")
        self.assertLessEqual(abs(r.state[1] - 2048), 2)      # joining does not move the base
        for yaw in range(0, 25, 2):
            r.run([world(90, raise_deg=-20, yaw_deg=yaw)] * 2)
        r.run([world(90, raise_deg=-20, yaw_deg=24)] * 80)
        self.assertAlmostEqual(r.state[1] - 2048, 24 * COUNTS_PER_DEG, delta=3 * COUNTS_PER_DEG)


    def test_one_stray_frame_cannot_set_a_late_base_zero(self):
        # Review 2026-12-16 (GPT): one odd heading as the base joined became its zero.
        r = Rig(joints=(1, 3)).run([world(90, raise_deg=-88)] * 15)
        self.assertEqual(r.c.state, "LIVE")
        r.run([world(90, raise_deg=-20, yaw_deg=60)])       # a single misleading frame
        r.run([world(90, raise_deg=-20, yaw_deg=0)] * 60)   # then the real, steady heading
        self.assertAlmostEqual(r.c.zero["base"], 0, delta=1)
        self.assertLessEqual(abs(r.state[1] - 2048), 2)


class ObstacleTests(IdentityElbow):
    def test_shoulder_down_deg_still_caps_travel_below_the_start(self):
        r = Rig(joints=(2,), range_deg=45, shoulder_down_deg=15).run([world(60, raise_deg=0)] * 15)
        r.run([world(60, raise_deg=-40)] * 60)
        self.assertGreaterEqual(r.state[2], 2048 - int(15 * COUNTS_PER_DEG))
        r.run([world(60, raise_deg=30)] * 60)               # upward keeps the full range
        self.assertAlmostEqual(r.state[2], 2048 + 30 * COUNTS_PER_DEG, delta=2 * COUNTS_PER_DEG)

    def test_shoulder_stops_at_the_board_line_by_default(self):
        # Bench 2026-12-18 14:01: start 1032, the operator lowered the arm 20-60 deg.
        r = Rig(joints=(2,), range_deg=120, speed_deg=150)
        r.state[2] = 1032
        r.c = arm_mirror.MirrorControl(r.bus, LIMITS, (2,), range_deg=120, speed_deg=150,
                                       goal=dict(r.state), clock=lambda: r.t, log=r.lines.append)
        r.run([world(60, raise_deg=0)] * 15)
        r.run([world(60, raise_deg=-60)] * 60)
        self.assertEqual(r.state[2], arm_mirror.SHOULDER_BOARD_COUNTS)   # 16 deg down, not 15

    def test_higher_start_gets_more_way_down(self):
        r = Rig(joints=(2,), range_deg=120, speed_deg=150)
        r.run([world(60, raise_deg=0)] * 15)                 # start 2048
        r.run([world(60, raise_deg=-60)] * 80)
        self.assertAlmostEqual(r.state[2], 2048 - 60 * COUNTS_PER_DEG, delta=2 * COUNTS_PER_DEG)

    def test_stop_below_the_board_line_holds_without_moving(self):
        # Review 2026-12-18 (GPT) asked to hold at the line; pulling a pushed-down arm back up
        # on S would be a stop that moves. It holds at the reading, never lower.
        bus, state = make_bus()
        state[2] = 1032
        c = MirrorControl(bus, LIMITS, (2,), range_deg=120, goal=dict(state))
        c.goal[2] = 850
        state[2] = 825
        c._hold_here()
        self.assertEqual(c.goal[2], 825)

    def test_lead_clamp_never_carries_a_goal_below_the_board_line(self):
        # Review 2026-12-18 (GPT): at 5 deg/s the lead clamp sent 841 from a motor at 825.
        r = Rig(joints=(2,), range_deg=120, speed_deg=5)
        r.state[2] = 900
        r.c = MirrorControl(r.bus, LIMITS, (2,), range_deg=120, speed_deg=5,
                            goal=dict(r.state), clock=lambda: r.t, log=r.lines.append)
        r.run([world(60, raise_deg=0)] * 15)
        sent = []
        r.bus.send_pose.side_effect = lambda pose: (sent.append(dict(pose)), r.state.update(
            {m: (825 if m == 2 else v) for m, v in pose.items()}))
        r.state[2] = 825
        r.run([world(60, raise_deg=-30)] * 30)
        self.assertTrue(sent)
        self.assertGreaterEqual(min(p[2] for p in sent), arm_mirror.SHOULDER_BOARD_COUNTS)

    def test_start_below_the_board_line_is_not_pushed_up(self):
        bus, state = make_bus()
        state[2] = 831
        c = MirrorControl(bus, LIMITS, (2,), range_deg=120, goal=dict(state))
        self.assertEqual(c.floor[2], 831)

    def test_motor_pushing_against_something_stops_pushing(self):
        # Bench 2026-12-16: the shoulder sat on the board at ~820 while its goal was ~520,
        # until its overload protection cut the torque.
        r = Rig(joints=(2,), range_deg=45, speed_deg=90, shoulder_down_deg=None)
        obstacle = 2048 - int(10 * COUNTS_PER_DEG)
        r.bus.send_pose.side_effect = lambda pose: r.state.update(
            {m: (max(obstacle, v) if m == 2 else v) for m, v in pose.items()})
        r.run([world(60, raise_deg=0)] * 15)
        r.run([world(60, raise_deg=-40)] * 40)
        self.assertIn(2, r.c.blocked)
        self.assertGreaterEqual(r.c.goal[2], obstacle)       # no longer commanded into it
        self.assertLessEqual(r.c.goal[2] - r.state[2], arm_mirror.STALL_BACKOFF + 1)
        r.run([world(60, raise_deg=20)] * 60)                # moving away still works
        self.assertGreater(r.state[2], 2048 + 15 * COUNTS_PER_DEG)


    def _blocked_rig(self, obstacle_deg, drop_first_backoff=False):
        r = Rig(joints=(2,), range_deg=45, speed_deg=90, shoulder_down_deg=None)
        obstacle = 2048 - int(obstacle_deg * COUNTS_PER_DEG)
        sent = []

        def send(pose):
            sent.append(dict(pose))
            if drop_first_backoff and r.c.blocked and len([p for p in sent if p is not None]) and not r.dropped:
                r.dropped = True     # this write never reaches the motor
                return
            r.state.update({m: (max(obstacle, v) if m == 2 else v) for m, v in pose.items()})
        r.dropped = False
        r.bus.send_pose.side_effect = send
        return r, obstacle

    def test_contact_just_short_of_the_goal_is_caught(self):
        # Review 2026-12-16 (GPT): a ~5 deg lag stayed under the main threshold forever.
        r, obstacle = self._blocked_rig(10)
        r.run([world(60, raise_deg=0)] * 15)
        r.run([world(60, raise_deg=-15)] * 60)              # goal ~15 deg down, board at 10
        self.assertIn(2, r.c.blocked)
        self.assertLessEqual(r.c.goal[2] - r.state[2], arm_mirror.STALL_BACKOFF + 1)

    def test_lost_back_off_write_is_sent_again(self):
        r, obstacle = self._blocked_rig(10, drop_first_backoff=True)
        r.run([world(60, raise_deg=0)] * 15)
        r.run([world(60, raise_deg=-40)] * 60)
        self.assertTrue(r.dropped)
        self.assertIn(2, r.c.blocked)
        self.assertEqual(r.state[2], r.c.goal[2])           # the motor got the back-off after all
        self.assertGreater(r.state[2], obstacle)


class OverlapTests(unittest.TestCase):
    @staticmethod
    def image(s, e, w, left=(0.30, 0.40)):
        pts = {"Left_Shoulder": left, "Right_Shoulder": s, "Right_Elbow": e, "Right_Wrist": w}
        return {n: dict(image_x=p[0], image_y=p[1], visible=True) for n, p in pts.items()}

    def test_normal_arm_is_trusted(self):
        from arm_mirror import overlapped
        self.assertEqual(overlapped(self.image((0.55, 0.40), (0.60, 0.60), (0.58, 0.78))), set())

    def test_hand_at_shoulder_holds_elbow(self):
        from arm_mirror import overlapped
        bad = overlapped(self.image((0.55, 0.40), (0.60, 0.60), (0.56, 0.42)))
        self.assertIn("elbow", bad)
        self.assertNotIn("shoulder", bad)

    def test_forearm_toward_camera_holds_elbow(self):
        from arm_mirror import overlapped
        bad = overlapped(self.image((0.55, 0.40), (0.60, 0.60), (0.61, 0.63)))
        self.assertIn("elbow", bad)


class FusionTests(IdentityElbow):
    def test_agreeing_depth_is_fused_and_wild_depth_is_ignored(self):
        f = world(80)
        skel = world_angles(f["human_arm"]["world_points"])
        good = depth_angles(f)
        self.assertAlmostEqual(operator_distance(f), 1.4, delta=0.15)
        fused, src = fuse(skel, good)
        self.assertEqual(src["elbow"], "fused")
        bad_frame = world(80, depth_error=0.25)       # elbow depth hits a far wall edge
        bad = depth_angles(bad_frame)
        fused, src = fuse(skel, bad)
        self.assertIn(src["elbow"], ("world",))
        self.assertAlmostEqual(fused["elbow"], 80, delta=0.5)

    def test_nobody_at_operator_distance_never_engages(self):
        r = Rig()
        far = world(90)
        for p in far["human_arm"]["points"].values():
            p["Z_m"] += 2.0  # 3.4 m away: someone in the background
        r.run([far] * 40)
        self.assertEqual(r.c.state, "WAIT")
        self.assertIn("0.7-2.5", r.c.status)


class MirrorTests(IdentityElbow):
    def test_engages_after_delay_and_follows_elbow(self):
        r = Rig(start_delay=2.0).run([world(90)] * 20)
        self.assertEqual(r.c.state, "WAIT")  # still inside the walk-in delay at 1.4 s
        r.run([world(90)] * 20)
        self.assertEqual(r.c.state, "LIVE")
        r.run([world(110)] * 60)
        self.assertAlmostEqual(r.state[3] - 2048, 20 * COUNTS_PER_DEG, delta=0.1 * 20 * COUNTS_PER_DEG)
        self.assertEqual([r.state[m] for m in (1, 2, 4)], [2048] * 3)

    def test_single_glitch_frames_never_stop_or_move(self):
        r = Rig().run([world(90)] * 15)
        self.assertEqual(r.c.state, "LIVE")
        frames = []
        for i in range(60):
            frames.append(world(150) if i % 5 == 0 else world(90))  # every 5th frame is garbage
        r.run(frames)
        self.assertEqual(r.c.state, "LIVE")
        self.assertLessEqual(abs(r.state[3] - 2048), 3 * COUNTS_PER_DEG)

    def test_short_loss_holds_long_loss_keeps_mapping_and_catches_up_slowly(self):
        r = Rig().run([world(90)] * 15)
        r.run([world(110)] * 40)
        held = r.state[3]
        r.run([{"human_arm": {}}] * 8)          # 0.56 s lost: hold, stay LIVE
        self.assertEqual(r.c.state, "LIVE")
        self.assertEqual(r.state[3], held)
        r.run([{"human_arm": {}}] * 15)         # >1 s: back to WAIT
        self.assertEqual(r.c.state, "WAIT")
        previous, biggest = r.state[3], 0
        for _ in range(80):                     # returns at 60 deg: same mapping as before
            r.run([world(60)])
            biggest = max(biggest, abs(r.state[3] - previous))
            previous = r.state[3]
        self.assertEqual(r.c.state, "LIVE")
        self.assertAlmostEqual(r.state[3] - 2048, -30 * COUNTS_PER_DEG, delta=2 * COUNTS_PER_DEG)
        self.assertLessEqual(biggest, int(30 * 0.15 * COUNTS_PER_DEG) + 1)  # slow catch-up

    def test_repeated_losses_do_not_walk_a_sagging_shoulder_down(self):
        # Bench 2026-12-18 (--joints 3): ID 002 rests ~4 counts below its goal under gravity;
        # each lost frame re-commanded the reading, and the unused shoulder sank 969 -> 837.
        r = Rig()
        r.bus.send_pose.side_effect = lambda pose: r.state.update(
            {m: (v - 4 if m == 2 else v) for m, v in pose.items()})
        r.state[2] -= 4
        r.run([world(90)] * 15)
        self.assertEqual(r.c.state, "LIVE")
        for _ in range(40):
            r.run([{"human_arm": {}}] * 3 + [world(90)] * 5)
        self.assertEqual(r.c.goal[2], 2048)
        self.assertEqual(r.state[2], 2044)

    def test_stop_while_moving_still_holds_where_the_motor_is(self):
        r = Rig()
        r.run([world(90)] * 15)
        r.c.goal[3] = r.state[3] + 100          # a command the motor has not reached yet
        r.c._hold_here()
        self.assertEqual(r.c.goal[3], r.state[3])

    def test_r_maps_a_new_operator_to_where_the_robot_is_without_a_jump(self):
        # Bench 2026-12-18 14:01: operators swapped mid-run kept the first one's mapping,
        # so the next person's relaxed arm read 18-59 deg below the first lock.
        r = Rig(range_deg=90, start_delay=1.0).run([world(90)] * 30)
        self.assertEqual(r.c.state, "LIVE")
        r.run([world(120)] * 40)
        here = r.state[3]
        self.assertGreater(here, 2048 + 20 * COUNTS_PER_DEG)
        r.c.frame(dict(world(60), depth={"color_frame_number": 10**6}), ord("r"), r.t, r.t)
        self.assertEqual((r.c.state, r.c.reason), ("WAIT", "R pressed: recalibrate"))
        r.run([world(60)] * 10)                            # walk-in delay: nothing moves
        self.assertEqual(r.c.state, "WAIT")
        self.assertEqual(r.state[3], here)
        r.run([world(60)] * 20)                            # new person, steady: engages here
        self.assertEqual(r.c.state, "LIVE")
        self.assertEqual(r.state[3], here)
        r.run([world(80)] * 40)                            # their +20 deg moves the robot +20
        self.assertAlmostEqual(r.state[3] - here, 20 * COUNTS_PER_DEG, delta=2 * COUNTS_PER_DEG)

    def _press(self, r, key):
        r.c.frame(dict(world(90), depth={"color_frame_number": 10**6 + r.n}), ord(key), r.t, r.t)
        r.n += 1

    def test_r_after_s_stays_stopped_until_g(self):
        # Review 2026-12-18 (GPT): R must not re-arm an arm the operator stopped.
        r = Rig(start_delay=0.0).run([world(90)] * 15)
        self._press(r, "s")
        self._press(r, "r")
        r.run([world(90)] * 30)
        self.assertEqual(r.c.state, "STOPPED")
        self.assertIsNone(r.c.zero)
        self._press(r, "g")
        r.run([world(60)] * 15)                            # the new person engages here
        self.assertEqual(r.c.state, "LIVE")
        self.assertEqual(r.state[3], 2048)

    def test_r_is_ignored_in_absolute_mode(self):
        r = Rig(robot_zero={2: 2048, 3: 2048, 4: 2048}, start_delay=0.0).run([world(90)] * 40)
        zero = dict(r.c.zero)
        self._press(r, "r")
        self.assertEqual(r.c.zero, zero)
        self.assertEqual(r.c.state, "LIVE")

    def test_r_keeps_the_range_measured_from_the_lock(self):
        r = Rig(range_deg=30, start_delay=0.0).run([world(90)] * 15)
        r.run([world(115)] * 60)                           # +25 of 30
        r.c.frame(dict(world(90), depth={"color_frame_number": 10**6}), ord("R"), r.t, r.t)
        r.run([world(90)] * 15)
        r.run([world(130)] * 60)                           # +40 more: still capped at +30
        self.assertLessEqual(r.state[3], 2048 + int(30 * COUNTS_PER_DEG))

    def test_bench_case_flex_pause_then_extend_comes_back(self):
        # 2026-12-12 19:55: paused with the hand at the shoulder (109 deg), then extended.
        r = Rig(range_deg=45).run([world(75)] * 15)
        r.run([world(100)] * 20)
        r.run([{"human_arm": {}}] * 25)
        r.run([world(109)] * 60)
        r.run([world(40)] * 80)
        self.assertAlmostEqual(r.state[3] - 2048, -35 * COUNTS_PER_DEG, delta=2 * COUNTS_PER_DEG)

    def test_range_is_measured_from_the_first_start_pose(self):
        r = Rig(range_deg=10).run([world(90)] * 15)
        r.run([world(120)] * 80)
        self.assertEqual(r.state[3] - 2048, int(10 * COUNTS_PER_DEG))
        r.run([{"human_arm": {}}] * 20)
        r.run([world(100)] * 80)
        self.assertEqual(r.state[3] - 2048, int(10 * COUNTS_PER_DEG))

    def test_speed_limit(self):
        r = Rig(speed_deg=20).run([world(60)] * 15)
        previous, biggest = r.state[3], 0
        for _ in range(60):
            r.run([world(120)])
            biggest = max(biggest, abs(r.state[3] - previous))
            previous = r.state[3]
        self.assertLessEqual(biggest, int(20 * 0.1 * COUNTS_PER_DEG))

    def test_s_stops_and_only_g_resumes(self):
        r = Rig().run([world(90)] * 15)
        r.run([world(90)], key_at=None)
        r.c.frame(dict(world(90), depth={"color_frame_number": 999}), ord("s"), r.t, r.t)
        r.t += .07
        r.run([world(120)] * 40)
        self.assertEqual(r.c.state, "STOPPED")
        self.assertEqual(r.state[3], 2048)
        r.run([world(120)] * 15, key_at=0)
        self.assertEqual(r.c.state, "LIVE")

    def test_unused_joint_noise_is_ignored(self):
        frames = [world(90, raise_deg=-30, yaw_deg=(60 if i % 2 else -10)) for i in range(40)]
        r = Rig(joints=(3,)).run(frames)
        self.assertEqual(r.c.state, "LIVE")
        self.assertEqual(r.state[1], 2048)

    def test_duplicate_frames_are_ignored(self):
        r = Rig()
        for i in range(30):
            r.c.frame(dict(world(90), depth={"color_frame_number": 7}), 0xFF, r.t, r.t)
            r.t += .07
        self.assertEqual(r.c.state, "WAIT")

    def test_log_lines_are_json(self):
        r = Rig().run([world(90)] * 15 + [world(100)] * 5)
        entries = [json.loads(line) for line in r.lines]
        self.assertTrue(any(e["state"] == "LIVE" for e in entries))
        self.assertIn("raw", entries[-1])

    def test_s_on_a_duplicate_frame_still_stops_and_holds(self):
        r = Rig().run([world(90)] * 15)
        r.run([world(110)] * 3)
        r.c.frame(dict(world(110), depth={"color_frame_number": r.n}), ord("s"), r.t, r.t)  # repeat
        self.assertEqual(r.c.state, "STOPPED")
        held = dict(r.state)
        r.run([world(130)] * 20)
        self.assertEqual(r.state, held)

    def test_first_frame_after_long_loss_does_not_move(self):
        r = Rig().run([world(90)] * 15)
        sends = r.bus.send_pose.call_count
        r.run([{"human_arm": {}}] * 15)          # 1.05 s lost
        r.run([world(110)])
        self.assertEqual(r.c.state, "WAIT")
        moved = [c for c in r.bus.send_pose.call_args_list[sends:] if c.args[0][3] != 2048]
        self.assertEqual(moved, [])

    def test_isolated_small_spike_does_not_move(self):
        r = Rig().run([world(90)] * 15)
        r.run([world(105)] + [world(90)] * 10)
        self.assertLessEqual(abs(r.state[3] - 2048), 3)

    def test_engages_at_six_fps(self):
        r = Rig().run([world(90)] * 12, dt=1 / 6)
        self.assertEqual(r.c.state, "LIVE")

    def test_operator_walking_too_far_holds(self):
        r = Rig().run([world(90)] * 15)
        far = world(120)
        for p in far["human_arm"]["points"].values():
            p["Z_m"] += 1.8
        r.run([far] * 30)
        self.assertNotEqual(r.c.state, "LIVE")
        self.assertLessEqual(abs(r.state[3] - 2048), 3)

    def test_base_yaw_past_180_does_not_reverse(self):
        r = Rig(joints=(1,), range_deg=90, speed_deg=45)
        r.run([world(30, raise_deg=-20, yaw_deg=150)] * 15)
        self.assertEqual(r.c.state, "LIVE")
        last = r.state[1]
        for yaw in range(150, 215, 3):
            r.run([world(30, raise_deg=-20, yaw_deg=yaw)] * 2)
            self.assertGreaterEqual(r.state[1], last - 1)
            last = r.state[1]


class SyncReadTests(unittest.TestCase):
    def test_fast_positions_reads_all_motors_in_one_transaction(self):
        import xm430_arm_demo as x
        present = {1: 2067, 2: 1015, 3: 1993, 4: 2653}
        calls = {"tx": 0, "single": 0}

        class FakeSync:
            def __init__(self, port, packet, address, length):
                self.ids = []
            def addParam(self, motor):
                self.ids.append(motor); return True
            def txRxPacket(self):
                calls["tx"] += 1; return 0
            def isAvailable(self, motor, address, length):
                return motor in self.ids
            def getData(self, motor, address, length):
                return present[motor]
        sdk = Mock(COMM_SUCCESS=0, GroupSyncRead=FakeSync)
        bus = x.ArmBus.__new__(x.ArmBus)
        bus.sdk, bus.port, bus.packet = sdk, Mock(), Mock()

        def single(motor, address, size=1):
            calls["single"] += 1
            return 0
        bus.read_any = single
        for _ in range(5):
            self.assertEqual(bus.fast_positions(), present)
        self.assertEqual(calls["tx"], 5)
        self.assertEqual(calls["single"], 4)  # hardware errors once, not per call


class ElbowCalibrationTests(unittest.TestCase):
    def test_bench_table_expands_skeleton_range(self):
        from arm_mirror import calibrated_elbow
        self.assertAlmostEqual(calibrated_elbow(25), 10.6, places=1)
        self.assertAlmostEqual(calibrated_elbow(85), 137.8, places=1)
        self.assertLess(calibrated_elbow(30), calibrated_elbow(60))
        self.assertLess(calibrated_elbow(60), calibrated_elbow(90))
        self.assertLessEqual(calibrated_elbow(170), 145)

    def test_strong_flexion_now_moves_the_robot(self):
        # Bench: skeleton 89 -> 100 deg while the elbow really folded ~40 deg further.
        from arm_mirror import calibrated_elbow
        self.assertGreater(calibrated_elbow(100) - calibrated_elbow(70), 40)


class ReviewRegressionTests(IdentityElbow):
    """Findings from the 2026-12-12 /team review."""

    def test_hidden_joint_stays_in_slow_catch_up(self):
        r = Rig(joints=(2, 3), range_deg=90).run([world(90)] * 15)
        r.run([hide_wrist(world(90))] * 30)             # elbow gone > 1 s
        r.run([world(140)] * 2)                          # back: catching up
        r.run([hide_wrist(world(140))] * 3)             # hidden again briefly
        self.assertIn("elbow", r.c.catching_up)
        previous, biggest = r.state[3], 0
        for _ in range(10):
            r.run([world(140)])
            biggest = max(biggest, abs(r.state[3] - previous))
            previous = r.state[3]
        self.assertLessEqual(biggest, int(30 * 0.15 * COUNTS_PER_DEG) + 1)

    def test_stop_is_sent_even_if_the_position_read_fails(self):
        r = Rig().run([world(90)] * 15)
        r.run([world(120)] * 5)
        r.bus.fast_positions.side_effect = RuntimeError("read timeout")
        sends = r.bus.send_pose.call_count
        r.c.frame(dict(world(120), depth={"color_frame_number": 99999}), ord("s"), r.t, r.t)
        self.assertEqual(r.c.state, "STOPPED")
        self.assertGreaterEqual(r.bus.send_pose.call_count, sends)  # no exception escaped

    def test_repeated_camera_frame_ends_live(self):
        r = Rig().run([world(90)] * 15)
        for _ in range(25):
            r.t += 0.07
            r.c.frame(dict(world(90), depth={"color_frame_number": r.n}), 0xFF, r.t, r.t)
        self.assertEqual(r.c.state, "WAIT")

    def test_hidden_shoulder_keeps_wrist(self):
        f = world(60, wrist_deg=20)
        f["human_arm"]["world_points"]["Right_Shoulder"]["visibility"] = 0.1
        a = world_angles(f["human_arm"]["world_points"])
        self.assertIsNone(a["elbow"])
        self.assertIsNotNone(a["wrist"])


class ElbowSourceSwitchTests(unittest.TestCase):
    def test_losing_depth_does_not_snap_the_elbow(self):
        from arm_mirror import Fusion, calibrated_elbow
        f = Fusion()
        skel = {"base": 0.0, "shoulder": 0.0, "elbow": 65.0, "wrist": 0.0}
        for _ in range(20):
            with_depth, _ = f(skel, {"elbow": 100.0, "shoulder": 0.0})
        without, _ = f(skel, {})
        self.assertLess(abs(without["elbow"] - with_depth["elbow"]), 3)
        self.assertGreater(with_depth["elbow"], calibrated_elbow(65) + 10)


if __name__ == "__main__":
    unittest.main()
