import math
from pathlib import Path
import sys
import unittest
from unittest.mock import Mock

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from arm_mirror import COUNTS_PER_DEG, MirrorControl, human_angles


def point(xyz):
    return dict(valid=True, X_m=xyz[0], Y_m=xyz[1], Z_m=xyz[2])


def arm_frame(elbow_deg=90.0, raise_deg=0.0, yaw_deg=0.0, palm=True):
    """Right arm with the upper arm raised `raise_deg` above horizontal, pointing at the camera."""
    s = [0.0, 0.0, 1.5]
    up = math.radians(raise_deg)
    yaw = math.radians(yaw_deg)
    u = [0.3 * math.cos(up) * math.sin(yaw), -0.3 * math.sin(up), -0.3 * math.cos(up) * math.cos(yaw)]
    e = [s[i] + u[i] for i in range(3)]
    # Forearm bends upward (toward -Y) by the elbow flexion angle within the vertical plane.
    total = up + math.radians(elbow_deg)
    f = [0.25 * math.cos(total) * math.sin(yaw), -0.25 * math.sin(total), -0.25 * math.cos(total) * math.cos(yaw)]
    w = [e[i] + f[i] for i in range(3)]
    p = [w[i] + 0.08 * f[i] / 0.25 for i in range(3)]
    points = {"Right_Shoulder": point(s), "Right_Elbow": point(e), "Right_Wrist": point(w)}
    arm = dict(points=points, arms={"Right": {"valid": True}})
    return {"human_arm": dict(arm, stabilized=arm),
            "depth": {"points": {"Palm": point(p) if palm else {"valid": False}}}}


def make_bus(start=2048):
    bus = Mock()
    state = {m: start for m in (1, 2, 3, 4)}
    bus.positions.side_effect = lambda: dict(state)
    bus.enable.side_effect = lambda s, limits: dict(s)

    def send(pose):
        state.update(pose)
    bus.send_pose.side_effect = send
    return bus, state


CLOCK = [0.0]
NUMBER = [0]


def mirror(bus, limits, **kw):
    return MirrorControl(bus, limits, clock=lambda: CLOCK[0], **kw)


def drive(control, frames, start_t=0.0, key_at=None):
    t = start_t
    for i, frame in enumerate(frames):
        key = ord("g") if key_at == i else 0xFF
        NUMBER[0] += 1
        frame = dict(frame, depth=dict(frame.get("depth", {}), color_frame_number=NUMBER[0]))
        CLOCK[0] = t
        control.frame(frame, key, t, t)
        t += 0.05
    return t


class ArmMirrorTests(unittest.TestCase):
    def test_angles(self):
        a = human_angles(arm_frame(elbow_deg=90, raise_deg=10, yaw_deg=20))
        self.assertAlmostEqual(a["elbow"], 90, delta=0.5)
        self.assertAlmostEqual(a["shoulder"], 10, delta=0.5)
        self.assertIsNotNone(a["base"])
        self.assertAlmostEqual(a["wrist"], 0, delta=0.5)
        self.assertIsNone(human_angles({"human_arm": {"arms": {"Right": {"valid": False}}}}))

    def test_g_engages_and_elbow_follows_within_limits(self):
        bus, state = make_bus()
        limits = {m: (0, 4095) for m in (1, 2, 3, 4)}
        c = mirror(bus, limits, joints=(3,), range_deg=30, speed_deg=20)
        t = drive(c, [arm_frame(90)] * 8, key_at=7)
        self.assertTrue(c.active)
        bus.enable.assert_called_once()
        # Bend the elbow 20 deg further and hold for 3 s.
        drive(c, [arm_frame(110)] * 60, start_t=t)
        self.assertAlmostEqual(state[3] - 2048, 20 * COUNTS_PER_DEG, delta=0.15 * 20 * COUNTS_PER_DEG)
        for m in (1, 2, 4):
            self.assertEqual(state[m], 2048)  # disabled joints hold

    def test_range_and_speed_limits(self):
        bus, state = make_bus()
        limits = {m: (0, 4095) for m in (1, 2, 3, 4)}
        c = mirror(bus, limits, joints=(3,), range_deg=10, speed_deg=20)
        t = drive(c, [arm_frame(60)] * 8, key_at=7)
        previous = state[3]
        biggest = 0
        for i in range(80):
            t = drive(c, [arm_frame(60 + min(30, i))], start_t=t)
            biggest = max(biggest, abs(state[3] - previous))
            previous = state[3]
        self.assertLessEqual(biggest, round(20 * 0.1 * COUNTS_PER_DEG))
        self.assertLessEqual(abs(state[3] - 2048), round(10 * COUNTS_PER_DEG))

    def test_lost_arm_pauses_and_needs_g(self):
        bus, state = make_bus()
        limits = {m: (0, 4095) for m in (1, 2, 3, 4)}
        c = mirror(bus, limits)
        t = drive(c, [arm_frame(90)] * 8, key_at=7)
        lost = {"human_arm": {"arms": {"Right": {"valid": False}}}}
        t = drive(c, [lost] * 10, start_t=t)
        self.assertFalse(c.active)
        sends = bus.send_pose.call_count
        drive(c, [arm_frame(120)] * 20, start_t=t)
        self.assertEqual(bus.send_pose.call_count, sends)  # no motion until G

    def test_jump_pauses(self):
        bus, _ = make_bus()
        limits = {m: (0, 4095) for m in (1, 2, 3, 4)}
        c = mirror(bus, limits)
        t = drive(c, [arm_frame(90)] * 8, key_at=7)
        drive(c, [arm_frame(140)], start_t=t)
        self.assertFalse(c.active)

    def test_moving_arm_cannot_engage(self):
        bus, _ = make_bus()
        limits = {m: (0, 4095) for m in (1, 2, 3, 4)}
        c = mirror(bus, limits)
        drive(c, [arm_frame(60 + 3 * i) for i in range(8)], key_at=7)
        self.assertFalse(c.active)
        bus.enable.assert_not_called()


    def test_duplicate_frames_are_ignored(self):
        bus, _ = make_bus()
        limits = {m: (0, 4095) for m in (1, 2, 3, 4)}
        c = mirror(bus, limits)
        frame = dict(arm_frame(90))
        frame["depth"] = dict(frame["depth"], color_frame_number=7)
        for i in range(10):
            CLOCK[0] = i * .05
            c.frame(frame, ord("g") if i == 9 else 0xFF, i * .05, i * .05)
        self.assertFalse(c.active)  # one frame repeated is not a steady pose

    def test_missing_palm_holds_wrist(self):
        bus, state = make_bus()
        limits = {m: (0, 4095) for m in (1, 2, 3, 4)}
        c = mirror(bus, limits, joints=(4,))
        t = drive(c, [arm_frame(40)] * 8, key_at=7)
        t = drive(c, [arm_frame(40)] * 2, start_t=t)
        bent = arm_frame(40)
        bent["depth"]["points"]["Palm"]["Z_m"] += 0.03  # palm bent within the arm plane
        t = drive(c, [bent] * 4, start_t=t)
        moved = state[4]
        self.assertNotEqual(moved, 2048)
        drive(c, [arm_frame(40, palm=False)] * 6, start_t=t)
        self.assertEqual(state[4], moved)  # no palm: wrist holds, does not keep moving

    def test_valid_frame_after_long_loss_needs_g(self):
        bus, _ = make_bus()
        limits = {m: (0, 4095) for m in (1, 2, 3, 4)}
        c = mirror(bus, limits)
        t = drive(c, [arm_frame(90)] * 8, key_at=7)
        sends = bus.send_pose.call_count
        drive(c, [arm_frame(150)], start_t=t + 0.3)  # 0.35 s later, no invalid frames in between
        self.assertFalse(c.active)
        self.assertEqual(bus.send_pose.call_count, sends)

    def test_base_crossing_180_does_not_reverse(self):
        bus, state = make_bus()
        limits = {m: (0, 4095) for m in (1, 2, 3, 4)}
        c = mirror(bus, limits, joints=(1,), range_deg=90, speed_deg=45)
        t = drive(c, [arm_frame(30, yaw_deg=170)] * 8, key_at=7)
        last = state[1]
        for yaw in list(range(170, 190, 2)) * 1:
            t = drive(c, [arm_frame(30, yaw_deg=yaw)] * 3, start_t=t)
            self.assertGreaterEqual((state[1] - last) * 1, -1)
            last = state[1]
        self.assertGreater(state[1], 2048)

    def test_prelocked_countdown_then_engages_without_enable(self):
        bus, state = make_bus()
        limits = {m: (0, 4095) for m in (1, 2, 3, 4)}
        c = mirror(bus, limits, joints=(3,), goal=dict(state), countdown=5.0)
        t = drive(c, [arm_frame(90)] * 3, key_at=0)   # G pressed
        self.assertFalse(c.active)
        self.assertIn("Starting", c.status)
        t = drive(c, [arm_frame(90)] * 110, start_t=t)  # 5.5 s of steady arm
        self.assertTrue(c.active)
        bus.enable.assert_not_called()
        drive(c, [arm_frame(110)] * 60, start_t=t)
        self.assertGreater(state[3], 2048 + 150)

    def test_auto_start_waits_for_tracked_still_arm(self):
        bus, state = make_bus()
        limits = {m: (0, 4095) for m in (1, 2, 3, 4)}
        c = mirror(bus, limits, joints=(3,), goal=dict(state), countdown=5.0, auto_start=True)
        lost = {"human_arm": {"arms": {"Right": {"valid": False}}}}
        t = drive(c, [lost] * 400)                      # 20 s with nobody in view
        self.assertFalse(c.active)
        self.assertIn("Waiting", c.status)
        t = drive(c, [arm_frame(90)] * 20, start_t=t)  # then a steady arm appears
        self.assertTrue(c.active)

    def test_unused_joint_jump_does_not_stop_or_disarm(self):
        bus, state = make_bus()
        limits = {m: (0, 4095) for m in (1, 2, 3, 4)}
        c = mirror(bus, limits, joints=(3,), goal=dict(state), countdown=0.5, auto_start=True)
        frames = [arm_frame(90, raise_deg=-30, yaw_deg=(60 if i % 2 else -10)) for i in range(40)]
        drive(c, frames)  # base reading flips 70 deg every frame; elbow steady
        self.assertTrue(c.active)


if __name__ == "__main__":
    unittest.main()
