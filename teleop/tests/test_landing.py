"""The hand must not fall on the table (arm over the top, bench 2026-12-23 16:16)."""
import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import arm_side
from arm_mirror import FALL_SPEED, MirrorControl
from arm_model import BENCH, CLEAR as LOWEST, GOOD_START, ArmModel
from test_arm_mirror import Rig, world

MODEL = ArmModel(**json.loads(BENCH.read_text())["values"], measured=True)      # the lab arm
START = {1: 1450, **GOOD_START}
DT = .045


class LandingTests(unittest.TestCase):
    def fly(self, move, joints=(2,), model=MODEL, start=START, frames=150):
        """Heights over time for an operator pose move(i); the motors follow within one frame."""
        r = Rig(joints=joints)
        r.state.update(start)
        r.c = MirrorControl(r.bus, {m: (0, 4095) for m in start}, joints, arm_side.signs("over"), range_deg=120,
                            speed_deg=150, goal=dict(start), clock=lambda: r.t, log=r.lines.append, model=model)
        r.bus.send_pose.side_effect = lambda p: r.state.update(
            {m: r.state[m] + max(-90, min(90, v - r.state[m])) for m, v in p.items()})
        r.run([move(0)] * 20)
        self.assertEqual(r.c.state, "LIVE")
        z = [MODEL.height(r.state)]
        for i in range(frames):
            r.run([move(i)], dt=DT)
            z.append(MODEL.height(r.state))
        return r, z

    def test_sudden_drop_is_slow_and_stops_above_the_table(self):
        drops = {"shoulder": ((2,), lambda i: world(60, raise_deg=-min(45, i * 7))),
                 "elbow": ((3,), lambda i: world(max(5, 60 - i * 7))),
                 "both": ((2, 3), lambda i: world(max(5, 60 - i * 7), raise_deg=-min(45, i * 7)))}
        for name, (joints, move) in drops.items():
            with self.subTest(name):
                r, z = self.fly(move, joints)
                self.assertGreater(max(a - b for a, b in zip(z, z[1:])) / DT, .05)      # it does come down
                self.assertLess(max(a - b for a, b in zip(z, z[1:])) / DT, FALL_SPEED + .03)
                self.assertGreaterEqual(min(z), LOWEST - .003)
                self.assertEqual((r.c.state, r.c.fault), ("LIVE", None))
                self.assertTrue(any(json.loads(line).get("landing") for line in r.lines))

    def test_it_was_a_fall_before(self):
        _, z = self.fly(lambda i: world(60, raise_deg=-min(45, i * 7)), model=None)
        self.assertGreater(max(a - b for a, b in zip(z, z[1:])) / DT, .5)
        self.assertLess(min(z), 0)

    def test_going_up_is_not_slowed_and_works_from_the_lowest_point(self):
        low = {1: 1450, 2: 1775, 3: 2600, 4: 3300}
        up = lambda i: world(60, raise_deg=min(40, i * 5))
        _, with_guard = self.fly(up, start=low, frames=40)
        _, without = self.fly(up, start=low, frames=40, model=None)
        free = sum(z < .11 for z in without)             # above that the shoulder reaches its upper limit
        self.assertGreater(free, 5)
        self.assertEqual(with_guard[:free], without[:free])
        self.assertGreater(with_guard[-1], .1)

    def test_base_still_turns_at_the_lowest_point(self):
        low = {1: 1450, 2: 1775, 3: 2600, 4: 3300}
        r, z = self.fly(lambda i: world(60, raise_deg=-min(40, i * 5), yaw_deg=min(30, i * 3)), (1, 2), start=low)
        self.assertGreater(abs(r.state[1] - 1450), 150)
        self.assertGreaterEqual(min(z), LOWEST - .01)


class SagTests(unittest.TestCase):
    """The shoulder rests below its goal under the arm's weight (bench 2026-12-23 17:34: 16-18 counts)."""

    def rig(self, joints=(3,), sag=18):
        r = Rig(joints=joints)
        r.state.update(START)
        r.c = MirrorControl(r.bus, {m: (0, 4095) for m in START}, joints, arm_side.signs("over"), range_deg=120,
                            speed_deg=150, goal=dict(START), clock=lambda: r.t, log=r.lines.append, model=MODEL)
        r.bus.send_pose.side_effect = lambda p: r.state.update({m: v - (sag if m == 2 else 0) for m, v in p.items()})
        r.bus.send_pose(dict(START))
        r.run([world(60)] * 20)
        self.assertEqual(r.c.state, "LIVE")
        return r

    def test_lost_frames_do_not_lower_the_shoulder(self):
        for sag in (18, 34):
            r = self.rig(sag=sag)
            for _ in range(15):
                r.run([{}] * 3 + [world(60)] * 4, dt=.05)
            self.assertEqual(r.c.goal[2], START[2])

    def test_stop_while_rising_stops_at_the_reading(self):
        r = self.rig(joints=(2,), sag=30)
        r.c.model = None
        for i in range(8):
            r.run([world(60, raise_deg=i * 4)], dt=.05)
        r.c.raised_at = r.t
        r.c.frame(world(60), ord("s"), r.t, r.t)
        self.assertEqual(r.c.state, "STOPPED")
        self.assertEqual(r.c.goal[2], r.c.present[2])

    def test_sagging_arm_keeps_its_distance_from_the_table(self):
        r = self.rig()
        for i in range(80):
            r.run([world(max(0, 60 - i * 3))], dt=.05)
        self.assertLess(MODEL.height(r.state), LOWEST + .01)      # it did come down to the limit
        self.assertGreaterEqual(MODEL.height(r.state), LOWEST - .002)
        self.assertIn("table", r.c.edge)


if __name__ == "__main__":
    unittest.main()
