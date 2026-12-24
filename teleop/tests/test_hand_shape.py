import json
import math
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import arm_model as am
from hand_link import HandLink, MirrorWithHand

DATA = json.loads(am.BENCH.read_text())
OPEN, FIST = [180] * 5, [0] * 5
START = {1: 1450, **am.GOOD_START}
BLOCKED = (({1: 1545, 2: 1774, 3: 2380, 4: 3438}, {1: 1553, 2: 1727, 3: 2374, 4: 3431}),      # goal, present
           ({1: 1102, 2: 1822, 3: 2545, 4: 3312}, {1: 1105, 2: 1775, 3: 2539, 4: 3324}))


def model(fingers=None, wrist=None):
    m = am.ArmModel(**DATA["values"], measured=True)
    m.set_hand(fingers, wrist)
    return m


def shaped(fingers, wrist):
    return model().shaped(fingers, wrist)


def lowest_allowed(m):
    """Lowest height of the hand's line, hand about level, that the limits allow."""
    best = 1
    for s in range(1600, 2000, 25):
        for e in range(2300, 2800, 25):
            for w in range(3000, 3900, 50):
                p = {1: 0, 2: s, 3: e, 4: w}
                q = m.points(p)
                if abs(q["tips"][1] - q["wrist"][1]) < .03 and not m.blocked(p):
                    best = min(best, q["palm"][1])
    return best


class Port:
    in_waiting = 0

    def write(self, data):
        self.last = data
        return len(data)


class HandShapeTests(unittest.TestCase):
    def test_open_and_palm_down_is_the_hand_that_was_measured(self):
        poses = [t["pose"] for t in DATA["touches"]] + [DATA["palm_touch"]["pose"]]
        for pose in ({int(k): v for k, v in p.items()} for p in poses):
            for wrist in (None, 0, 180):
                self.assertAlmostEqual(shaped(OPEN, wrist).height(pose), model().height(pose), delta=.001)

    def test_bent_fingers_reach_below_the_palm(self):
        half = [60] * 5
        self.assertLess(shaped(half, 0).height(START), shaped(OPEN, 0).height(START) - .01)
        self.assertAlmostEqual(shaped(half, 90).height(START), shaped(OPEN, 90).height(START), delta=.012)

    def test_the_limits_leave_room_for_a_fist_however_open_the_hand_is(self):
        # 2026-12-24: a flat hand could go down to where closing it pushed the fingers into the table.
        for wrist in (0, 10, 90):
            for v in (180, 120, 60, 0):
                m = model([v] * 5, wrist)
                self.assertEqual(m.height(START), model(FIST, wrist).height(START))
                for shut in range(0, 181, 10):
                    self.assertGreaterEqual(shaped([shut] * 5, wrist).height(START), m.height(START) - 1e-9)

    def test_cup_can_be_taken_lower_with_the_palm_sideways(self):
        side, down = lowest_allowed(model([60] * 5, 90)), lowest_allowed(model([60] * 5, 0))
        self.assertLess(side, .085)
        self.assertGreater(down, side + .01)

    def test_height_changes_smoothly_with_the_hand(self):
        for fixed in (0, 90, 135):
            last = None
            for v in range(180, -1, -4):
                z = shaped([v] * 5, fixed).height(START)
                self.assertTrue(last is None or abs(z - last) < .008, (fixed, v, z, last))
                last = z
        for v in range(0, 180, 4):
            self.assertLess(abs(shaped([60] * 5, v).height(START) - shaped([60] * 5, v + 4).height(START)), .008)

    def test_every_part_of_the_hand_is_covered(self):
        import hand_shape as hs
        m = model()
        for wrist in range(0, 181, 15):
            for v in (0, 40, 90, 140, 180):
                reach = max(n for _, n in hs.low_points([v] * 5, wrist, m.hand)) if v < 180 else None
                turn = math.radians(min(wrist, 180 - wrist))
                for s in hs.SIDES:
                    for _, n in hs.finger(v, m.hand):
                        if reach is not None:
                            self.assertLessEqual(n * math.cos(turn) + abs(s) * math.sin(turn), reach + 1e-9)


class HandGuardTests(unittest.TestCase):
    def rig(self, pose, wrist):
        link = HandLink(Port(), wrist=True, wrist_cal=dict(palm=0, back=180, neutral=90), wrist_fixed=wrist)
        arm = SimpleNamespace(model=model(), goal=dict(pose), present=dict(pose), state="LIVE", tracking="LIVE",
                              frame=lambda *a: None)
        return MirrorWithHand(arm, link), link, arm

    def close(self, both, value=0, start=1, n=60):
        for i in range(start, start + n):
            both.frame(dict(targets=dict(timestamp_ms=i * 60, fingers=dict(valid=True, targets_0_180=[value] * 5),
                                         wrist={})), 255, i * .06, i * .06)

    def low(self, wrist):
        m = shaped(OPEN, wrist)                     # by a flat hand: lower than the arm itself goes
        return min(({1: 0, 2: s, 3: 2600, 4: 3300} for s in range(1600, 2000, 5)),
                   key=lambda p: abs(m.height(p) - m.clear - .002))

    def test_palm_down_near_the_table_the_fingers_wait(self):
        both, link, arm = self.rig(self.low(0), 0)
        self.close(both)
        self.assertGreater(min(link.fingers[1:]), 60)
        self.assertGreaterEqual(shaped(link.fingers, 0).height(arm.goal), am.FINGER_CLEAR - .0011)
        self.assertIn("raise your arm", link.status)
        arm.goal = arm.present = dict(START)                    # higher up they close
        self.close(both, start=100)
        self.assertEqual(max(link.fingers), 0)
        self.assertIn("HAND LIVE", link.status)

    def test_a_fist_closes_where_grasps_stayed_half_open(self):
        # 2026-12-24 18:52 (59.4 s) and 18:54 (115.6 s): full fists of the operator, the fist 1.7 and 0.8 cm up.
        for goal, now in BLOCKED:
            self.assertLess(model(OPEN, 10).height(now), am.CLEAR)       # the arm does not go down there any more
            both, link, arm = self.rig(START, 10)
            up = {**goal, 2: goal[2] + 40}
            self.assertGreater(model(OPEN, 10).height(up), am.CLEAR)
            arm.goal, arm.present = up, {**now, 2: now[2] + 40}
            self.close(both)
            self.assertEqual(max(link.fingers), 0)

    def test_one_finger_without_room_does_not_stop_the_others(self):
        both, link, arm = self.rig(START, 0)
        link.fits = lambda fingers, wrist: fingers[2] >= 100       # the middle finger has no room
        self.close(both)
        self.assertEqual([link.fingers[i] for i in (1, 3, 4)], [0, 0, 0])
        self.assertGreaterEqual(link.fingers[2], 100)
        self.assertIn("raise your arm", link.status)

    def test_the_thumb_does_not_close_alone(self):
        both, link, arm = self.rig(START, 0)
        link.fits = lambda fingers, wrist: min(fingers[1:]) >= 100
        self.close(both)
        self.assertGreaterEqual(link.fingers[0], min(link.fingers[1:]) - 30)
        link.fits = lambda fingers, wrist: True
        self.close(both, value=180, start=100)                     # and all open again
        self.assertEqual(min(link.fingers), 180)

    def test_turning_the_hand_keeps_the_full_distance(self):
        m = model([60] * 5, 90)
        pose = min(({1: 0, 2: s, 3: 2600, 4: 3300} for s in range(1600, 2000, 5)),
                   key=lambda p: abs(model([60] * 5, 60).height(p) - .017))
        self.assertFalse(m.hand_fits([pose], [60] * 5, 60))
        self.assertFalse(m.hand_fits([pose], OPEN, 60))            # a flat hand could not close there
        self.assertTrue(model(OPEN, 60).hand_fits([pose], [90] * 5, 60))

    def test_palm_sideways_the_hand_closes_at_the_table(self):
        both, link, arm = self.rig(self.low(90), 90)
        self.close(both)
        self.assertLess(max(link.fingers[1:]), 20)

    def test_closing_counts_joints_still_on_their_way(self):
        both, link, arm = self.rig(START, 0)
        arm.present, arm.goal = {1: 0, 2: 1857, 3: 2437, 4: 3503}, {1: 0, 2: 1840, 3: 2501, 4: 3476}
        arm.model.set_hand([95] * 5, 0)
        between = {1: 0, 2: 1840, 3: 2501, 4: 3503}
        closed = shaped([80] * 5, 0)
        self.assertGreater(min(closed.height(arm.present), closed.height(arm.goal)), am.FINGER_CLEAR - .001)
        self.assertLess(closed.height(between), am.FINGER_CLEAR - .001)
        self.assertFalse(both._fits([80] * 5, 0))

    def test_opening_is_never_refused(self):
        both, link, arm = self.rig(START, 0)
        self.close(both)
        arm.goal = arm.present = self.low(0)                    # e.g. let down with a closed hand
        self.assertLess(arm.model.height(arm.goal), arm.model.clear)
        self.close(both, value=180, start=100)
        self.assertEqual(min(link.fingers), 180)

    def test_keys_turn_the_fixed_wrist_and_save_it(self):
        both, link, arm = self.rig(START, 90)
        saved = []
        both.save_wrist = saved.append
        frame = lambda i: dict(targets=dict(timestamp_ms=i * 60, wrist={},
                                            fingers=dict(valid=True, targets_0_180=[180] * 5)))
        for i, key in enumerate([255, 255] + [ord("j")] * 3 + [255] * 20):
            both.frame(frame(i + 1), key, i * .06, i * .06)
        self.assertEqual((saved, link.wrist_value, arm.model.wrist_turn), ([80, 70, 60], 60, 60))
        for i in range(30, 60):
            both.frame(frame(i), ord("K"), i * .06, i * .06)
        self.assertEqual(saved[-1], 180)                       # stops at the end stop, saved once
        self.assertEqual(saved.count(180), 1)
        both.save_wrist = lambda v: (_ for _ in ()).throw(OSError("full"))
        both.frame(frame(70), ord("j"), 4.2, 4.2)              # a failed save does not end the run
        self.assertEqual(link.wrist_fixed, 170)

    def test_keys_do_nothing_when_the_wrist_follows(self):
        both, link, arm = self.rig(START, None)
        both.frame({}, ord("j"), 1, 1)
        self.assertIsNone(link.wrist_fixed)

    def test_low_down_the_hand_does_not_turn_into_the_table(self):
        both, link, arm = self.rig(self.low(90), 90)
        arm.model.set_hand([60] * 5, 90)
        link.fingers = [60] * 5
        for i in range(1, 40):
            both.frame(dict(targets=dict(timestamp_ms=i * 60, wrist={}, fingers=dict(valid=True, targets_0_180=[60] * 5))),
                       ord("j") if i < 10 else 255, i * .06, i * .06)
        self.assertGreaterEqual(shaped(link.fingers, link.wrist_value).height(arm.goal), arm.model.clear - .0011)
        self.assertGreater(link.wrist_value, 60)

    def test_without_a_model_nothing_changes(self):
        link = HandLink(Port(), wrist=False)
        both = MirrorWithHand(SimpleNamespace(state="LIVE", tracking="LIVE", goal=START, present=None,
                                              frame=lambda *a: None), link)
        self.close(both)
        self.assertEqual(max(link.fingers), 0)


if __name__ == "__main__":
    unittest.main()
