import sys
import unittest
from pathlib import Path
from types import SimpleNamespace as N

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "vision"))
from human_arm import select_pose
from operator_lock import OperatorLock
from test_arm_mirror import Rig, world


def person(x, y=.55, size=.16):
    """33 pose points; shoulders centred at (x, y), size = shoulder width in picture widths."""
    points = [N(x=x, y=y, visibility=.9, presence=.9) for _ in range(33)]
    for i, dx, dy in ((11, .5, 0), (12, -.5, 0), (13, .8, 1), (14, -.8, 1), (15, 1, 2), (16, -1, 2),
                      (23, .4, 2.2), (24, -.4, 2.2)):
        points[i] = N(x=x + dx * size, y=y + dy * size, visibility=.9, presence=.9)
    return points


OPERATOR, PASSER = person(.44), person(.85, .25, .3)


class OperatorLockTests(unittest.TestCase):
    def setUp(self):
        self.lock, self.t = OperatorLock(select_pose), 0.0

    def see(self, *people, engaged=True, dt=.06):
        self.t += dt
        i = self.lock.choose(N(pose_landmarks=list(people)), self.t, engaged)
        return None if i is None else people[i]

    def start(self):
        for _ in range(5):
            self.see(OPERATOR, engaged=False)

    def test_larger_person_is_ignored_once_started(self):
        self.assertIs(self.see(OPERATOR, PASSER, engaged=False), PASSER)    # before: the largest
        self.start()
        for people in ((OPERATOR, PASSER), (PASSER, OPERATOR)) * 5:
            self.assertIs(self.see(*people), OPERATOR)

    def test_other_person_alone_is_never_taken(self):
        self.start()
        self.see(OPERATOR)
        for _ in range(300):                                 # 18 s
            self.assertIsNone(self.see(PASSER))
        self.assertEqual(self.lock.state, "other person")
        self.assertIs(self.see(OPERATOR, PASSER), OPERATOR)  # back to work without a key

    def test_someone_large_in_front_of_the_operator_is_not_taken(self):
        self.start()
        self.see(OPERATOR)
        self.assertIsNone(self.see(person(.46, .4, .34)))

    def test_operator_may_move_lean_and_turn(self):
        self.start()
        for i in range(40):
            p = person(.44 - .005 * i, .55 - .002 * i, .16 + .0015 * i)
            self.assertIs(self.see(p, PASSER), p)
        turned = person(.25, .47, .22)
        for i in (11, 12):
            turned[i].x = .25 + (.03 if i == 11 else -.03)   # seen from the side
        self.assertIs(self.see(turned), turned)

    def test_operator_comes_back_to_the_chair(self):
        self.start()
        self.see(OPERATOR)
        for i in range(30):
            self.see(person(.44 - .012 * i))                 # walks out on the other side
        for _ in range(40):
            self.assertIsNone(self.see())
        self.assertIs(self.see(OPERATOR), OPERATOR)

    def test_new_operator_after_r(self):
        self.start()
        self.see(OPERATOR)
        new = person(.7)
        self.assertIsNone(self.see(new))
        self.assertIs(self.see(new, engaged=False), new)     # R: mirroring has no operator
        self.assertIs(self.see(new, OPERATOR), new)

    def test_mirroring_tells_when_someone_else_is_ignored(self):
        r = Rig()
        frame = world()
        frame["human_arm"]["operator"] = "other person"
        r.run([frame])
        self.assertIn("press R", r.c.view_issue)


if __name__ == "__main__":
    unittest.main()
