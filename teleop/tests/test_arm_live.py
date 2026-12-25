"""The live picture of the arm in the operator window."""
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "vision"))
from arm_model import BENCH, ArmModel

try:
    import cv2
    import numpy as np
    import arm_live
except ImportError:
    cv2 = None

HOME = {1: 1450, 2: 1950, 3: 2512, 4: 3523}


@unittest.skipIf(cv2 is None, "needs OpenCV")
class ArmLiveTests(unittest.TestCase):
    def live(self, base=0, fingers=180, **pose):
        model = ArmModel.load(BENCH)
        model.set_hand([fingers] * 5, 10)
        pose = {**HOME, 1: 1450 + round(base * 4096 / 360), **pose}
        return SimpleNamespace(model=model, present=pose, goal=pose, home=HOME, limits={1: (793, 2109)}, state="LIVE")

    def middle(self, live):
        """Where the hand is in the picture."""
        place = dict(arm_live.bodies(live.model, live.present, HOME))["hand"]
        return arm_live._project([(place @ np.array((.13, 0, 0, 1)))[:3]], 480, 420)[0][0]

    def test_left_is_left_and_up_is_up(self):
        left, straight, right = (self.middle(self.live(base)) for base in (45, 0, -45))
        self.assertLess(left[0] + 60, straight[0])
        self.assertGreater(right[1], straight[1])
        self.assertLess(self.middle(SimpleNamespace(**{**vars(self.live()), "present": {**HOME, 3: 2100}}))[1], straight[1] - 20)

    def test_the_joints_are_where_the_measured_model_has_them(self):
        for base, pose in ((0, HOME), (40, {**HOME, 2: 1800, 3: 2300}), (-50, {**HOME, 4: 3200})):
            live = self.live(base)
            live.present = {**pose, 1: 1450 + round(base * 4096 / 360)}
            at = dict(arm_live.bodies(live.model, live.present, HOME))["hand"][:3, 3]
            out, up = live.model.points(live.present)["wrist"]
            self.assertAlmostEqual(float(np.hypot(at[0], at[1])), out, places=6)
            self.assertAlmostEqual(float(at[2]), up, places=6)

    def test_every_pose_is_drawn_and_a_fist_looks_different(self):
        for size in ((320, 336), (500, 420)):
            for base in (-58, 0, 58):
                self.assertEqual(arm_live.picture(self.live(base), size).shape, (size[1], size[0], 3))
        self.assertTrue((arm_live.picture(self.live(), (320, 336)) != arm_live.picture(self.live(fingers=0), (320, 336))).any())

    def test_without_its_parts_there_is_no_picture_and_no_error(self):
        with patch.object(arm_live, "_parts", side_effect=OSError):
            self.assertIsNone(arm_live.picture(self.live(), (320, 336)))


if __name__ == "__main__":
    unittest.main()
