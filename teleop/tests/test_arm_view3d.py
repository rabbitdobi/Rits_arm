import copy
import json
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

from test_arm_mirror import Rig, world

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "vision"))
import arm_model as am

try:
    import cv2
except ImportError:
    cv2 = None
if cv2 is not None:
    import numpy as np
    import arm_view3d as v3
    import dashboard_thread as dt
    import mirror_view as mv

MODEL = am.ArmModel(**json.loads(am.BENCH.read_text())["values"], measured=True)
START = {1: 1450, **am.GOOD_START}


@unittest.skipIf(cv2 is None, "OpenCV required to draw the arm")
class RobotViewTests(unittest.TestCase):
    def setUp(self):
        self.rig = Rig(joints=(1, 2, 3, 4)).run([world(60)] * 18)
        self.arm = world(60)["human_arm"]
        for i, p in enumerate(self.arm["points"].values()):
            p.update(image_x=.2 + i * .12, image_y=.6 - i * .1)
        self.live = dt.snapshot(self.rig.c)
        self.live.model, self.live.home = copy.copy(MODEL), dict(START)
        self.live.present, self.live.goal = dict(START), dict(START)

    def render(self):
        with patch.object(cv2, "putText", wraps=cv2.putText) as draw:
            out = mv.render_mirror(np.zeros((480, 640, 3), np.uint8), self.arm, self.live, 19, 0)
        return out, [c.args[1] for c in draw.call_args_list]

    def test_panel_is_added_and_the_rest_stays_the_same(self):
        out, text = self.render()
        self.assertEqual(out.shape, (608, 1184 + v3.WIDTH, 3))
        self.assertNotIn("3D view failed", text)
        self.assertIn("motor readings", text)
        self.assertIn(f"{MODEL.height(START) * 100:.1f} cm", text)
        self.live.model = None                       # the arm as it was mounted before: no model
        old, _ = self.render()
        self.assertEqual(old.shape, (608, 1184, 3))
        np.testing.assert_array_equal(out[:, :1184], old)

    def test_follows_the_motors_not_the_goal(self):
        first, _ = self.render()
        self.live.present = {**START, 1: 1650}
        moved, _ = self.render()
        self.assertGreater(np.count_nonzero(first != moved), 5000)

    def test_drawn_joints_are_where_the_model_puts_them(self):
        for pose in (START, {1: 1450, 2: 1725, 3: 2575, 4: 3250}):
            p, parts = MODEL.points(pose), v3.solids(MODEL, pose)
            discs = [points.mean(axis=0) for points, _, colour in parts if colour == v3.ORANGE]
            for disc, at in zip(discs, ((0, MODEL.shoulder), p["elbow"], p["wrist"])):
                np.testing.assert_allclose(disc[[0, 2]], at, atol=1e-9)
            ends = np.concatenate([points for points, _, _ in parts])
            reach = np.linalg.norm(ends[:, [0, 2]] - p["tips"], axis=1).min()
            self.assertLess(reach, .01)              # open fingers end at the fingertips

    def test_says_when_the_reading_is_old_or_missing(self):
        self.live.state = "STOPPED"
        self.assertIn("last reading", self.render()[1])
        self.live.present = None
        self.assertIn("goal, no reading yet", self.render()[1])

    def test_any_pose_can_be_drawn(self):
        rng = np.random.default_rng(1)
        for _ in range(150):
            self.live.present = {m: int(v) for m, v in zip((1, 2, 3, 4), rng.integers(0, 4096, 4))}
            self.live.model.set_hand([int(v) for v in rng.integers(0, 181, 5)], int(rng.integers(0, 181)))
            self.assertNotIn("3D view failed", self.render()[1])

    def test_a_fault_in_the_drawing_does_not_stop_the_arm(self):
        with patch.object(v3, "_draw", side_effect=RuntimeError("broken")):
            out, text = self.render()                # an exception here would count as a dead display
        self.assertIn("3D view failed", text)
        self.assertIn("LIVE", text)

    def test_drawing_never_touches_the_motors(self):
        self.rig.c.model = MODEL
        before = list(self.rig.bus.mock_calls)
        painter = dt.DashboardThread()
        self.addCleanup(painter.thread.join, 10)
        self.addCleanup(painter.close)
        painter.submit(np.zeros((480, 640, 3), np.uint8), self.arm, self.rig.c, 10, 0.0, True, "Camera")
        self.assertEqual(painter.latest(5).shape[1], 1184 + v3.WIDTH)
        self.assertEqual(before, self.rig.bus.mock_calls)


if __name__ == "__main__":
    unittest.main()
