import sys
import unittest
from pathlib import Path
from unittest.mock import patch

from test_arm_mirror import Rig, world, hide_wrist

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "vision"))

try:
    import cv2
except ImportError:
    cv2 = None
if cv2 is not None:
    import numpy as np
    import mirror_view as view


@unittest.skipIf(cv2 is None, "OpenCV required to render the mirror dashboard")
class DashboardTests(unittest.TestCase):
    def setUp(self):
        self.r = Rig(joints=(1, 2, 3, 4))
        self.frame = world(60)
        self.image = np.zeros((480, 640, 3), np.uint8)
        for i, p in enumerate(self.frame["human_arm"]["points"].values()):
            p.update(image_x=0.2 + i * 0.12, image_y=0.6 - i * 0.1)

    def render(self, mode="Pose"):
        with patch.object(cv2, "putText", wraps=cv2.putText) as draw:
            image = view.render_mirror(
                self.image, self.frame["human_arm"], self.r.c, 19, 13000, view=mode
            )
        self.assertEqual(image.shape, (608, 1184, 3))
        return [call.args[1] for call in draw.call_args_list]

    def test_three_views_do_not_touch_hardware(self):
        self.r.run([self.frame] * 18)
        before = list(self.r.bus.mock_calls)
        for mode in ("Camera", "Depth", "Pose"):
            text = self.render(mode)
            self.assertIn("LIVE", text)
            self.assertIn(mode.upper(), text)
            self.assertEqual(text.count("Tracking"), 4)
        self.assertEqual(before, self.r.bus.mock_calls)
        self.assertFalse(self.image.any())

    def test_stop_and_setup(self):
        self.assertIn("SETUP", self.render())
        self.r.run([self.frame] * 18)
        self.r.c.frame(self.frame, ord("s"), self.r.t, self.r.t)
        self.assertIn("STOPPED", self.render())
        self.assertEqual(self.render().count("Stopped"), 4)

    def test_travel_conflict_does_not_advertise_resume(self):
        self.r.c.fault = {"motor": 2}
        self.r.c._set("STOPPED", "ID 002 travel conflict")
        text = self.render()
        self.assertIn("ID 002 travel conflict", text)
        self.assertNotIn("Resume", text)
        self.assertNotIn("New operator", text)

    def test_partial_and_loss(self):
        self.r.run([self.frame] * 18 + [hide_wrist(self.frame)])
        self.assertIn("PARTIAL", self.render())
        self.assertEqual(self.render().count("Hold"), 2)
        self.r.run([{}])
        self.assertIn("HOLD", self.render())

    def test_weak_elbow_guidance(self):
        self.r.run([self.frame] * 18)
        self.frame["human_arm"]["points"]["Right_Elbow"].update(
            visible=False, valid=False, image_issue="low_presence")
        self.r.run([self.frame])
        self.assertIn("Elbow uncertain. Move it away from your torso", self.render())

    def test_sliding_back_asks_to_move_forward(self):
        self.r.run([self.frame] * 18)
        shoulder = self.frame["human_arm"]["points"]["Right_Shoulder"]

        def at(across, start, seconds, **kw):
            shoulder.update(image_x=1 - across, **kw)
            for i in range(int(seconds * 10)):
                with patch.object(cv2, "putText", wraps=cv2.putText) as draw:
                    view.render_mirror(self.image, self.frame["human_arm"], self.r.c, 19, 1000 * (start + i / 10))
            return "MOVE FORWARD" in [c.args[1] for c in draw.call_args_list]

        view._seat.__init__()
        self.assertFalse(at(.33, 0, 3))
        self.assertFalse(at(.15, 3, .8))                          # leaning back for a moment
        self.assertFalse(at(.33, 4, 2))
        self.assertTrue(at(.15, 6, 4))
        self.assertTrue(at(.15, 10, 2, visible=False))            # out of the picture
        self.assertTrue(at(.255, 12, 3, visible=True))            # not far enough yet
        self.assertFalse(at(.33, 15, 3))
        self.assertTrue(at(.15, 18, 4))
        self.assertFalse(at(.33, 0, 1))                           # a new run
        self.r.c._set("STOPPED", "stop key")
        self.assertFalse(at(.15, 1, 4))                           # the stop message comes first

    def test_hand_panel(self):
        self.r.run([self.frame] * 18)
        c = self.r.c
        c.hand_status = "HAND LIVE 180,120,30,0,0 | wrist 180 (fixed)"
        text = self.render()
        self.assertIn("FINGERS LIVE", text)
        self.assertIn("Pinky", text)
        c.hand_status = "HAND LOW, raise your arm 180,120,90,90,90 | wrist 180 (fixed)"
        self.assertIn("HAND LOW - RAISE YOUR ARM", self.render())
        c.hand_status = "HAND | open and close your hand a few times (thumb, index, middle, ring, pinky)"
        self.assertIn("pinky)", " ".join(self.render()))             # was cut off
        for odd in (None, "", 5, "HAND LIVE 1,2,x", "HAND LOW", "something new", "y" * 200):
            c.hand_status = odd
            self.render()

    def test_sources_and_limits(self):
        self.r.run([self.frame] * 18)
        c = self.r.c
        c.goal[2] = c.floor[2]
        self.assertIn("At limit", self.render())
        c.view_verdicts["elbow"] = "overlap_estimate"
        self.assertIn("Estimate", self.render())
        self.assertIn("ESTIMATE", self.render())
