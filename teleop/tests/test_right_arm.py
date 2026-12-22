import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import arm_mirror

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "vision"))
import human_arm
import main


class MirrorVisionTests(unittest.TestCase):
    def test_both_imports_and_right_only(self):
        self.assertTrue(arm_mirror.BoneQuality)
        pts = [
            SimpleNamespace(x=0.3, y=0.4, z=1.0, presence=0.99, visibility=0.99)
            for _ in range(33)
        ]
        pts[13].x = float("nan")
        w = main.world_points(pts, right_only=True)
        self.assertEqual(
            {n for n in w if n.startswith("Left")}, {"Left_Shoulder", "Left_Hip"}
        )
        frame = human_arm.HumanArmTracker(right_only=True).update(pts, 0)
        for f in (frame, frame["stabilized"]):
            self.assertEqual(set(f["arms"]), {"Right"})
            self.assertEqual(
                set(f["points"]),
                {"Right_Shoulder", "Right_Elbow", "Right_Wrist", "Left_Shoulder"},
            )
        self.assertIn("Left", human_arm.HumanArmTracker().update(pts, 0)["arms"])

    def test_overlay(self):
        try:
            import cv2
        except ImportError:
            self.skipTest("OpenCV required for rendering")
        import numpy as np
        import human_arm_view as view

        pts = [
            SimpleNamespace(x=0.3, y=0.4, z=1.0, presence=0.99, visibility=0.99)
            for _ in range(33)
        ]
        frame = human_arm.HumanArmTracker(right_only=True).update(pts, 0)
        image = np.zeros((480, 640, 3), dtype=np.uint8)
        with patch.object(cv2, "putText", wraps=cv2.putText) as draw:
            for filtered in (True, False):
                view.draw_human_arm_overlay(image, frame, 20, filtered)
                view.draw_human_arm_depth(image, frame, filtered)
            labels = [c.args[1] for c in draw.call_args_list]
            self.assertIn("Right Wrist", labels)
            self.assertFalse(any("Left" in label for label in labels))
