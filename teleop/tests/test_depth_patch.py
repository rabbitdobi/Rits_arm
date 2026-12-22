import sys, json, unittest, io
from pathlib import Path
from contextlib import redirect_stderr
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "vision"))
from depth_patch import encode, decode, center_depth
import main


class PatchTests(unittest.TestCase):
    def test_roundtrip(self):
        raw = np.arange(40 * 60, dtype=np.uint16).reshape(40, 60)
        p = dict(visible=True, image_x=0.5, image_y=0.5)
        points = {"Right_Wrist": p, "Left_Wrist": p, "Right_Elbow": dict(p, image_x=0)}
        saved = json.loads(json.dumps(encode(raw, 0.001, points)))
        decoded = dict(decode(saved))
        self.assertEqual(list(decoded), ["Right_Wrist"])
        np.testing.assert_array_equal(decoded["Right_Wrist"], raw[12:29, 22:39])

    def test_slope(self):
        y, x = np.mgrid[-8:9, -8:9]
        z = 700 + x + 2 * y
        z[5:12, 5:12] = 0
        plane, median = center_depth(z, 0.001, 3)
        self.assertAlmostEqual(plane, 0.7)
        self.assertAlmostEqual(median, 0.7)

    def test_reject_ambiguous(self):
        a = np.zeros((17, 17))
        self.assertIsNone(center_depth(a, 0.001))
        a[:, :8] = 600
        self.assertIsNone(center_depth(a, 0.001))
        a[:, 8:] = 900
        self.assertIsNone(center_depth(a, 0.001))

    def test_cli(self):
        self.assertFalse(main.parse_args([]).log_depth_patches)
        self.assertTrue(
            main.parse_args(
                ["--log-depth-patches", "--realsense", "--arm-tracking"]
            ).log_depth_patches
        )
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            main.parse_args(["--log-depth-patches"])
