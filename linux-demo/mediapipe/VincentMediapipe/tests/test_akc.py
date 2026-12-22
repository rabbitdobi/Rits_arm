import math
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
from arm_akc import AKC, JOINTS, intersections, flex
from replay_akc import remove_depth, confirmed, means


class ReconstructionTests(unittest.TestCase):
    def setUp(self):
        self.model = AKC(
            dict(
                width=640, height=480, ppx=320, ppy=240, fx=400, fy=400, coeffs=[0] * 5
            )
        )
        joints = [(0, 0, 1.5), (0.24, 0, 1.32), (0.24, 0.2, 1.17), (0.3, 0, 1.5)]
        self.angle = flex(*joints[:3])
        self.p = {
            k: dict(
                visible=True,
                valid=True,
                image_x=0.5 + 400 * x / z / 640,
                image_y=0.5 + 400 * y / z / 480,
                X_m=x,
                Y_m=y,
                Z_m=z,
            )
            for k, (x, y, z) in zip(JOINTS, joints)
        }
        for i in range(20):
            self.model.observe(i * 0.05, self.p)
        self.mask = remove_depth(self.p)

    def test_roots(self):
        self.assertEqual(intersections((0, 0, 1), (0, 0, 2), 1), [(0, 0, 1), (0, 0, 3)])
        self.assertEqual(intersections((0, 0, 1), (1, 0, 2), 1), [(0, 0, 2)])
        self.assertFalse(intersections((0, 0, 1), (2, 0, 2), 1))

    def test_static_and_no_leakage(self):
        self.assertNotIn("Z_m", self.mask[JOINTS[1]])
        guess = self.model.predict(1, self.mask, self.angle)
        self.assertAlmostEqual(guess.angle, self.angle)
        self.assertAlmostEqual(guess.elbow[2], 1.32)
        self.p[JOINTS[1]]["Z_m"] = 10
        self.assertEqual(guess, self.model.predict(1, self.p, self.angle))
        self.assertFalse(confirmed(1, guess, None))
        self.assertTrue(confirmed(1, guess, (0.95, self.angle)))
        self.assertFalse(confirmed(1, guess, (0.95, self.angle + 9)))
        self.assertFalse(confirmed(1, guess, (0.8, self.angle)))

    def test_anchor_lifetime(self):
        self.model.predict(1.2, self.mask, self.angle)
        self.assertIsNone(self.model.predict(1.35, self.mask, self.angle))
        self.model.samples.pop()
        self.assertIsNone(self.model.predict(1, self.mask, self.angle))

    def test_missing_inputs(self):
        for k, update in [
            (0, dict(visible=False)),
            (1, dict(image_x=-1)),
            (2, dict(valid=False)),
            (2, dict(Z_m=math.nan)),
            (2, dict(Z_m=3)),
        ]:
            p = self.mask.copy()
            p[JOINTS[k]] = dict(p[JOINTS[k]], **update)
            self.assertIsNone(self.model.predict(1, p, self.angle))
        self.assertIsNone(self.model.predict(1, self.mask, None))

    def test_empty_stats(self):
        self.assertEqual(means(dict(accepted=0, akc_deg=0))["akc_deg"], "")
