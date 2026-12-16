import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
from arm_continuity import Continuity, current_angle
from replay_continuity import evaluate


class ContinuityTests(unittest.TestCase):
    def setUp(self):
        self.c = Continuity()

    def test_no_anchor(self):
        self.assertEqual(self.c.update(0, None, 40, 35), (None, "waiting"))
        self.assertIsNone(current_angle({}, {}, (0, (), (), ())))

    def test_expiry_and_outlier(self):
        self.c.update(0, 30)
        self.assertEqual(self.c.update(0.05, None, fallback=35), (35, "ray"))
        self.assertEqual(self.c.update(0.1, None, fallback=70), (35, "hold"))
        self.assertEqual(self.c.update(0.19, None, fallback=36), (35, "hold"))

    def test_bounded_return_then_passthrough(self):
        self.c.update(0, 20)
        self.c.update(0.05, None)
        previous = 20
        for i in range(2, 10):
            value, src = self.c.update(i * 0.05, 110)
            self.assertLessEqual(value - previous, 24)
            self.assertGreaterEqual(value, previous)
            previous = value
        self.assertEqual(value, 110)
        self.assertEqual(self.c.update(0.51, 105), (105, "measured"))

    def test_clock(self):
        self.c.update(0, 30)
        with self.assertRaises(ValueError):
            self.c.update(0, 40)
        self.assertEqual(self.c.update(1, None, 120), (48, "akc"))

    def test_interrupted_return(self):
        rows = [
            (0, True, {}, None, 20, False),
            (0.05, True, {}, None, None, True),
            (0.1, True, {}, None, 110, False),
            (0.15, False, {}, None, None, False),
        ]
        rows.extend((0.2 + i * 0.05, True, {}, None, 110, False) for i in range(5))
        result = evaluate(rows, {}, False)
        self.assertEqual(result["p5_return"], [90])
        self.assertEqual(result["p6_return"], [24])
        self.assertFalse(result["p6_peak"])
