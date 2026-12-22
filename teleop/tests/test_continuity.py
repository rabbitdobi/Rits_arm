import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
from arm_continuity import AdaptiveContinuity, Continuity, current_angle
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


class AdaptiveTests(unittest.TestCase):
    def test_no_blind_prediction(self):
        c = AdaptiveContinuity()
        c.update(0, 10)
        c.update(0.04, 20)
        self.assertGreater(c.velocity, 0)
        self.assertEqual(c.update(0.08, None), (20, "hold"))
        self.assertEqual(c.velocity, 0)
        self.assertEqual(c.update(0.3, None, fallback=21), (20, "hold"))

    def test_source_weight(self):
        a, b = AdaptiveContinuity(), AdaptiveContinuity()
        for c in (a, b):
            c.update(0, 10)
        estimated = a.update(0.05, None, confirmed=13)[0]
        inferred = b.update(0.05, None, fallback=13)[0]
        self.assertTrue(10 < inferred < estimated <= 13)

    def test_no_prediction_overshoot(self):
        c = AdaptiveContinuity()
        c.update(0, 10)
        c.update(0.05, 20)
        self.assertTrue(20 <= c.update(0.1, None, confirmed=21)[0] <= 21)
        self.assertTrue(19 <= c.update(0.15, None, confirmed=19)[0] <= 21)

    def test_confident_catchup(self):
        c = AdaptiveContinuity()
        c.update(0, 0)
        c.update(0.05, None)
        self.assertEqual(c.update(0.1, 60)[0], 24)
        self.assertAlmostEqual(c.update(0.15, 60)[0], 48)
        self.assertEqual(c.update(0.2, 60)[0], 60)
        self.assertEqual(c.update(0.25, 61), (61, "measured"))

    def test_replay_window(self):
        rows = [(0, True, {}, None, 20, False), (0.05, True, {}, None, None, True)]
        rows.extend((0.1 + i * 0.05, True, {}, None, 110, False) for i in range(5))
        data = evaluate(rows, {}, False, AdaptiveContinuity)
        self.assertEqual(data["unsettled"], [0])
        self.assertEqual(data["rebound"], [0])
        self.assertEqual(data["end_miss"], [0])
