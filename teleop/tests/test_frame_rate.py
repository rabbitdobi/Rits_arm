"""The arm filters behave the same in time whatever the frame rate (tuned at 15 fps)."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_arm_mirror import Rig, world
from arm_mirror import AngleFilter, BaseHeading, FRAME_S, Fusion, per_frame

RATES = (.022, .033, .044, .067)


class FrameRate(unittest.TestCase):
    def test_reference_frame_keeps_the_tuned_weight(self):
        self.assertAlmostEqual(per_frame(.65, FRAME_S), .65)
        self.assertAlmostEqual(1 - (1 - per_frame(.65, FRAME_S / 2)) ** 2, .65)
        self.assertEqual(per_frame(.65, 0), 0)

    def test_smoothing_settles_in_the_same_time(self):
        for dt in RATES:
            f = AngleFilter()
            f.update(0, dt)
            f.recent = [10, 10]              # past the median, only the smoothing is left
            for _ in range(round(.2 / dt)):
                f.update(10, dt)
            self.assertAlmostEqual(f.value, 10 * (1 - .35 ** (round(.2 / dt) * dt / FRAME_S)), places=6)

    def test_a_late_frame_has_no_more_influence(self):
        """100 ms between frames filters exactly like 67 ms, as before."""
        values = []
        for late in (.067, .1, .3):
            r = Rig().run([world(45)] * 30, dt=.067)
            self.assertEqual(r.c.state, "LIVE")
            r.run([world(55)] * 3, dt=late)
            values.append(r.c.filters["elbow"].value)
        self.assertAlmostEqual(values[0], values[1])
        self.assertAlmostEqual(values[0], values[2])

    def test_a_jump_needs_the_same_time_to_confirm(self):
        for dt, frames in ((.033, 3), (.067, 2), (.1, 2)):
            f = AngleFilter()
            for _ in range(3):
                f.update(20, dt)
            verdicts = [f.update(90, dt) for _ in range(6)]
            first = verdicts.index("outlier")
            self.assertEqual(verdicts[first:].index("ok") + 1, frames, dt)

    def test_base_lock_survives_the_same_gap(self):
        for dt in RATES:
            b = BaseHeading()
            for _ in range(20):
                b(10, 20, dt)
            self.assertTrue(b.locked)
            for _ in range(int(.2 / dt)):
                b(10, None, dt)
            self.assertTrue(b.locked, dt)
            for _ in range(int(.1 / dt) + 1):
                b(10, None, dt)
            self.assertFalse(b.locked, dt)

    def test_elbow_offset_fades_in_the_same_time(self):
        left = []
        for dt in RATES:
            f = Fusion()
            f.elbow_offset = 20.0
            for _ in range(round(1.32 / dt)):
                f({"elbow": 45.0}, {}, dt=dt)
            left.append(f.elbow_offset)
        self.assertLess(max(left) - min(left), .5)

    def test_bias_window_keeps_its_samples_through_a_depth_loss(self):
        for dt in RATES:
            f = Fusion()
            for _ in range(200):
                f({"shoulder": 10.0}, {"shoulder": 16.0}, dt=dt)
            self.assertGreaterEqual(len(f.diffs["shoulder"]) * dt, 2.55)
            if dt == FRAME_S:
                self.assertEqual(len(f.diffs["shoulder"]), 40)
            for _ in range(200):
                f({"shoulder": 10.0}, {}, dt=dt)
            f({"shoulder": 10.0}, {"shoulder": 16.0}, dt=dt)
            self.assertAlmostEqual(f.bias("shoulder"), 6)


if __name__ == "__main__":
    unittest.main()
