from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "vision"))
from arm_mirror import Continuity, CONTINUITY_HOLD_S, CONTINUITY_SPEED, FRAME_S
from depth_recorder import DepthRecorder


class ContinuityTest(unittest.TestCase):
    def feed(self, c, rows, dt=.1):
        return [c({"elbow": v, "shoulder": 0.0}, {"elbow": s, "shoulder": "fused"}, i * dt)
                for i, (v, s) in enumerate(rows)]

    def test_short_depth_gap_holds_the_depth_angle(self):
        out = self.feed(Continuity(), [(100, "fused")] * 3 + [(70, "world")] * 2 + [(101, "fused")])
        self.assertEqual([a["elbow"] for a, _ in out[3:5]], [100, 100])
        self.assertEqual([s["elbow"] for _, s in out[3:5]], ["held", "held"])
        self.assertEqual(out[5][0]["elbow"], 101)
        self.assertEqual(out[5][1]["elbow"], "fused")

    def test_long_gap_crosses_over_at_limited_speed(self):
        for dt in (.033, .044, .067, .1):
            rows = [(100, "fused")] * 3 + [(60, "world")] * round(.8 / dt)
            out = self.feed(Continuity(), rows, dt)
            held = sum(s["elbow"] == "held" for _, s in out)
            self.assertLessEqual(abs(held * min(dt, FRAME_S) - CONTINUITY_HOLD_S), dt)
            after = [a["elbow"] for a, _ in out[3 + held:]]
            steps = [abs(b - a) for a, b in zip([100] + after, after)]
            self.assertLessEqual(max(steps), CONTINUITY_SPEED["elbow"] * min(dt, FRAME_S) + 1e-9)
            self.assertEqual(after[-1], 60)

    def test_one_frame_depth_spike_is_ignored(self):
        out = self.feed(Continuity(), [(90, "fused")] * 3 + [(160, "fused"), (91, "fused")])
        self.assertEqual(out[3][0]["elbow"], 90)
        self.assertEqual(out[4][0]["elbow"], 91)

    def test_missing_frames_do_not_use_up_the_hold(self):
        c = Continuity()
        c({"base": 40.0}, {"base": "fused"}, 0.0)
        for i in range(1, 4):
            c({"base": None}, {}, i * .067)
        a, s = c({"base": 60.0}, {"base": "world"}, 4 * .067)
        self.assertEqual((a["base"], s["base"]), (40.0, "held"))

    def test_old_output_is_not_reused_after_a_pause(self):
        c = Continuity()
        c({"elbow": 100.0}, {"elbow": "fused"}, 0.0)
        a, s = c({"elbow": 60.0}, {"elbow": "world"}, 5.0)
        self.assertEqual((a["elbow"], s["elbow"]), (60.0, "world"))

    def test_lost_skeleton_resets(self):
        c = Continuity()
        c({"elbow": 100.0}, {"elbow": "fused"}, 0.0)
        self.assertEqual(c(None, {}, .1), (None, {}))
        a, s = c({"elbow": 60.0}, {"elbow": "world"}, .2)
        self.assertEqual(a["elbow"], 60.0)


class DepthRecorderTest(unittest.TestCase):
    def test_close_never_blocks_with_a_full_queue(self):
        import time
        with tempfile.TemporaryDirectory() as d:
            r = DepthRecorder(Path(d) / "f.csv", .001, chunk_frames=10**6)
            for i in range(400):
                r.add(np.zeros((480, 640), dtype=np.uint16), i, i)
            t = time.perf_counter()
            r.close()
            self.assertLess(time.perf_counter() - t, .1)
            recorded, dropped, chunks, error = r.finish(30)
            self.assertEqual((recorded + dropped, chunks, error), (400, 1, None))

    def test_chunks_and_decimation(self):
        with tempfile.TemporaryDirectory() as d:
            created = []
            r = DepthRecorder(Path(d) / "fingers-x.csv", .001, chunk_frames=4, created_paths=created)
            for i in range(10):
                r.add(np.full((480, 640), i, dtype=np.uint16), i * 100.0, i)
            recorded, dropped, chunks, error = r.finish(10)
            self.assertEqual((recorded, dropped, chunks, error), (10, 0, 3, None))
            files = sorted(Path(d).glob("fingers-x.depthrec-*.npz"))
            self.assertEqual(len(files), 3)
            self.assertEqual(list(Path(d).glob("*.part")), [])
            with np.load(files[0]) as z:
                self.assertEqual(z["depth"].shape, (4, 240, 320))
                self.assertEqual(list(z["frame_index"]), [0, 1, 2, 3])
                self.assertEqual(int(z["decimate"]), 2)


if __name__ == "__main__":
    unittest.main()
