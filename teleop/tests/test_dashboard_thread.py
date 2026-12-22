import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from test_arm_mirror import Rig, world

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "vision"))
try:
    import cv2
except ImportError:
    cv2 = None
if cv2 is not None:
    import numpy as np
    import dashboard_thread as dt
    from recording import VideoRecorder


@unittest.skipIf(cv2 is None, "OpenCV required to render the mirror dashboard")
class DashboardThreadTests(unittest.TestCase):
    def setUp(self):
        self.live = Rig(joints=(1, 2, 3, 4)).run([world(60)] * 18).c
        self.arm = world(60)["human_arm"]
        for i, p in enumerate(self.arm["points"].values()):
            p.update(image_x=.2 + i * .12, image_y=.6 - i * .1)
        self.image = np.random.default_rng(0).integers(0, 255, (480, 640, 3), np.uint8)

    def submit(self, painter, t=0.0, **kw):
        painter.submit(self.image, self.arm, self.live, 10, t, True, "Camera", **kw)

    def painter(self, *a):
        p = dt.DashboardThread(*a)
        self.addCleanup(p.thread.join, 10)
        self.addCleanup(p.close)
        return p

    def test_same_picture_as_drawing_in_the_loop(self):
        p = self.painter()
        self.submit(p)
        got = p.latest(5)
        want = dt.render_mirror(cv2.flip(self.image, 1), self.arm, self.live, 10, 0.0, True, "Camera", False)
        np.testing.assert_array_equal(got, want)
        self.assertIsNone(p.latest())     # handed out once

    def test_snapshot_does_not_change_with_the_controller(self):
        view = dt.snapshot(self.live)
        goal, state = dict(self.live.goal), self.live.state
        self.live.goal[1] += 500
        self.live._set("STOPPED", "operator pressed S")
        self.assertEqual((view.goal, view.state), (goal, state))

    def test_slow_drawing_never_blocks_the_loop_or_close(self):
        gate = threading.Event()
        real = dt.draw

        def slow(job):
            gate.wait(10)
            return real(job)
        with patch.object(dt, "draw", slow):
            p = self.painter()
            start = time.perf_counter()
            for i in range(20):
                self.submit(p, i * 100.0)
                self.assertIsNone(p.latest())
            p.close()
            self.assertLess(time.perf_counter() - start, .5)
            gate.set()
            p.thread.join(10)
        self.assertEqual(p.submitted, p.drawn + p.skipped)
        self.assertLessEqual(p.drawn, 2)

    def test_video_is_complete_and_keeps_its_length(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "mirror.mp4"
            p = self.painter(lambda size: VideoRecorder(path, 30, size))
            for i in range(31):
                self.submit(p, i * 100.0)
            p.close()
            p.thread.join(20)
            video = cv2.VideoCapture(str(path))
            frames = int(video.get(cv2.CAP_PROP_FRAME_COUNT))
            video.release()
            self.assertEqual(frames, 91)   # 3.0 s at 30 fps, however many pictures were skipped

    def test_drawing_error_is_reported_without_raising(self):
        def broken(job):
            raise ValueError("boom")
        with patch.object(dt, "draw", broken):
            p = self.painter()
            self.submit(p)
            p.thread.join(5)
        self.submit(p)
        self.assertIsNone(p.latest())
        self.assertEqual(p.trouble(), "Display failed")

    def test_stuck_encoder_shows_the_picture_then_reports_a_stale_view(self):
        gate = threading.Event()
        self.addCleanup(gate.set)

        class Stuck:
            def write(self, *a):
                gate.wait(10)

            def close(self):
                pass
        with patch.object(dt, "STALE_S", .1):
            p = self.painter(lambda size: Stuck())
            self.submit(p)
            self.assertIsNotNone(p.latest(5))
            self.assertIsNone(p.trouble())
            self.submit(p, 100.0)
            time.sleep(.2)
            self.assertEqual(p.trouble(), "Display not updating")
            gate.set()
            self.assertIsNotNone(p.latest(5))
            self.assertIsNone(p.trouble())

    def test_recording_error_keeps_the_display(self):
        def no_encoder(size):
            raise RuntimeError("no encoder")
        p = self.painter(no_encoder)
        for i in range(3):
            self.submit(p, i * 100.0)
            self.assertIsNotNone(p.latest(5))
        self.assertIsNone(p.trouble())
        self.assertFalse(p.recording)


if __name__ == "__main__":
    unittest.main()
