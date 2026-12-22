from pathlib import Path
import sys
from types import SimpleNamespace as NS
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "vision"))
from hand_roi import CROP_PX, HandFinder, crop, nearest_to_wrist, roi_from_hand, roi_from_pose, to_frame


def pose(wrist=(0.5, 0.5), index=(0.53, 0.45), pinky=(0.51, 0.44), elbow=(0.5, 0.7), vis=0.9):
    pts = [NS(x=0.0, y=0.0, visibility=0.0) for _ in range(33)]
    for i, (x, y) in ((16, wrist), (20, index), (18, pinky), (14, elbow)):
        pts[i] = NS(x=x, y=y, visibility=vis)
    return pts


class Roi(unittest.TestCase):
    def test_box_covers_hand_and_is_square(self):
        x0, y0, side = roi_from_pose(pose(), 640, 480)
        wrist, index = (320, 240), (0.53 * 640, 0.45 * 480)
        for x, y in (wrist, index):
            self.assertTrue(x0 <= x <= x0 + side and y0 <= y <= y0 + side)
        self.assertGreaterEqual(side, 72)
        self.assertLess(side, 480)

    def test_no_wrist_no_box(self):
        self.assertIsNone(roi_from_pose(pose(vis=0.05), 640, 480))
        self.assertIsNone(roi_from_pose(None, 640, 480))

    def test_crop_pads_outside_frame(self):
        image = np.full((480, 640, 3), 200, np.uint8)
        out = crop(image, (-50, -50, 100))
        self.assertEqual(out.shape, (CROP_PX, CROP_PX, 3))
        self.assertEqual(out[0, 0].tolist(), [0, 0, 0])
        self.assertEqual(out[-1, -1].tolist(), [200, 200, 200])

    def test_to_frame_maps_back(self):
        result = NS(hand_landmarks=[[NS(x=0.5, y=0.25, z=0.1)]], handedness=["R"], hand_world_landmarks=["W"])
        mapped = to_frame(result, (100, 50, 200), 640, 480)
        p = mapped.hand_landmarks[0][0]
        self.assertAlmostEqual(p.x, 200 / 640)
        self.assertAlmostEqual(p.y, 100 / 480)
        self.assertAlmostEqual(p.z, 0.1 * 200 / 640)
        self.assertEqual((mapped.handedness, mapped.hand_world_landmarks), (["R"], ["W"]))


class Choose(unittest.TestCase):
    def hands(self, *spec):
        return NS(hand_landmarks=[[NS(x=x, y=y, z=0.)] * 21 for x, y, _ in spec],
                  handedness=[[NS(category_name=label, score=.8)] for _, _, label in spec],
                  hand_world_landmarks=[label for _, _, label in spec])

    def test_nearest_hand_is_kept_and_called_right(self):
        r = nearest_to_wrist(self.hands((0.9, 0.9, "Right"), (0.5, 0.5, "Left")), (320, 240), (220, 140, 200), 640, 480)
        self.assertEqual(len(r.hand_landmarks), 1)
        self.assertEqual(r.hand_world_landmarks, ["Left"])
        self.assertEqual(r.handedness[0][0].category_name, "Right")

    def test_far_hand_rejected(self):
        r = nearest_to_wrist(self.hands((0.05, 0.05, "Right")), (320, 240), (270, 190, 100), 640, 480)
        self.assertEqual(r.hand_landmarks, [])

    def test_roi_from_hand_doubles_extent(self):
        pts = [NS(x=0.5, y=0.5), NS(x=0.6, y=0.55)]
        x0, y0, side = roi_from_hand(pts, 640, 480)
        self.assertEqual(side, 128)
        self.assertAlmostEqual(x0 + side / 2, 352, delta=1)


class FakeDetector:
    def __init__(self, hits):
        self.hits, self.calls, self.stamps = hits, 0, []

    def detect_for_video(self, image, ts):
        self.calls += 1
        self.stamps.append(ts)
        found = self.hits(self.calls)
        return NS(hand_landmarks=[[NS(x=.5, y=.5, z=0.)] * 21] if found else [],
                  handedness=[[NS(category_name="Right", score=.9)]] if found else [],
                  hand_world_landmarks=[None] if found else [])


def finder(crop_hits, full_hits, **kw):
    f = HandFinder(FakeDetector(crop_hits), FakeDetector(full_hits),
                   lambda r: 0 if r.hand_landmarks else None, **kw)
    return f


class Finder(unittest.TestCase):
    image = np.zeros((480, 640, 3), np.uint8)

    def test_parallel_start_gives_the_same_results(self):
        from concurrent.futures import ThreadPoolExecutor
        hits = [n not in (7, 8, 9, 20) for n in range(200)]      # found, lost, found again
        plain = finder(lambda n: hits[n], lambda n: n % 2 == 0)
        with ThreadPoolExecutor(1) as pool:
            beside = finder(lambda n: hits[n], lambda n: n % 2 == 0, executor=pool)
            used = 0
            for i in range(60):
                body = pose() if i % 11 else None                # the pose is lost now and then
                expected = plain.find(self.image, body, 1000 + 33 * i, mp_full=object())
                beside.start(self.image, 1000 + 33 * i)
                got = beside.find(self.image, body, 1000 + 33 * i, mp_full=object())
                self.assertEqual((beside.source, beside.roi), (plain.source, plain.roi))
                self.assertEqual([(p.x, p.y) for h in got.hand_landmarks for p in h],
                                 [(p.x, p.y) for h in expected.hand_landmarks for p in h])
                used += beside.parallel
        self.assertEqual(plain.stats, beside.stats)
        self.assertGreater(used, 30)
        self.assertLess(used, 60)

    def test_error_in_the_hand_thread_reaches_the_loop(self):
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(1) as pool:
            f = finder(lambda n: True, lambda n: True, executor=pool)
            self.run_frames(f, 2)
            f.crop_detector.detect_for_video = lambda *a: 1 / 0
            f.start(self.image, 5000)
            with self.assertRaises(ZeroDivisionError):
                f.find(self.image, pose(), 5000, mp_full=object())

    def run_frames(self, f, n, pose_fn=lambda i: pose()):
        sources = []
        for i in range(n):
            f.find(self.image, pose_fn(i), 1000 + 33 * i, mp_full=object())
            sources.append(f.source)
        return sources

    def test_tracking_uses_crop_with_occasional_full_check(self):
        f = finder(lambda n: True, lambda n: True, lost_every=5, check_every=30)
        sources = self.run_frames(f, 61)
        self.assertEqual(set(sources), {"crop"})
        self.assertEqual(f.full_detector.calls, 3)  # first frame, then every 30

    def test_lost_scans_full_frame_every_few_frames(self):
        f = finder(lambda n: False, lambda n: True, lost_every=5, check_every=30)
        sources = self.run_frames(f, 11)
        self.assertEqual(sources[0], "full")
        self.assertEqual([i for i, s in enumerate(sources) if s == "full"], [0, 5, 10])
        self.assertEqual(f.stats["missed"], 8)

    def test_no_pose_still_scans(self):
        f = finder(lambda n: True, lambda n: True, lost_every=3)
        sources = self.run_frames(f, 4, pose_fn=lambda i: None)
        self.assertEqual(f.crop_detector.calls, 0)
        self.assertEqual(sources, ["full", None, None, "full"])

    def test_each_detector_clock_increases(self):
        f = finder(lambda n: True, lambda n: True, lost_every=1, check_every=1)
        for _ in range(3):
            f.find(self.image, pose(), 500, mp_full=object())
        for d in (f.crop_detector, f.full_detector):
            self.assertEqual(d.stamps, sorted(set(d.stamps)))


if __name__ == "__main__":
    unittest.main()
