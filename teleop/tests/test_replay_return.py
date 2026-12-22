import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from replay_return import align, events, trial, windows


def sample(t, goal, target=None, angle=90, depth=None, overlap=False):
    ok = target is not None
    return dict(t=t, dt=.1, slow=False, state="LIVE", overlap=overlap,
                goal={"3": goal}, target={"3": target} if ok else None,
                raw={"elbow": angle}, depth={"elbow": depth},
                filtered={"elbow": angle}, verdict={"elbow": "ok"} if ok else {})


class ReturnReplayTests(unittest.TestCase):
    def test_only_trailing_quit_frame_is_removed(self):
        human = [{"timestamp_ms": t} for t in (0, 100, 200)]
        rows = [{"t": 20}, {"t": 20.1}]
        self.assertEqual(align(rows, human), human[:2])
        for times in ([0, 0], [0, 201], [0], [0, 100, 200, 300]):
            with self.assertRaises(ValueError):
                align(rows, [{"timestamp_ms": t} for t in times])

    def test_no_startup_or_terminal_event(self):
        rows = [sample(0, 1000), sample(.1, 1000, 1000), sample(.2, 1000)]
        self.assertEqual(list(windows(rows)), [])

    def test_loss_in_five_frames_holds_and_does_not_end_burst(self):
        rows = [sample(0, 1000, 1000, 20), sample(.1, 1000, overlap=True),
                sample(.2, 1170, 1800), sample(.3, 1170),
                sample(.4, 1340, 1800), sample(.5, 1510, 1800), sample(.6, 1680, 1800)]
        e, later = events(rows, 150)
        self.assertTrue(e["suspect"])
        self.assertIsNone(e["default"]["peak5"])
        self.assertIsNone(e["default"]["peak700"])
        self.assertAlmostEqual(e["default"]["camera_peak5"], 680 * 360 / 4096)
        self.assertAlmostEqual(e["bend_only"]["camera_peak5"], (34 * 3 + 170) * 360 / 4096)
        self.assertFalse(later["eligible"])

    def test_depth_support_and_existing_resync(self):
        rows = [sample(0, 1000, 1000, 20), sample(.1, 1000, overlap=True),
                sample(.2, 1170, 1800, depth=85)]
        e, = events(rows, 150)
        self.assertFalse(e["suspect"])
        self.assertEqual(e["default"], e["bend_only"])
        rows[-1] = sample(.2, 1034, 1800)
        rows[-1]["slow"] = True
        e, = events(rows, 150)
        self.assertFalse(e["suspect"])
        self.assertEqual(e["default"], e["guard"])

    def test_release_on_extension_and_reject_invalid_baseline(self):
        row = sample(0, 830, 500)
        self.assertEqual(trial([row], 1000, 150, "default"), trial([row], 1000, 150, "bend_only"))
        with self.assertRaises(ValueError):
            trial([row], 1050, 150, "default")
