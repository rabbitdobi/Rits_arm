"""Beginner mode: the arm moves only after a V sign, and the window leads through one grasp."""
import sys
import json
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "vision"))
import linux_teleop
from guide import HOLD_S, JUDGE_S, ROUND_S, Guide, is_rock, is_v
from hand_link import HandLink, MirrorWithHand
from test_arm_mirror import world
from test_hand_follow import POSE, FollowRig, moved_to

try:
    import cv2
except ImportError:
    cv2 = None

OPEN, FIST, V, ROCK = [180] * 5, [0] * 5, [60, 175, 170, 20, 30], [40, 175, 15, 20, 165]
DT = .066


class SignTests(unittest.TestCase):
    def test_only_two_fingers_up_are_a_sign(self):
        self.assertTrue(is_v(V))
        self.assertTrue(is_v([180, 150, 130, 60, 70]))
        for other in (OPEN, FIST, [90] * 5, [180, 180, 0, 0, 0], [180, 180, 180, 180, 0], [0, 100, 120, 80, 85],
                      None, [], [1, 2], "12345", [float("nan")] * 5, [None] * 5):
            self.assertFalse(is_v(other), other)
            self.assertFalse(is_rock(other), other)
        self.assertTrue(is_rock(ROCK) and is_rock([180, 150, 60, 70, 130]))
        self.assertFalse(is_rock(V) or is_v(ROCK))


class GuideTests(FollowRig):
    def setUp(self):
        super().setUp()
        self.r = r = self.rig()
        self.log = []
        hand = HandLink(Mock(write=len, in_waiting=0), wrist=True, timed_slew=True, wrist_fixed=10,
                        wrist_cal=dict(palm=0, back=180, neutral=90), log=self.log.append)
        self.arm = r.c
        self.both = r.c = MirrorWithHand(self.arm, hand)
        self.both.guide = self.guide = Guide(self.arm, hand)
        self.arm.start_delay, self.arm.not_before = 0.0, None
        self.k = 0
        self.key("r")                         # a new run: nobody has started yet

    def show(self, digits, frame=None, seconds=DT, key=0xFF):
        for _ in range(max(1, round(seconds / DT))):
            self.k += 1
            body = world(**POSE) if frame is None else frame
            self.r.n += 1
            f = dict(body, depth={"color_frame_number": self.r.n}, targets=dict(
                timestamp_ms=self.k * 66, wrist={}, fingers=dict(valid=digits is not None, targets_0_180=digits)))
            self.both.frame(f, key, self.r.t, self.r.t)
            self.r.t += DT
        return self.guide.step

    def key(self, k):
        self.show(OPEN, key=ord(k))

    def start(self):
        self.show(V, seconds=1.2)
        self.show(OPEN, seconds=1.2)
        self.assertEqual(self.arm.state, "LIVE", (self.guide.step, self.arm.view_issue))

    def test_without_a_sign_the_arm_never_starts(self):
        before = dict(self.r.state)
        for digits in (OPEN, FIST, [90] * 5, None):
            self.show(digits, seconds=8)
            self.assertEqual(self.arm.state, "WAIT")
        self.show(V, seconds=.4)                                   # too short
        self.show(OPEN, seconds=3)
        self.assertEqual(self.arm.state, "WAIT")
        self.assertEqual(self.r.state, before)
        self.assertEqual(self.guide.step, "sign")

    def test_the_sign_starts_it(self):
        self.show(V, seconds=.5)
        self.assertTrue(0 < self.guide.view.progress < 1)
        self.start()
        self.assertEqual(self.guide.step, "lower")

    def test_after_a_loss_it_goes_on_by_itself(self):
        self.start()
        self.show(OPEN, frame={}, seconds=8)
        self.assertEqual((self.arm.state, self.guide.step), ("WAIT", "lost"))
        self.show(OPEN, seconds=.6)                                # seen again: no new sign
        self.assertEqual(self.arm.state, "LIVE")

    def test_a_round_ended_during_a_loss_does_not_go_on(self):
        for key in "0t":
            with self.subTest(key):
                self.setUp()
                self.to_rounds()
                self.start()
                self.show(OPEN, frame={}, seconds=2)
                self.show(OPEN, frame={}, key=ord(key))
                self.show(V, seconds=10)                           # somebody may reach in now
                self.assertEqual((self.guide.step, self.arm.state), ("reset", "WAIT"))

    def test_time_is_up_during_a_loss(self):
        self.to_rounds()
        self.start()
        self.show(OPEN, frame={}, seconds=ROUND_S + JUDGE_S)
        self.show(V, seconds=8)
        self.assertEqual((self.guide.step, self.arm.state), ("reset", "WAIT"))

    def test_the_next_person_needs_a_sign_again(self):
        self.start()
        self.show(OPEN, frame={}, seconds=2)
        self.show(OPEN, frame={}, key=ord("r"))
        self.show(OPEN, seconds=8)
        self.assertEqual(self.arm.state, "WAIT")

    def test_missing_distance_does_not_delay_the_start(self):
        body = world(**POSE)
        dark = json.loads(json.dumps(body))
        for p in dark["human_arm"]["points"].values():
            p["valid"] = False
        for i in range(22):
            self.show(V, frame=dark if i % 2 else body)
        for i in range(18):
            self.show(OPEN, frame=dark if i % 2 else body)
        self.assertEqual(self.arm.state, "LIVE")

    def test_never_measured_at_a_working_distance_does_not_start(self):
        dark = json.loads(json.dumps(world(**POSE)))
        for p in dark["human_arm"]["points"].values():
            p["valid"] = False
        self.show(V, frame=dark, seconds=6)
        self.assertEqual(self.arm.state, "WAIT")

    def test_rock_does_nothing_before_the_end(self):
        self.start()
        self.show(ROCK, seconds=2)
        self.assertEqual(self.arm.state, "LIVE")

    def test_a_sign_does_not_undo_a_stop(self):
        self.start()
        self.key("s")
        self.assertEqual(self.show(V, seconds=4), "stopped")
        self.assertEqual(self.arm.state, "STOPPED")
        self.key("g")
        self.show(OPEN, seconds=1)
        self.assertEqual(self.arm.state, "LIVE")                    # G is enough

    def test_a_sign_is_not_kept_for_later(self):
        self.show(V, seconds=1)
        self.assertTrue(self.arm.go)
        for i in range(120):                                        # waves the arm: never steady
            self.show(OPEN, frame=world(elbow_deg=70 + 25 * (i % 2), raise_deg=-40))
        self.assertFalse(self.arm.go)
        self.show(OPEN, seconds=5)
        self.assertEqual(self.arm.state, "WAIT")

    def test_someone_else_cannot_start_it(self):
        frame = world(**POSE)
        frame["human_arm"]["operator"] = "other person"
        self.show(V, frame=frame, seconds=3)
        self.assertFalse(self.arm.go)
        self.assertEqual(self.arm.state, "WAIT")

    def test_one_round(self):
        self.start()
        for i in range(30):
            self.show(OPEN, frame=moved_to(up=-.004 * min(i, 20)))
        self.assertEqual(self.guide.step, "fist")
        self.assertEqual(self.show(FIST, frame=moved_to(up=-.08), seconds=1.2), "lift")
        for i in range(12):
            self.show(FIST, frame=moved_to(up=-.08 + .02 * i))
        self.show(FIST, frame=moved_to(up=.14), seconds=1.5)
        self.assertTrue(0 < self.guide.view.progress < 1)
        self.assertEqual(self.show(FIST, frame=moved_to(up=.14), seconds=HOLD_S), "open")
        self.assertEqual(self.show(OPEN, frame=moved_to(up=.14), seconds=1.5), "done")
        self.assertEqual(self.guide.stats["successes"], 1)
        self.assertGreaterEqual(self.guide.stats["best_hold"], HOLD_S)
        self.assertEqual((self.show(OPEN, seconds=5), self.arm.state), ("next", "WAIT"))       # once is enough
        self.show(OPEN, seconds=5)
        self.assertEqual(self.arm.state, "WAIT")
        self.assertIn("done", [e["step"] for e in self.log if e.get("kind") == "guide"])
        self.key("r")
        self.assertEqual(self.guide.stats["tries"], 0)

    def trials(self):
        return [e for e in self.log if e.get("kind") == "trial"]

    def to_rounds(self):
        self.start()
        self.key("t")
        self.assertEqual((self.show(OPEN), self.arm.state), ("next", "WAIT"))       # the sponge lies there already

    def test_three_rounds_that_count(self):
        self.to_rounds()
        for i, key in enumerate("201"):
            if i:
                self.show(V, seconds=8)                             # eager: the sponge is not back yet
                self.assertEqual((self.guide.step, self.arm.state), ("reset", "WAIT"), i)
                self.key("p")
            self.show(OPEN, seconds=5)
            self.assertEqual((self.guide.step, self.arm.state), ("next", "WAIT"), i)
            self.start()
            self.assertEqual(self.guide.step, "go")
            self.assertIsNone(self.guide.view.message)
            self.show(OPEN, seconds=3)
            self.key(key)
            self.assertEqual((self.guide.step, self.arm.state), ("result", "WAIT"), i)
        self.show(V, seconds=8)
        self.assertEqual((self.guide.step, self.arm.state), ("final", "WAIT"))            # no fourth one
        at = dict(self.r.state)
        self.assertEqual(self.show(ROCK, seconds=.3), "cheer")
        self.show(V, seconds=5)
        self.assertEqual((self.guide.step, self.arm.state, self.r.state), ("cheer", "WAIT", at))
        self.assertEqual([(e["round"], e["level"], e["timeout"]) for e in self.trials()],
                         [(1, 2, False), (2, 0, False), (3, 1, False)])
        self.assertTrue(all(3 < e["seconds"] < 6 for e in self.trials()))
        self.key("r")
        self.assertTrue(self.guide.practising)
        self.assertEqual((self.guide.results, self.guide.person), ([], 3))

    def test_a_round_ends_by_itself(self):
        self.to_rounds()
        self.start()
        self.show(OPEN, seconds=ROUND_S - 2)
        self.assertEqual(self.guide.step, "go")
        self.assertEqual((self.show(OPEN, seconds=3), self.arm.state), ("judge", "WAIT"))
        self.assertEqual((self.show(V, seconds=2), self.arm.state), ("judge", "WAIT"))    # first the result
        self.key("0")
        self.assertAlmostEqual(self.trials()[0]["seconds"], ROUND_S, delta=.11)      # one frame
        self.assertTrue(self.trials()[0]["timeout"])

    def test_nobody_has_to_press_a_key_when_the_time_is_up(self):
        self.to_rounds()
        self.start()
        self.show(OPEN, seconds=ROUND_S + JUDGE_S + 1)
        self.assertEqual((self.guide.step, self.guide.results), ("result", [0]))
        self.key("1")                                                               # it was lifted after all
        self.assertEqual(self.guide.results, [1])
        self.assertTrue(self.trials()[-1]["corrected"])
        self.assertEqual((self.show(OPEN, seconds=5), self.arm.state), ("reset", "WAIT"))
        self.key("p")
        self.start()
        self.key("2")
        self.assertEqual(self.guide.results, [1, 2])

    def test_loss_and_stop_in_a_round(self):
        self.to_rounds()
        self.start()
        self.show(OPEN, frame={}, seconds=2)
        self.assertEqual(self.guide.step, "lost")
        self.start()                                                                # the same round goes on
        self.assertEqual((self.guide.step, len(self.guide.results)), ("go", 0))
        self.key("s")
        self.key("2")
        self.assertEqual(self.arm.state, "STOPPED")                                 # a result does not undo a stop
        self.assertEqual([(e["lost"], e["stopped"], e["level"]) for e in self.trials()], [(1, 1, 2)])

    def test_taking_back(self):
        self.to_rounds()
        self.start()
        self.key("t")                                                               # redo: no result
        self.assertEqual((self.guide.results, self.trials()[-1]["level"], self.arm.state), ([], None, "WAIT"))
        self.key("p")
        self.start()
        self.key("p")                                                               # means nothing in a round
        self.key("1")
        self.assertFalse(self.guide.placed)
        self.key("t")                                                               # wrong key: the result is gone
        self.assertEqual((self.guide.results, self.trials()[-1]["undone"]), ([], 1))
        self.key("1")
        self.assertEqual(self.guide.results, [])                                     # no round runs: no result

    def test_what_happened_is_noted(self):
        self.to_rounds()
        self.start()
        self.show(OPEN, frame=moved_to(up=-.08), seconds=1.5)
        self.show(FIST, frame=moved_to(up=-.08), seconds=1.2)
        self.show(FIST, frame=moved_to(up=.12), seconds=5)
        self.key("1")
        e = self.trials()[0]
        self.assertEqual(e["grips"], 1)
        self.assertGreaterEqual(e["best_hold"], HOLD_S)
        self.assertLess(e["first_grip_s"], e["lifted_s"])

    def test_opening_too_early_counts_nothing(self):
        self.start()
        self.show(OPEN, frame=moved_to(up=-.08), seconds=2)
        self.show(FIST, frame=moved_to(up=-.08), seconds=1.2)
        self.show(FIST, frame=moved_to(up=.10), seconds=2)
        self.show(OPEN, frame=moved_to(up=.10), seconds=1.2)
        self.assertEqual((self.guide.step, self.guide.stats["successes"]), ("lower", 0))
        self.assertEqual(self.guide.view.message, "Keep your fist closed")

    def test_options(self):
        base = ["x", "mirror", "--arm-port", "/dev/a", "--guide"]
        with patch.object(sys, "argv", base + ["--hand-port", "/dev/b"]):
            self.assertTrue(linux_teleop.arguments().guide)
        for bad in (base, base + ["--hand-port", "/dev/b", "--by-joint"]):
            with patch.object(sys, "argv", bad), patch("sys.stderr"), self.assertRaises(SystemExit):
                linux_teleop.arguments()


@unittest.skipIf(cv2 is None, "OpenCV required")
class PictureTests(GuideTests):
    """The window as the display thread draws it. (Runs the steps above once more, with a picture each time.)"""
    def show(self, digits, frame=None, seconds=DT, key=0xFF):
        step = super().show(digits, frame, seconds, key)
        self.picture()
        return step

    def picture(self, body=None):
        import numpy as np
        from dashboard_thread import draw, snapshot
        body = world(**POSE)["human_arm"] if body is None else body
        body.setdefault("points", {})
        out = draw(dict(image=np.zeros((480, 640, 3), np.uint8), mirrored=False, roi=None, live=snapshot(self.both),
                        arm=body, fps=15, elapsed_ms=61000, filtered=True, view="Camera", recording=True))
        self.assertEqual(out.shape, (608, 1624, 3))
        return out

    def test_the_window_survives_anything(self):
        import numpy as np
        import ui_kit
        from types import SimpleNamespace
        from play_view import draw_play
        stops = set()
        for step in ("seat", "pose", "sign", "ready", "lower", "fist", "lift", "open", "done", "lost", "stopped",
                     "reset", "next", "go", "judge", "result", "final", "cheer", "unknown", None):
            for g in (SimpleNamespace(step=step), SimpleNamespace(
                    step=step, progress=.6, seconds=1.8, t=3.1, hand=(300, 260), target=(300, 300), message="Go on",
                    stats=dict(tries=2), fingers=[180] * 5, warn="Low supply voltage 10.2 V", fps=15.0, clock="01:12",
                    recording=True, fault=True, camera=np.zeros((480, 640, 3), np.uint8), robot=None)):
                out = np.zeros((608, 1624, 3), np.uint8)
                draw_play(out, g, ui_kit)
                self.assertGreater(int(out[2, 2].min()), 200)                       # white, all painted
                red = (out[..., 2] > 200) & (out[..., 1] < 130) & (out[..., 0] < 140)
                self.assertGreater(int(red[480:].sum()), 500, step)                 # the red STOP key is there


class OldModesTests(FollowRig):
    def test_without_the_guide_nothing_changes(self):
        r = self.rig()                                              # goes LIVE by itself, as before
        self.assertFalse(r.c.ask_go)


if __name__ == "__main__":
    unittest.main()
