"""Beginner mode: the arm moves only after a V sign, and the window leads through one grasp."""
import sys
import json
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "vision"))
import linux_teleop
from guide import DONE_S, FEEL, FEEL_KEEP, FEEL_MOST_S, GOT_S, HOLD_S, JUDGE_S, NAME_LETTERS, NOTICE, MISSES, ROUND_S, TRY_HOLD_S, TRY_MOST_S, TRY_S, VERSIONS, Guide, is_rock, is_v
from hand_link import HandLink, MirrorWithHand
from test_arm_mirror import world
import arm_side
from arm_mirror import MirrorControl
from hand_follow import SCALE
from test_hand_follow import POSE, START, FollowRig, moved_to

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


class GuideRig(FollowRig):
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
        self.type("1Tester\r\r\r")
        self.show(OPEN, seconds=.3)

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

    def type(self, letters):
        """As vision/main.py does it: first the welcome page, what is left goes on to the arm."""
        for k in letters:
            self.show(None, key=self.both.typed(ord(k)))

    def key(self, k):
        self.show(OPEN, key=ord(k))

    def start(self):
        self.show(V, seconds=1.2)
        self.show(OPEN, seconds=1.2)
        self.assertEqual(self.arm.state, "LIVE", (self.guide.step, self.arm.view_issue))


class GuideTests(GuideRig):
    def press(self, button):
        from play_welcome import BUTTONS
        x, y, w, h = BUTTONS[self.guide.page][button]
        self.both.click(x + w // 2, y + h // 2)
        self.show(V)

    def test_a_participant_gives_a_name_and_agrees(self):
        self.key("r")
        self.show(V, seconds=8)
        self.assertEqual((self.guide.step, self.guide.view.page, self.arm.state), ("welcome", "who", "WAIT"))
        self.both.click(1, 1)                                       # beside the buttons
        self.type("x\r")
        self.assertEqual(self.guide.page, "who")
        self.press("guest")
        self.type("\r  \r")                                        # no name, no way on
        self.press("next")
        self.assertEqual(self.guide.page, "name")
        self.type("Sqq RGTP 201x\b")                                # letters here, not stop, quit, redo ...
        self.assertEqual((self.arm.state, self.guide.view.name), ("WAIT", "Sqq RGTP 201"))
        self.press("next")
        self.press("back")
        self.assertEqual((self.guide.page, self.guide.typing), ("name", "Sqq RGTP 201"))
        self.type("\r")
        self.show(V, seconds=5)
        self.assertEqual((self.guide.page, self.arm.state), ("notes", "WAIT"))      # not agreed yet
        self.assertEqual([e for e in self.log if e["kind"] == "participant"][-1]["name"], "Tester")
        self.press("agree")
        self.assertEqual((self.guide.page, self.show(V, seconds=5), self.arm.state), ("watch", "welcome", "WAIT"))   # the film
        self.press("back")
        self.press("agree")
        self.press("next")
        entry = [e for e in self.log if e["kind"] == "participant"][-1]
        self.assertEqual([entry[k] for k in ("name", "role", "person", "agreed_to")],
                         ["Sqq RGTP 201", "guest", self.guide.person, NOTICE])
        self.show(OPEN, seconds=.3)
        self.assertTrue(self.guide.practising)
        self.start()
        self.key("s")
        self.assertEqual(self.arm.state, "STOPPED")                 # the keys are keys again
        self.assertEqual((self.both.typed(ord("q")), self.both.typed(27)), (ord("q"), 27))

    def test_a_team_member_goes_straight_in(self):
        for way in ("key", "mouse"):
            self.key("r")
            self.type("2") if way == "key" else self.press("team")
            self.assertEqual((self.show(OPEN, seconds=.3), self.arm.state), ("next", "WAIT"), way)
            self.start()
            self.assertEqual(self.guide.step, "go")
            self.key("2")
            self.assertEqual((self.trials()[-1]["role"], self.trials()[-1]["name"]), ("team", "Team member"))

    def test_the_name_has_an_end_and_esc_still_leaves(self):
        self.key("r")
        self.type("1" + "x" * 60)
        self.assertEqual(len(self.guide.typing), NAME_LETTERS)
        self.assertEqual((self.both.typed(27), self.both.typed(255)), (27, 255))

    def test_a_name_stands_with_its_results(self):
        self.to_rounds()
        self.start()
        self.key("1")
        self.assertEqual(self.trials()[0]["name"], "Tester")
        self.key("r")
        self.type("1Next One\r\r\r")
        self.assertEqual((self.guide.name, self.guide.results), ("Next One", []))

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
        self.assertEqual(self.guide.step, "feel_up")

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

    def go(self, way, to, seconds=2.0, digits=OPEN):
        """The hand goes evenly from one place to the next."""
        n = round(seconds / DT)
        for i in range(1, n + 1):
            self.show(digits, frame=moved_to(**{k: way.get(k, 0) + (to.get(k, 0) - way.get(k, 0)) * i / n for k in {*way, *to}}))
        return to

    def test_first_the_ways_of_the_hand(self):
        self.start()
        at, steps, low = {}, [], 1.0
        for to in (dict(up=.10), dict(up=.10, side=.16, away=-.05), dict(up=.10, side=.10, away=-.05),
                   dict(up=.10, side=.02, away=.08), dict(up=.10, side=-.18, away=.02)):
            at = self.go(at, to)
            self.show(OPEN, frame=moved_to(**at), seconds=1.4)
            steps.append(self.guide.step)
        self.assertEqual(steps[0], "feel_left")
        self.assertEqual(steps[1], "feel_out")
        self.assertEqual(steps[3], "feel_right")
        self.assertEqual(steps[4], "lower")
        self.assertLess(self.guide.last - self.guide.arm.not_before, 40)
        self.guide.new_operator()
        self.assertEqual(self.guide.feel, 0)                        # everybody once

    def test_pushing_at_the_camera_is_not_the_way_to_the_bowl(self):
        self.start()
        at = self.go({}, dict(up=.10))
        self.show(OPEN, frame=moved_to(**at), seconds=.8)
        at = self.go(at, dict(up=.10, away=.09), 1.5)
        self.show(OPEN, frame=moved_to(**at), seconds=.3)
        self.assertEqual((self.guide.step, self.guide.view.message), ("feel_left", "Not to the camera: close to your face"))

    def test_meanwhile_the_palm_stays_above_what_is_on_the_table(self):
        self.start()
        high = lambda: self.r.m.points(self.r.state)["palm"][1]
        before = high()
        self.show(OPEN, seconds=1)
        self.assertAlmostEqual(high(), before, delta=.005)          # it does not rise by itself
        at = self.go({}, dict(up=.12))
        self.show(OPEN, frame=moved_to(**at), seconds=.8)
        for to in (dict(up=-.10), dict(up=-.10, side=.15), dict(up=-.10, side=-.15)):
            at = self.go(at, to)
            if self.guide.step in FEEL:
                self.assertGreater(high(), FEEL_KEEP - .02, to)
        self.guide.feel = len(FEEL)
        self.arm.follow.least_up = 0.0
        last = high()
        for _ in range(40):                                         # then slowly down, not at once
            self.show(OPEN, frame=moved_to(**at))
            self.assertGreater(high(), last - .02)
            last = high()
        self.assertLess(last, .14)

    def test_reaching_out_can_be_done_from_far_out(self):
        # A walk through the tutorial on 2026-12-25: far out already, the step could not be done and took its 12 s.
        self.start()
        self.guide.feel = FEEL.index("feel_out")
        for near in (.29, .325, .345):
            self.guide.step, self.guide.got, self.guide.held = "feel_up", None, 0.0
            self.guide.feel = FEEL.index("feel_out")
            place = [near]
            model = Mock(points=lambda pose: dict(palm=(place[0], .24)))
            with patch.object(self.arm, "model", model):
                for i in range(40):
                    place[0] = min(.357, near + .005 * i)
                    self.guide.last += DT
                    self.guide._feel(self.guide.last, DT)
                    if self.guide.feel > FEEL.index("feel_out"):
                        break
            self.assertEqual(self.guide.feel, FEEL.index("feel_out") + 1, near)
            self.assertLess(i * DT, 2.5, near)

    def test_what_was_done_stays_done(self):
        # 2026-12-24 22:58: "Got it!" came, the hand moved on, it was taken back and the step took 14 s.
        self.start()
        at = self.go({}, dict(up=.10))
        for _ in range(60):
            self.show(OPEN, frame=moved_to(**at))
            if self.guide.view.got:
                break
        self.assertTrue(self.guide.view.got)
        self.show(OPEN, frame=moved_to(up=0), seconds=GOT_S / 2)
        self.assertEqual((self.guide.step, self.guide.view.progress), ("feel_up", 1.0))
        self.show(OPEN, frame=moved_to(up=0), seconds=GOT_S)
        self.assertEqual(self.guide.step, "feel_left")
        self.assertFalse(self.guide.view.got)

    def grasp(self, side=0.0):
        """From the open hand to the hand open again, at this place."""
        for i in range(30):
            self.show(OPEN, frame=moved_to(up=-.004 * min(i, 20)))
        self.show(FIST, frame=moved_to(up=-.08), seconds=1.2)
        at = self.go(dict(up=-.08), dict(up=.14), digits=FIST)
        self.show(FIST, frame=moved_to(**at), seconds=HOLD_S + 1)
        self.assertEqual(self.guide.step, "open")
        at = self.go(at, dict(up=.14, side=side, away=-.05 if side else 0), digits=FIST)
        self.show(OPEN, frame=moved_to(**at), seconds=1.0)
        return self.guide.step

    def test_opened_beside_the_bowl_is_no_success(self):
        self.start()
        self.guide.feel = len(FEEL)
        for _ in range(MISSES):
            self.assertEqual((self.grasp(), self.guide.view.message), ("lower", "First left to the bowl, then open. Again!"))
        self.assertEqual(self.grasp(), "done")                      # nobody is kept here for ever

    def test_practise_again(self):
        from play_view import buttons
        self.start()
        self.guide.feel = len(FEEL)
        self.assertEqual(self.grasp(side=.16), "done")
        self.assertIn("n", buttons(self.guide.view))
        self.mouse("n")
        self.assertEqual((self.guide.step, self.arm.state, self.guide.practising), ("lower", "LIVE", True))
        self.key("n")                                               # only there
        self.assertEqual(self.guide.step, "lower")

    def test_nobody_gets_stuck_and_nobody_sweeps_the_table(self):
        self.start()
        self.show(OPEN, seconds=FEEL_MOST_S + 6)
        self.assertEqual((self.guide.step, self.guide.view.message), ("feel_up", "A little higher"))
        self.show(OPEN, frame=moved_to(up=.05), seconds=2)          # high enough, though not all the way
        self.assertEqual(self.guide.step, "feel_left")
        self.show(OPEN, frame=moved_to(up=.05), seconds=3 * FEEL_MOST_S + 3)
        self.assertEqual(self.guide.step, "lower")

    def test_the_ways_go_on_after_a_loss(self):
        self.start()
        at = self.go({}, dict(up=.10))
        self.show(OPEN, frame=moved_to(**at), seconds=.8)
        self.show(OPEN, frame={}, seconds=3)
        self.assertEqual(self.guide.step, "lost")
        self.show(OPEN, frame=moved_to(**at), seconds=2)
        self.assertEqual((self.arm.state, self.guide.step), ("LIVE", "feel_left"))

    def test_one_round(self):
        self.start()
        self.guide.feel = len(FEEL)
        for i in range(30):
            self.show(OPEN, frame=moved_to(up=-.004 * min(i, 20)))
        self.assertEqual(self.guide.step, "fist")
        self.assertEqual(self.show(FIST, frame=moved_to(up=-.08), seconds=1.2), "lift")
        seen = []
        for i in range(12):
            self.show(FIST, frame=moved_to(up=-.08 + .02 * i))
            seen.append(self.guide.view.progress)
        for _ in range(10):
            self.show(FIST, frame=moved_to(up=.14))
            seen.append(self.guide.view.progress)
        self.assertTrue(any(0 < p < 1 for p in seen))
        self.assertEqual(self.show(FIST, frame=moved_to(up=.14), seconds=HOLD_S), "open")
        self.go(dict(up=.14), dict(up=.14, side=.16, away=-.05), digits=FIST)
        self.assertEqual(self.guide.step, "open")
        self.assertEqual(self.show(OPEN, frame=moved_to(up=.14, side=.16, away=-.05), seconds=1.5), "done")
        self.assertEqual(self.guide.stats["successes"], 1)
        self.assertGreaterEqual(self.guide.stats["best_hold"], TRY_HOLD_S)
        self.assertEqual((self.show(OPEN, seconds=DONE_S + 2), self.arm.state), ("next", "WAIT"))       # once is enough
        self.show(OPEN, seconds=5)
        self.assertEqual(self.arm.state, "WAIT")
        self.assertIn("done", [e["step"] for e in self.log if e.get("kind") == "guide"])
        self.key("r")
        self.assertEqual(self.guide.stats["tries"], 0)

    def test_the_practice_ends_without_any_success(self):
        self.start()
        self.guide.feel = len(FEEL)
        self.show(OPEN, frame=moved_to(up=.08), seconds=TRY_S - 3)                          # never goes down
        self.assertEqual(self.guide.step, "lower")
        self.assertEqual(self.show(OPEN, frame=moved_to(up=.08), seconds=4), "done")
        self.mouse("n")                                             # once more, with the whole time
        self.show(OPEN, frame=moved_to(up=.08), seconds=TRY_S - 3)
        self.assertEqual(self.guide.step, "lower")

    def test_a_closed_hand_has_a_little_longer(self):
        self.start()
        self.guide.feel = len(FEEL)
        for i in range(30):
            self.show(OPEN, frame=moved_to(up=-.004 * min(i, 20)))
        self.show(FIST, frame=moved_to(up=-.08), seconds=TRY_S)
        self.assertEqual(self.guide.step, "lift")                   # closed, never lifted
        self.assertEqual(self.show(FIST, frame=moved_to(up=-.08), seconds=TRY_MOST_S - TRY_S + 1), "done")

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
            self.show(OPEN, seconds=.5)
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

    def away(self, side=-.25, up=.10, seconds=2.5):
        self.show(OPEN, frame=moved_to(side=side, up=up), seconds=seconds)
        self.assertGreater(abs(self.r.state[1] - START[1]), 200)

    def test_every_round_begins_at_the_start_pose(self):
        # 2026-12-24 21:52: round two began over the bowl, 40 deg round; the hand had to be 40 cm behind the shoulder.
        self.to_rounds()
        for i in range(2):
            self.start()
            self.away()
            self.key("2")
            self.assertEqual((self.arm.state, self.guide.step), ("HOME", "home"))        # at once, with the warning
            self.show(V, seconds=1)                                                      # too early: means nothing
            self.assertEqual(self.arm.state, "HOME")
            while self.arm.state == "HOME":
                self.show(OPEN)
            self.show(OPEN)
            self.assertEqual((self.arm.state, self.r.state, self.guide.step), ("WAIT", dict(START), "result"))
            self.show(V, seconds=8)
            self.assertEqual((self.guide.step, self.r.state), ("reset", dict(START)), i) # the sponge is not back yet
            self.key("p")
            self.show(OPEN, seconds=1)
            self.assertEqual((self.arm.state, self.r.state, self.guide.step), ("WAIT", dict(START), "next"))
            self.show(V, frame=moved_to(side=.1), seconds=1.2)                           # the hand is elsewhere now
            self.show(OPEN, frame=moved_to(side=.1), seconds=1.5)
            self.assertEqual(self.arm.state, "LIVE")
            for m in START:
                self.assertAlmostEqual(self.r.state[m], START[m], delta=25)              # and the arm does not jump
            self.key("0")
            self.key("p")
            self.show(OPEN, seconds=6)
            if i == 0:
                self.guide.results.pop()

    def test_after_every_round_it_goes_back_and_lets_go(self):
        # 2026-12-24: after the third round the arm stayed where it was, with the sponge in its fist.
        self.to_rounds()
        for i, end in enumerate(("e", "time", "0")):
            if i:
                self.key("p")
            self.start()
            self.show(OPEN, frame=moved_to(side=-.2, up=.10), seconds=2)
            self.show(FIST, frame=moved_to(side=-.2, up=.10), seconds=2)
            hand = self.both.hand
            self.assertEqual(max(hand.fingers), 0)
            if end == "time":
                self.show(FIST, frame=moved_to(side=-.2, up=.10), seconds=ROUND_S - 3.5)
                while self.arm.state == "LIVE":
                    self.show(FIST, frame=moved_to(side=-.2, up=.10))
            else:
                self.key(end)
            self.assertEqual(self.arm.state, "HOME", end)
            held = list(hand.fingers)                                # it holds on, on the way
            self.assertLess(max(held), 40)
            self.assertTrue(self.guide.view.moving)
            while self.arm.state == "HOME":
                self.assertEqual(hand.fingers, held, end)
                self.show(FIST)
            self.assertEqual((self.arm.state, self.r.state), ("WAIT", dict(START)), end)
            self.show(FIST, seconds=1.5)                             # whatever the operator's hand does
            self.assertEqual(min(hand.fingers), 180, end)
            if end != "0":
                self.key("0")
            self.show(FIST, seconds=5)
            self.assertEqual((self.r.state, min(hand.fingers)), (dict(START), 180), end)
        self.assertEqual(self.guide.step, "final")

    def test_stop_on_the_way_back_holds_the_sponge(self):
        self.to_rounds()
        self.start()
        self.show(OPEN, frame=moved_to(side=-.2, up=.10), seconds=2)
        self.show(FIST, frame=moved_to(side=-.2, up=.10), seconds=2)
        self.key("e")
        self.show(FIST, seconds=.3)
        self.key("s")
        at = dict(self.r.state)
        self.show(OPEN, seconds=5)
        self.assertEqual((self.arm.state, self.r.state), ("STOPPED", at))
        self.assertLess(max(self.both.hand.fingers), 40)
        self.key("g")
        self.show(OPEN, seconds=8)
        self.assertEqual((self.r.state, min(self.both.hand.fingers)), (dict(START), 180))

    def test_after_practice_it_goes_back_by_itself(self):
        self.start()
        self.away()
        self.key("t")
        self.assertEqual(self.arm.state, "HOME")
        self.show(OPEN, seconds=6)
        self.assertEqual((self.guide.step, self.r.state), ("next", dict(START)))

    def test_stop_on_the_way_back(self):
        self.start()
        self.away()
        self.key("t")
        self.show(OPEN, seconds=.5)
        self.key("s")
        at = dict(self.r.state)
        self.show(V, seconds=5)
        self.assertEqual((self.arm.state, self.r.state), ("STOPPED", at))
        self.key("g")
        self.show(OPEN, seconds=6)
        self.assertEqual((self.arm.state, self.r.state), ("WAIT", dict(START)))

    def test_not_getting_back_is_not_the_end(self):
        self.start()
        self.away()
        self.r.bus.send_pose.side_effect = lambda pose: self.r.state.update({m: v for m, v in pose.items() if m != 1})
        self.key("t")
        self.show(OPEN, seconds=15)                                                      # the base is held by something
        self.assertIn(self.arm.state, ("WAIT", "STOPPED"))

    def mouse(self, key):
        """Press the button for this key in the window, as vision/main.py does."""
        from play_view import buttons
        x, y, w, h = buttons(self.guide.view)[key]
        self.both.click(x + w // 2, y + h // 2)
        self.show(OPEN, key=self.both.typed(255))

    def test_a_whole_session_with_the_mouse_only(self):
        self.key("r")
        for button in ("guest",):
            self.press(button)
        self.type("Ann")
        self.press("next")
        self.press("agree")
        self.press("next")
        self.show(OPEN, seconds=.3)
        self.mouse("t")                                             # skip the practice
        self.show(OPEN, seconds=.3)
        for level in (2, 1, 0):
            self.start()
            self.mouse("e")
            self.assertEqual((self.guide.step, self.arm.state), ("judge", "HOME"))
            self.mouse(str(level))
            self.show(OPEN, seconds=.5)
            self.assertEqual((self.guide.step, self.guide.results[-1]), ("result", level))
            self.show(OPEN, seconds=5)
            if len(self.guide.results) < 3:
                self.assertEqual(self.guide.step, "reset")
                self.mouse("p")
                self.show(OPEN, seconds=3)
        self.assertEqual(self.guide.step, "final")
        self.mouse("c")
        self.assertEqual(self.guide.step, "judge")
        self.mouse("2")
        self.assertEqual(self.guide.results, [2, 1, 2])
        self.assertEqual([(e["level"], e.get("timeout"), e.get("corrected")) for e in self.trials()],
                         [(2, False, None), (1, False, None), (0, False, None), (2, None, True)])
        self.show(OPEN, seconds=5)
        self.mouse("r")
        self.assertEqual((self.guide.page, self.guide.person), ("who", 4))

    def test_the_way_of_following_changes_only_while_the_arm_waits_at_its_start(self):
        from play_view import buttons
        self.to_rounds()
        self.show(OPEN, seconds=.3)
        self.assertEqual((self.guide.tracking, self.arm.follow.lifts, self.guide.view.tracking), ("V1", False, VERSIONS["V1"]))
        self.mouse("a")
        self.assertEqual((self.guide.tracking, self.arm.follow.lifts), ("V2", True))
        self.mouse("a")
        self.key("a")
        self.assertEqual((self.guide.tracking, self.arm.follow.lifts), ("V2", True))
        self.guide.round = dict(start=0, end=None)                  # within a round, also while the arm waits
        self.assertFalse(self.guide.may_change())
        self.guide.round = None
        for state in ("LIVE", "HOME", "STOPPED"):
            with patch.object(self.arm, "state", state):
                self.assertFalse(self.guide.may_change(), state)
                self.guide._change_tracking(self.r.t)
        self.assertEqual(self.guide.tracking, "V2")
        self.assertTrue(self.guide.may_change())
        with patch.object(self.arm, "present", {**self.arm.home, 2: self.arm.home[2] + 137}):      # it did not get home
            self.assertFalse(self.guide.may_change())
        self.guide.new_operator()                                   # the next person keeps it
        self.assertEqual((self.guide.tracking, self.guide.may_change()), ("V2", False))
        self.assertIn("a", buttons(SimpleNamespace(step="next", may_change=True)))
        self.assertNotIn("a", buttons(SimpleNamespace(step="go", may_change=False)))

    @unittest.skipIf(cv2 is None, "needs OpenCV")
    def test_the_way_of_following_is_always_shown(self):
        import numpy as np
        import ui_kit
        from play_view import TRACKING, draw_play
        x, y, w, h = TRACKING
        seen = []
        for tracking, may in ((None, False), (VERSIONS["V1"], True), (VERSIONS["V2"], True), (VERSIONS["V1"], False), (VERSIONS["V2"], False)):
            out = np.zeros((608, 1624, 3), np.uint8)
            draw_play(out, SimpleNamespace(step="next", tracking=tracking, may_change=may, t=0.0), ui_kit)
            seen.append(out[y:y + h, x:x + w].copy())
        for i, a in enumerate(seen):
            for b in seen[i + 1:]:
                self.assertTrue((a != b).any())

    def test_stop_and_resume_with_the_mouse(self):
        self.start()
        self.mouse("s")
        self.assertEqual((self.arm.state, self.guide.step), ("STOPPED", "stopped"))
        self.mouse("G")
        self.show(OPEN, seconds=1)
        self.assertEqual(self.arm.state, "LIVE")
        self.both.click(616, 540)
        self.assertEqual(self.both.typed(255), ord("q"))
        self.assertEqual(self.both.typed(255), 255)                 # once
        self.both.click(1600, 300)                                  # beside everything
        self.assertEqual(self.both.typed(255), 255)

    def test_a_key_comes_before_a_click(self):
        self.start()
        self.both.click(616, 540)
        self.assertEqual(self.both.typed(ord("s")), ord("s"))
        self.assertEqual(self.both.typed(255), ord("q"))

    def test_buttons_do_not_overlap(self):
        from types import SimpleNamespace
        from play_view import buttons
        from play_welcome import BUTTONS
        pages = [buttons(SimpleNamespace(step=step, practising=p, may_change=True)) for p in (False, True) for step in
                 ("sign", "go", "judge", "reset", "next", "home", "result", "final", "cheer", "stopped", "lost")]
        for page in pages + list(BUTTONS.values()):
            for a, (x, y, w, h) in page.items():
                self.assertTrue(0 <= x and 0 <= y and x + w <= 1624 and y + h <= 608 and w >= 100 and h >= 44, a)
                for b, (u, v, m, n) in page.items():
                    self.assertTrue(a == b or x + w <= u or u + m <= x or y + h <= v or v + n <= y, (a, b))

    def test_asking_again_can_be_left(self):
        self.to_rounds()
        self.start()
        self.key("1")
        self.key("c")
        self.assertEqual(self.guide.step, "judge")
        self.key("c")
        self.assertEqual((self.show(OPEN), self.guide.results), ("reset", [1]))
        self.key("c")
        self.show(OPEN, seconds=JUDGE_S + 1)
        self.assertEqual((self.guide.step, self.guide.results), ("reset", [1]))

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
        self.assertEqual((self.guide.results, self.trials()[-1]["level"], self.arm.state), ([], None, "HOME"))
        self.show(OPEN, seconds=1)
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
        self.guide.feel = len(FEEL)
        self.show(OPEN, frame=moved_to(up=-.08), seconds=2)
        self.show(FIST, frame=moved_to(up=-.08), seconds=1.2)
        self.show(FIST, frame=moved_to(up=.10), seconds=.3)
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
        for step in ("welcome", "seat", "pose", "sign", "ready", "lower", "fist", "lift", "open", "done", "lost", "stopped", *FEEL,
                     "home", "reset", "next", "go", "judge", "result", "final", "cheer", "unknown", None):
            for g in (SimpleNamespace(step=step), SimpleNamespace(
                    step=step, progress=.6, seconds=1.8, t=3.1, hand=(300, 260), target=(300, 300), message="Go on",
                    stats=dict(tries=2), fingers=[180] * 5, warn="Low supply voltage 10.2 V", fps=15.0, clock="01:12",
                    recording=True, fault=True, camera=np.zeros((480, 640, 3), np.uint8), robot=None)):
                out = np.zeros((608, 1624, 3), np.uint8)
                draw_play(out, g, ui_kit)
                self.assertGreater(int(out[2, 2].min()), 200)                       # white, all painted
                red = (out[..., 2] > 200) & (out[..., 1] < 130) & (out[..., 0] < 140)
                self.assertGreater(int(red[480:].sum()), 500, step)                 # the red STOP key is there


class FreshStartTests(GuideRig):
    """The program has just been started: the arm has never moved, and no frame has come."""
    def fresh(self):
        self.r.c = self.arm = MirrorControl(
            self.r.bus, {m: (0, 4095) for m in START}, (1, 2, 3, 4), arm_side.signs("over"), range_deg=120, speed_deg=150,
            goal=dict(START), clock=lambda: self.r.t, log=self.r.lines.append, model=self.r.m, follow_hand=SCALE,
            base_band_deg=2, start_delay=0.0)
        self.r.state.update(START)
        hand = HandLink(Mock(write=len, in_waiting=0), wrist=True, timed_slew=True, wrist_fixed=10,
                        wrist_cal=dict(palm=0, back=180, neutral=90), log=self.log.append)
        self.both = MirrorWithHand(self.arm, hand)
        self.both.guide = self.guide = Guide(self.arm, hand)

    def test_the_first_person_of_a_run(self):
        for frames, letters in ((0, "2"), (3, "2"), (0, "1Ann\r\r\r"), (3, "1Ann\r\r\r")):
            with self.subTest((frames, letters)):
                self.fresh()
                for _ in range(frames):
                    self.show(OPEN)
                self.both.click(5, 5)                               # before any picture too
                self.type(letters)
                self.show(OPEN, seconds=1)
                self.assertEqual((self.arm.state, self.r.state), ("WAIT", dict(START)))
                self.start()

    def test_the_first_person_with_the_arm_away_from_its_place(self):
        self.fresh()
        self.type("2")
        self.show({}, frame={}, seconds=1)                          # nobody in the picture
        self.assertEqual(self.arm.state, "WAIT")



class StuckTests(GuideRig):
    """2026-12-25 16:29: locked beyond the bowl in round 2, and the only way out was to end the program."""
    def lock(self, turned=560):
        """The base stands over there and is not allowed back, as in the lab."""
        a = self.arm
        self.r.state[1] = a.goal[1] = START[1] + turned
        a.present = dict(self.r.state)
        a.blocked[1], a.floor[1] = self.r.state[1] - 22, self.r.state[1]

    def rounds(self, *levels):
        self.key("t")
        for level in levels:
            self.show(OPEN, seconds=5)
            self.key("p")
            self.start()
            self.key(str(level))
        self.show(OPEN, seconds=6)

    def home(self):
        self.show(OPEN, seconds=6)
        self.assertEqual((self.arm.state, self.arm.reason, self.arm.blocked), ("WAIT", "at the start pose", {}))
        self.assertAlmostEqual(self.r.state[1], START[1], delta=5)

    def test_in_a_round_it_comes_back_and_only_this_round_is_done_again(self):
        self.rounds(2)
        self.key("p")
        self.start()
        self.lock()
        self.key("h")
        self.home()
        self.assertEqual((self.guide.results, self.guide.step, self.guide.name), ([2], "reset", "Tester"))
        entry = [e for e in self.log if e["kind"] == "trial"][-1]
        self.assertEqual((entry["round"], entry["level"]), (2, None))
        self.assertEqual([e["blocked"] for e in self.log if e["kind"] == "freed"], [{1: START[1] + 538}])
        self.key("p")
        self.start()
        self.assertEqual(self.guide.step, "go")
        self.key("1")
        self.assertEqual(self.guide.results, [2, 1])

    def test_between_rounds_and_with_the_mouse(self):
        from play_view import buttons
        self.rounds(2)
        self.lock()
        x, y, w, h = buttons(self.guide.view)["h"]
        self.both.click(x + w // 2, y + h // 2)
        self.show(OPEN, key=self.both.typed(255))
        self.home()
        self.assertEqual(self.guide.results, [2])

    def test_while_the_result_is_asked_for(self):
        self.rounds(2)
        self.key("p")
        self.start()
        self.lock()
        self.key("e")
        self.key("h")
        self.home()
        self.assertEqual(self.guide.step, "judge")
        self.key("0")
        self.assertEqual(self.guide.results, [2, 0])

    def test_in_the_practice_a_new_sign_is_needed(self):
        self.start()
        self.lock()
        self.key("h")
        self.home()
        self.show(OPEN, seconds=4)
        self.assertEqual(self.arm.state, "WAIT")
        self.assertTrue(self.guide.practising)
        self.start()

    def test_after_a_stop_it_waits_for_g(self):
        self.start()
        self.lock()
        self.key("s")
        self.key("h")
        self.show(OPEN, seconds=3)
        self.assertEqual((self.arm.state, self.r.state[1]), ("STOPPED", START[1] + 560))
        self.key("g")
        self.home()

    def test_when_nothing_is_wrong(self):
        self.rounds(2)
        self.key("h")
        self.home()
        self.assertEqual(self.guide.results, [2])

    def test_the_window_says_so(self):
        from play_window import _warning
        self.start()
        self.assertIsNone(_warning(self.both))
        self.lock()
        self.assertIn("Press H", _warning(self.both))
        self.arm.blocked.clear()
        self.arm._set("WAIT", "could not reach the start pose")
        self.assertIn("Press H", _warning(self.both))


class FilmingTests(GuideRig):
    """Nobody is on the video before they agreed to it: it is black, and keeps running so that nothing piles up."""
    def test_the_video_is_black_until_the_consent(self):
        import time
        import numpy as np
        from dashboard_thread import DashboardThread
        film = Mock()
        thread = DashboardThread(lambda size: film)
        try:
            def frame():
                body = dict(world(**POSE)["human_arm"], points={})
                drawn = thread.drawn
                thread.submit(np.zeros((480, 640, 3), np.uint8), body, self.both, 15, 1000, True, "Camera")
                end = time.monotonic() + 5
                while (thread.drawn == drawn or len(thread.draw_ms) < thread.drawn) and time.monotonic() < end:
                    time.sleep(.005)
                self.assertIsNone(thread.trouble())
            self.key("r")
            for letters in ("1", "Ann", "\r"):
                frame()
                self.type(letters)
            frame()
            self.type("\r")
            frame()
            self.assertEqual((self.guide.page, film.write.call_count), ("watch", 5))        # also while the film is shown
            self.assertFalse(any(call.args[0].any() for call in film.write.call_args_list))
            self.type("\r")
            frame()
            self.assertEqual(film.write.call_count, 6)
            self.assertTrue(film.write.call_args.args[0].any())
        finally:
            thread.close()


@unittest.skipIf(cv2 is None or not hasattr(cv2, "QRCodeEncoder"), "needs OpenCV with QR codes")
class SurveyTests(unittest.TestCase):
    FORM = "https://docs.google.com/forms/d/e/1FAIpQLSd" + "aB3-_x9Z" * 6 + "/viewform"

    def window(self, step="final", line=FORM + "?entry.1234567890=P01", t=3.1, **more):
        import numpy as np
        import survey
        import ui_kit
        from play_view import draw_play
        g = SimpleNamespace(**{**dict(step=step, t=t, name="p7", guest=True, results=[2, 0, 1], rounds=3,
                                      tracking=("V1 Normal", "x"), may_change=False), **more})
        out = np.zeros((608, 1624, 3), np.uint8)
        with patch.object(survey, "_link", lambda: line):
            draw_play(out, g, ui_kit)
        return cv2.QRCodeDetector().detectAndDecode(out)[0]

    def test_a_participant_gets_the_form_with_the_number_filled_in(self):
        for step in ("final", "cheer"):
            for t in (0.0, 1.4, 3.1, 7.7):
                self.assertEqual(self.window(step, t=t), self.FORM + "?entry.1234567890=P07")

    def test_a_typed_name_never_goes_into_the_link(self):
        for name in ("Anna", "P1 Anna", "", None):
            self.assertEqual(self.window(name=name), self.FORM)

    def test_no_code_for_the_team_during_the_rounds_or_without_a_link(self):
        for more in (dict(guest=False), dict(step="next"), dict(step="judge"), dict(line=None)):
            self.assertEqual(self.window(**more), "")


@unittest.skipIf(cv2 is None, "needs OpenCV")
class FilmTests(unittest.TestCase):
    def test_every_step_has_its_film_and_the_window_goes_on_without(self):
        import numpy as np
        import play_film
        import ui_kit
        self.assertEqual(set(play_film._films()), {step[0] for step in play_film.STEPS.values()} | {"wrong", "all"})
        self.assertLess(abs(play_film.film_seconds("all") - 22.2), .2)
        for films in (play_film._films(), {}, {"up": [np.zeros(9, np.uint8)]}):      # there, missing, broken
            play_film._picture.cache_clear()
            with patch.object(play_film, "_films", lambda films=films: films):
                for age in (0, 1.1, 22.1, 500.0, float("nan"), None):
                    out = np.zeros((608, 1624, 3), np.uint8)
                    play_film.draw_watch(out, SimpleNamespace(page_age=age), ui_kit)
                    for step in play_film.STEPS:
                        for message in (None, "Not to the camera: close to your face"):
                            play_film.draw_practice(out, SimpleNamespace(age=age, got=False), ui_kit, step, .5, 1.0, message)
        play_film._picture.cache_clear()


class OldModesTests(FollowRig):
    def test_without_the_guide_nothing_changes(self):
        r = self.rig()                                              # goes LIVE by itself, as before
        self.assertFalse(r.c.ask_go)


if __name__ == "__main__":
    unittest.main()
