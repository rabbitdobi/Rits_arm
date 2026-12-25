"""A V sign starts the arm; one practice grasp, then three rounds that count (menu 2).

First everybody says who they are. A participant gives a name and agrees to NOTES; a team member goes straight to
the first round. Nobody is filmed before that (vision/dashboard_thread.py).

The practice and every round start with a V sign held for SIGN_S, so nobody reaching in to place the sponge is
surprised. Once started, the arm goes on by itself when it sees the operator again, and after S and G. In seven runs of 2026-12-24 (12 minutes) no such sign was seen by accident.
After the last round, index and little finger up (rock) starts the party. It moves nothing.

After the notes a participant sees the whole film once (vision/play_film.py).
Practice begins with an empty hand: up, to the side of the bowl, out, to the side of the sponge (FEEL; idea by
Antigravity). The hand's directions are not those of the room: who wants to go to the bowl pushes the hand at the
camera, and the arm only stretches. So left and out come one after the other, and that mistake is named. Meanwhile
the palm stays above what stands on the table. Then practice leads through one grasp step by step. The rounds follow the experiment plan (2026-12-24): the sponge into
the bowl within ROUND_S, no help on the way. The robot does not feel the sponge, so the person at the keyboard says
how a round went: 2 in the bowl, 1 only lifted (5 cm for 3 s), 0 missed.
As soon as a round is over, the last one too, the arm goes back to its start pose by itself and then opens its hand: a
sponge still held can be taken out. Only then that person reaches in, puts the sponge back, takes the hands out and
presses P, and only then a V counts. The start pose is the same in every round, and the V sign says anew where the
operator's hand is. Before the first round the sponge lies there already.
E ends a round early. Nobody has to answer: after JUDGE_S the round counts as missed. C asks again, until the next
round starts. Everything that can be chosen is a button in the window too, with its key on it (hand_link.click). T skips the practice, or takes the round back.
Every round is a line of kind "trial" in the hand log, and is printed. vision/play_view.py draws the window.
"""
import math
from types import SimpleNamespace

from vision.seat import Seat

# Shown before the first round of each person, who agrees to it. In the log as NOTICE: change it with the words.
NOTES = ("Your right hand moves the robot. It follows you.",
         "Keep your other hand and your body away from the robot.",
         "The sponge is clean. There are no chemicals.",
         "We film you, and your face is in the video. We blur it before we share the video.",
         "We keep your name, movements and results for our class project.",
         "You can stop at any time. Just say stop.")
NOTICE = "2026-12-24"
NAME_LETTERS = 24
# How the arm follows the hand; chosen in the window (key A), in the log with every round. docs/versions.md tells more.
# A new way gets a new name here; what a name stands for is not changed after it was used with participants.
VERSIONS = {"V1": ("V1  Normal", "as in the lab on 24 Dec, a399fb4"),
            "V2": ("V2  Lift help", "V1 + keeps the sponge high")}
AT_HOME = 60                    # motor counts, 5 deg: the loaded arm hangs 2-3 deg low
SIGN_S = 0.8                    # the V sign must be held this long ...
SIGN_GAP_S = 0.25               # ... with gaps no longer than this
GO_S = 5.0                      # after the sign the arm must start within this time, or a new sign is needed
UP, DOWN, APART = 110, 90, 50   # finger values: index and middle above UP, ring and little below DOWN
LOW, NOT_LOW = 0.14, 0.18       # robot palm: low enough to grasp; too high again
LIFTED, HOLD_S = 0.05, 3.0      # this much higher for this long
# The practice asks for less than a round's "lifted", which stays as it is: it only shows how it works (25 Dec: too strict).
TRY_LIFTED, TRY_HOLD_S = 0.03, 1.0
TRY_S, TRY_MOST_S = 40.0, 60.0  # with the sponge: after this long it is over anyway; with a closed hand a little later
DONE_S = 8.0                    # time to ask for another try (key N)
BOWL_DEG, MISSES = 15.0, 1      # base turned this far to the bowl's side: over it; so many tries before it goes on anyway
FEEL = ("feel_up", "feel_left", "feel_out", "feel_right")
FEEL_UP, FEEL_LEFT, FEEL_OUT, FEEL_RIGHT = 0.19, 12.0, 0.33, 12.0     # palm height, base deg, palm out, base deg
# First time on the arm (2026-12-24 22:58): the hand went left 50 cm in front of the shoulder and the base did not get
# to 30 deg in 12 s. On good ways to the bowl it is 12-22 cm in front. So it is told to stay close to the face.
FEEL_WAY, FEEL_FAR = 0.035, 0.345 # out by at least this much, or being out there already would do; as good as the end
# The goal is kept this high, once it was: the loaded shoulder hangs 3-5 cm lower, so the palm stays above 18 cm.
# Without the second (the palm itself) no way sideways.
FEEL_KEEP, FEEL_CLEAR = 0.235, 0.17
# There for FEEL_HOLD_S is done, and stays so: it is praised for GOT_S whatever the hand does. (Before, "Got it!" came
# and went, and 14 s were lost.) Say more after FEEL_HINT_S; go on anyway after FEEL_MOST_S.
FEEL_HOLD_S, GOT_S, FEEL_HINT_S, FEEL_MOST_S = 0.15, 0.6, 3.0, 7.0
ROUNDS = 3                      # from the experiment plan
# 24 whole grasps of 2026-12-24 (open hand, grip, 5 cm up, open again): median 16 s, 90% within 35 s, longest 58 s.
ROUND_S = 60.0
JUDGE_S = 20.0                  # how did it go? This long for an answer, then the round counts as missed
RESULT_S = 4.0                  # how long a round's result is shown
SETTLE_S = 0.3                  # a fist or an open hand counts after this long
SHOW_S = 0.8                    # while waiting, the window changes to a step that has lasted this long
NOTE_S = 2.5                    # a hint stays this long
# Start pose: elbow bend in degrees, hand above the shoulder in m. Wide (25 Dec: too strict): only what would start the
# arm wrongly is kept out, a hand in the lap, at the shoulder or stretched out (0 deg is also a wrong reading).
BEND, RAISED = (25, 155), (-0.20, 0.35)


def _sign_of(digits, up, down):
    """True if just these fingers are up, from five values (0 fist, 180 open, thumb first)."""
    if not isinstance(digits, (list, tuple)) or len(digits) != 5:
        return False
    if not all(isinstance(v, (int, float)) and math.isfinite(v) for v in digits):
        return False
    up, down = min(digits[i] for i in up), max(digits[i] for i in down)
    return up > UP and down < DOWN and up - down > APART


def is_v(digits):
    """Index and middle finger: go. The thumb is read too badly to matter."""
    return _sign_of(digits, (1, 2), (3, 4))


def is_rock(digits):
    """Index and little finger: we won."""
    return _sign_of(digits, (1, 4), (2, 3))


class Guide:
    def __init__(self, arm, hand):
        """arm: MirrorControl, hand: HandLink."""
        self.arm, self.hand = arm, hand
        self.tracking = "V1"                     # of VERSIONS; stays for the next person
        arm.ask_go = True
        self.let_go = False                      # open the robot's hand once the arm is back
        self.last = self.view = None
        self.person = 0
        self.new_operator()

    def new_operator(self):
        """The next person: everything from the beginning."""
        self.person += 1
        # Before anything starts, one choice per page: who, and for a participant name and notes; None: done.
        self.page, self.role = "who", None       # role: "team" or "guest"
        self.typing, self.name = "", None
        self.practising = True
        self.feel, self.near = 0, None           # which step of FEEL; nearest place of the palm in it
        self.got = None                          # since when this step of FEEL is done
        self.misses = 0                          # times the hand opened beside the bowl
        self.try_t = None                        # since when the practice with the sponge runs
        self.page_t = None                       # since when the page is there
        self.results = []                        # 2 in the bowl, 1 lifted, 0 missed
        self.asking = None                       # since when a result is asked for again (key C)
        self.placed = False                      # the sponge is back and nobody reaches in (key P)
        self.round = None                        # the running round: dict(start, grips, ...)
        self.shown = None                        # until when the last result is shown

        self.seat = Seat()
        self.step, self.since = "pose", None
        self.sign_t = self.sign_seen = None      # start and last sight of the V sign
        self.held = 0.0                          # seconds of the present hold
        self.low = None                          # palm height at the grasp
        self.closed = self.opened = None         # since when
        self.next = None                         # (step, since) the window may change to
        self.note, self.note_t = None, -math.inf
        self.started = False
        self.stats = dict(tries=0, successes=0, best_hold=0.0)

    def typed(self, key):
        """A key on the pages before the start belongs to them, also S, Q and R: the arm stands still there.

        Returns the key if it is not for them (255: nothing is left)."""
        if self.page is None or key in (255, 27):
            return key
        enter = key in (10, 13)
        if self.page == "who":
            if key in (ord("1"), ord("2")):
                self.choose("guest" if key == ord("1") else "team")
        elif self.page in ("notes", "watch"):
            if enter:
                self.choose("agree" if self.page == "notes" else "next")
        elif enter:
            self.choose("next")
        elif key in (8, 127):
            self.typing = self.typing[:-1]
        elif 32 <= key < 127 and len(self.typing) < NAME_LETTERS and (self.typing or key != 32):
            self.typing += chr(key)
        return 255

    def choose(self, button):
        """A button of the page now on the screen (play_welcome.BUTTONS)."""
        name = " ".join(self.typing.split())
        move = self.page, button
        if move == ("who", "guest"):
            self.role, self.page = "guest", "name"
        elif move == ("who", "team"):            # they know it all: straight to the first round
            self.role, self.name = "team", "Team member"
            self.practising = False
            self.placed = True
            self._enter()
        elif move == ("name", "next") and name:
            self.page = "notes"
        elif move == ("name", "back"):
            self.page = "who"
        elif move == ("notes", "back"):
            self.page = "name"
        elif move == ("notes", "agree"):
            self.name, self.page = name, "watch"         # the film, before anything moves
        elif move == ("watch", "back"):
            self.page = "notes"
        elif move == ("watch", "next"):
            self._enter()

    def _enter(self):
        self.page = None
        if self.hand.log is not None:
            self.hand.log(dict(kind="participant", t=self.last, person=self.person, role=self.role, name=self.name,
                               agreed_to=NOTICE if self.role == "guest" else None))
        print(f"Person {self.person}: {self.name} ({self.role})", flush=True)
        self._back()                             # everybody begins at the start pose

    def key(self, key, now):
        """Keys of the person beside the operator."""
        key = chr(key).lower() if 0 <= key < 256 else ""
        if key == "r":
            self.new_operator()
        elif key == "a":
            self._change_tracking(now)
        elif key == "e" and self.round is not None and self.round["end"] is None:
            self.round["end"] = now              # done before the time is up: how did it go?
            self.arm.pause("round ended")
            self._back()
        elif key in ("0", "1", "2") and self.round is not None:
            self._end_round(int(key), now)
        elif key in ("0", "1", "2") and self.results:
            self.asking = None
            if self.results[-1] != int(key):     # a wrong answer, or none in time
                self.results[-1] = int(key)
                self._record(dict(round=len(self.results), level=int(key), corrected=True), now)
            self.shown = now + RESULT_S
        elif key == "c" and self.round is None and self.results:
            self.asking = now if self.asking is None else None
            self.shown = None
        elif key == "p" and not self.practising and self.round is None and len(self.results) < ROUNDS:
            self.placed, self.asking = True, None
            self._back()                         # it is there already, unless something kept it from it
        elif key == "n" and self.practising and self.step == "done":
            self.misses, self.try_t = 0, None
            self._go("lower", now)
        elif key == "h":
            self._free(now)
        elif key == "t":
            if self.practising:
                self._rounds(now)
            elif self.round is not None:
                self._end_round(None, now)
            elif self.results:
                self._record(dict(round=len(self.results), level=None, undone=self.results.pop()), now)
                self.shown = None

    def _free(self, now):
        """The arm is stuck or limited: free it and bring it back, without leaving the program (2026-12-25 16:29: Q was
        the only way, in the middle of somebody's rounds). A running round does not count and is done again; the
        rounds before it stay. The practice goes on after a new V sign."""
        if self.arm.fault is not None:
            return
        if self.hand.log is not None:
            self.hand.log(dict(kind="freed", t=round(now, 3), step=self.step, blocked=dict(self.arm.blocked) or None))
        if self.round is not None and self.round["end"] is None:
            self._end_round(None, now)
        if self.practising:
            self.started = False
        self.arm.pause("freed with H")
        self.let_go = True
        self.arm.free()

    def may_change(self):
        """The way of following changes only while the arm waits at its start, never within a practice or round."""
        home, at = self.arm.home, self.arm.present or self.arm.goal
        return (self.arm.follow is not None and self.page is None and self.arm.state == "WAIT" and not self.arm.go
                and self.round is None and not (self.started and self.practising)
                and len(self.results) < ROUNDS                  # after the last one the questionnaire is there
                and all(abs(at[m] - home[m]) <= AT_HOME for m in home))        # it also waits where it got stuck

    def _change_tracking(self, now):
        """V2: with the sponge lifted the palm keeps its height and comes in a little (hand_follow.Carry)."""
        if not self.may_change():
            return
        self.tracking = "V2" if self.tracking == "V1" else "V1"
        self.arm.follow.lifts = self.tracking == "V2"
        if self.hand.log is not None:
            self.hand.log(dict(kind="tracking", t=round(now, 3), tracking=self.tracking))
        print(f"Arm following: {self.tracking} ({VERSIONS[self.tracking][1]})", flush=True)

    def _rounds(self, now):
        """Practice is over: the arm waits for the sponge and the first V sign."""
        self.arm.follow.least_up = 0.0
        self.practising, self.placed, self.note = False, True, None      # the sponge lies there already
        self.arm.pause("before the first round")
        self._back()

    def _back(self):
        """To the start pose, then open the hand (hand_link). Nothing if it is there or on its way."""
        self.let_go = True
        if self.arm.state != "HOME" and (self.arm.zero is not None or self.arm.goal != self.arm.home):
            self.arm.go_home()

    def _end_round(self, level, now):
        r, self.round, self.placed = self.round, None, False
        self.arm.pause("between rounds")
        self._back()
        entry = dict(round=len(self.results) + 1, level=level, seconds=round((r["end"] or now) - r["start"], 1),
                     timeout=r["timeout"], first_grip_s=r["grip"], lifted_s=r["lifted"], grips=r["grips"],
                     best_hold=round(r["best"], 1), lost=r["lost"], stopped=r["stopped"], tracking=self.tracking)
        if level is not None:
            self.results.append(level)
            self.shown = now + RESULT_S
        self._record(entry, now)

    def _record(self, entry, now):
        entry = dict(kind="trial", t=round(now, 3), person=self.person, name=self.name, role=self.role, **entry)
        if self.hand.log is not None:
            self.hand.log(entry)
        words = {None: "taken back", 0: "missed", 1: "lifted", 2: "in the bowl"}[entry["level"]]
        print(f"Person {self.person}, round {entry['round']}: {words}"
              + (f", {entry['seconds']} s" if "seconds" in entry else ""), flush=True)

    def _go(self, step, now):
        if step != self.step:
            self.step, self.since = step, now
            self.held, self.closed, self.opened = 0.0, None, None
            if self.hand.log is not None:
                self.hand.log(dict(kind="guide", t=round(now, 3), step=step, **self.stats))

    def _hint(self, text, now):
        self.note, self.note_t = text, now

    def _sign(self, digits, now):
        """How much of the V sign is done, 0 to 1."""
        if is_v(digits):
            if self.sign_t is None:
                self.sign_t = now
            self.sign_seen = now
        elif self.sign_seen is None or now - self.sign_seen > SIGN_GAP_S:
            self.sign_t = self.sign_seen = None
        return 0.0 if self.sign_t is None else min(1.0, (self.sign_seen - self.sign_t) / SIGN_S)

    def update(self, frame, now):
        dt = 0.0 if self.last is None else max(0.0, min(0.2, now - self.last))
        self.last = now
        if self.since is None:
            self.since = now
        body = frame.get("human_arm") or {}
        other = body.get("operator") == "other person"
        fingers = (frame.get("targets") or {}).get("fingers") or {}
        digits = fingers.get("targets_0_180") if fingers.get("valid") else None
        back = self.seat.update(body, now)
        progress = 0.0
        if self.page is not None:
            self.sign_t = self.sign_seen = None
            self.arm.pause("before the welcome page")
            self._go("welcome", now)
        elif self.arm.state == "STOPPED":
            self.sign_t = self.sign_seen = None
            self._go("stopped", now)
        elif self.arm.state == "HOME":
            self.sign_t = self.sign_seen = None
            if self.shown is not None and now < self.shown:
                self.shown = now + RESULT_S      # first the warning that it moves, then the result
            if self.round is not None:
                self._go("judge", now)           # the question can be answered meanwhile; it warns too
            else:
                self._go("home", now)
        elif self.arm.state != "LIVE":
            progress = self._waiting(body, digits, back, other, now)
        else:
            self.started, self.let_go = True, False
            self.sign_t = self.sign_seen = None
            progress = self._practice(digits, now, dt) if self.practising else self._play(now, dt)
        self._watch_round(now)
        self._draw(body, digits, progress, now)

    def _pose(self, body):
        """None if the arm is not seen, else a hint for a better start pose, or ""."""
        raw = self.arm.last_raw
        if not raw or raw.get("elbow") is None or raw.get("shoulder") is None:
            return None
        from hand_follow import hand_at
        up = hand_at(0.0, raw["shoulder"], raw["elbow"])[2]
        if up < RAISED[0]:
            return "Raise your hand"
        if up > RAISED[1]:
            return "Lower your hand a little"
        if raw["elbow"] < BEND[0]:
            return "Hand a little closer to you"
        if raw["elbow"] > BEND[1]:
            return "Reach out a little"
        return ""

    def _waiting(self, body, digits, back, other, now):
        if self.started and (self.practising or (self.round is not None and self.round["end"] is None)):
            self.arm.give_go(now + GO_S)         # in the middle of it: no new sign, it goes on once it sees them
            self._go("seat" if back else "lost", now)
            return 0.0
        if self.arm.go:                          # the sign was given: the arm waits for a steady hand
            self._go("ready", now)
            return min(1.0, (now - self.since) / 1.0)
        if self.shown is not None and now < self.shown:
            self._go("result", now)
            return 0.0
        if self.asking is not None:              # the last result again
            self._go("judge", now)
            if now - self.asking >= JUDGE_S:
                self.asking = None
            return 0.0
        if not self.practising and len(self.results) >= ROUNDS:
            self._go("cheer" if self.step == "cheer" or is_rock(digits) else "final", now)     # until R: the next person
            return 0.0
        if self.round is not None and self.round["end"] is not None:
            self._go("judge", now)               # how did it go?
            if now - self.round["end"] >= JUDGE_S:
                self._end_round(0, now)
            return 0.0
        between = not self.practising and self.round is None
        if between and not self.placed:
            self.sign_t = self.sign_seen = None  # a V counts only once the sponge is back
            self._go("reset", now)
            return 0.0
        pose = None if other else self._pose(body)
        if back:
            step = "seat"
        elif pose is None:                       # not seen, or someone else
            step = "lost" if self.started else "seat"
        elif pose and (not self.started or between):     # the start sets how the hand and the robot belong together
            step = "pose"
        else:
            step = "sign"
        progress = self._sign(digits if step == "sign" else None, now)
        if step == "sign" and progress >= 1.0:
            self.sign_t = self.sign_seen = None
            self.arm.give_go(now + GO_S)
            self._go("ready", now)
            return progress
        if step == "sign" and between:
            step = "next"
        elif step == "sign" and self.started and not progress:
            step = "lost"
        # The readings of a waiting person jump about: the window changes only for something that lasts.
        if progress or step == self.step or self.step not in ("seat", "pose", "sign", "lost", "next"):
            self.next = None
            if progress:
                step = "next" if between else "sign"
        elif self.next is None or self.next[0] != step:
            self.next = step, now
        if self.next is not None and now - self.next[1] < SHOW_S:
            step = self.step
        if step == "pose" and pose:
            self._hint(pose, now)
        self._go(step, now)
        return progress

    def _height(self):
        if self.arm.model is None or self.arm.present is None:
            return None
        return self.arm.model.points(self.arm.present)["palm"][1]

    def _grip(self, now):
        """(closed, open) for SETTLE_S, from what the hand was last told."""
        sent = self.hand.fingers[1:]
        shut, wide = sum(v < 70 for v in sent) >= 3, sum(v > 120 for v in sent) >= 3
        self.closed = (self.closed if self.closed is not None else now) if shut else None
        self.opened = (self.opened if self.opened is not None else now) if wide else None
        return (self.closed is not None and now - self.closed >= SETTLE_S,
                self.opened is not None and now - self.opened >= SETTLE_S)

    def _play(self, now, dt):
        """A round that counts: only the clock is shown. What happens is noted for the log."""
        if self.round is None:
            self.round = dict(start=now, end=None, timeout=False, grips=0, grip=None, lifted=None, best=0.0, lost=0, stopped=0,
                              held=0.0, low=None, away=None)
        self._go("go", now)
        r, high = self.round, self._height()
        r["away"] = None
        fist, _ = self._grip(now)
        if high is None or not fist:
            r["held"], r["low"] = 0.0, None
        else:
            if r["low"] is None:
                r["low"], r["grips"] = high, r["grips"] + 1
                r["grip"] = r["grip"] if r["grip"] is not None else round(now - r["start"], 1)
            r["low"] = min(r["low"], high)
            r["held"] = r["held"] + dt if high >= r["low"] + LIFTED else 0.0
            r["best"] = max(r["best"], r["held"])
            if r["held"] >= HOLD_S and r["lifted"] is None:
                r["lifted"] = round(now - r["start"], 1)
        return 0.0

    def _watch_round(self, now):
        """Its time runs on while the operator is not seen; count why it stopped."""
        r = self.round
        if r is None or r["end"] is not None:
            return
        if self.arm.state != "LIVE" and r["away"] != self.arm.state:
            r["away"] = self.arm.state
            r["stopped" if self.arm.state == "STOPPED" else "lost"] += 1
        if now - r["start"] >= ROUND_S:
            r["end"], r["timeout"] = now, True
            self.arm.pause("time is up")
            self._back()

    def _feel(self, now, dt):
        """Which way of the hand moves the robot which way: tried with an empty hand."""
        step = FEEL[self.feel]
        if self.step != step:
            self._go(step, now)
            self.near = self.got = None
        if self.arm.present is None:
            return 0.0
        out, up = self.arm.model.points(self.arm.present)["palm"]
        base = self.arm.signs[1] * (self.arm.present[1] - self.arm.home[1]) * 360 / 4096       # + to the bowl
        self.near = out if self.near is None else min(self.near, out)
        # Never pushed up by this: it follows the hand up and stays there.
        goal = self.arm.model.points(self.arm.goal)["palm"][1]
        self.arm.follow.least_up = max(self.arm.follow.least_up, min(FEEL_KEEP, goal - 0.005))
        age, more = now - self.since, None
        if step == "feel_up":
            progress, more = (up - 0.14) / (FEEL_UP - 0.14), "A little higher"
        elif step == "feel_left":
            progress, more = base / FEEL_LEFT, "A little further left"
            if out > FEEL_OUT and progress < 1 and age > 1.0 and self.got is None:
                self._hint("Not to the camera: close to your face", now)
        elif step == "feel_out":
            # Whoever is far out already has less way left: the arm ends at 36 cm.
            way = min(FEEL_WAY, max(0.005, FEEL_FAR - self.near))
            progress, more = min((out - self.near) / way, 1 - (FEEL_OUT - out) / 0.10), "Closer to the camera"
        else:
            progress, more = -base / FEEL_RIGHT, "Further right, to the robot"
        progress = max(0.0, min(1.0, progress))
        self.held = self.held + dt if progress >= 1 else 0.0
        if self.got is None and self.held >= FEEL_HOLD_S:
            self.got, self.note = now, None
        if self.got is not None:
            progress = 1.0
        if (self.got is not None and now - self.got >= GOT_S) or (self.got is None and age > FEEL_MOST_S and up >= FEEL_CLEAR):
            self.feel += 1
            self.note = None
            if self.feel == len(FEEL):
                self.arm.follow.least_up = 0.0
        elif age > FEEL_HINT_S and progress < 1 and (self.note is None or now - self.note_t > NOTE_S):
            self._hint(more, now)
        return progress

    def _practice(self, digits, now, dt):
        if self.feel < len(FEEL):
            return self._feel(now, dt)
        high = self._height()
        fist, let_go = self._grip(now)
        if self.step not in ("lower", "fist", "lift", "open", "done"):
            self._go("lower", now)
        if self.step != "done":                  # nobody has to get it right to go on
            self.try_t = now if self.try_t is None else self.try_t
            if now - self.try_t >= (TRY_S if self.step in ("lower", "fist") else TRY_MOST_S):
                self._go("done", now)
        if high is None:
            return 0.0
        if self.step == "lower":
            if high <= LOW + (0.01 if fist else 0.0):
                self._go("fist", now)
            elif fist:
                self._hint("Open your hand, then go lower", now)
        elif self.step == "fist":
            if fist:
                self.low = high
                self.stats["tries"] += 1
                self._go("lift", now)
            elif high > NOT_LOW:
                self._go("lower", now)
        elif self.step == "lift":
            self.low = min(self.low, high)
            if let_go:
                self._hint("Keep your fist closed", now)
                self._go("lower", now)
            elif high >= self.low + TRY_LIFTED:
                self.held += dt
                self.stats["best_hold"] = max(self.stats["best_hold"], round(self.held, 1))
                if self.held >= TRY_HOLD_S:
                    self.stats["successes"] += 1
                    self._go("open", now)
            elif self.held:
                self.held = 0.0
                self._hint("Keep it up", now)
            return min(1.0, self.held / TRY_HOLD_S)
        elif self.step == "open":
            over = self.arm.signs[1] * (self.arm.present[1] - self.arm.home[1]) * 360 / 4096 >= BOWL_DEG
            if let_go and (over or self.misses >= MISSES):
                self._go("done", now)
            elif let_go:                         # dropped beside the bowl: that is no success
                self.misses += 1
                self._go("lower", now)
                self._hint("First left to the bowl, then open. Again!", now)
            elif not over and now - self.since > FEEL_HINT_S and now - self.note_t > NOTE_S:
                self._hint("Left, close to your face", now)
        elif self.step == "done" and now - self.since >= DONE_S:
            self._rounds(now)
        return 0.0

    def _draw(self, body, digits, progress, now):
        points = body.get("points") or {}

        def at(name):
            p = points.get("Right_" + name) or {}
            if not p.get("visible") or p.get("image_x") is None:
                return None
            return round((1 - p["image_x"]) * 639), round(p["image_y"] * 479)      # in the mirrored 640 x 480 picture

        hand, elbow, shoulder = at("Wrist"), at("Elbow"), at("Shoulder")
        target = None
        high = self._height() if self.step == "lower" else None
        if hand and elbow and shoulder and high is not None:
            per_cm = max(math.dist(shoulder, elbow) / 28, math.dist(elbow, hand) / 25)
            scale = self.arm.follow.scale if self.arm.follow is not None else 1.0
            target = hand[0], min(470, round(hand[1] + max(0.0, high - LOW + 0.005) * 100 / scale * per_cm))
        if self.page is None:
            self.page_t = None
        elif self.page_t is None or self.page_t[0] != self.page:
            self.page_t = self.page, now
        self.view = SimpleNamespace(
            page_age=0.0 if self.page_t is None else now - self.page_t[1], got=self.got is not None and self.step in FEEL,
            step=self.step, progress=progress, seconds=self.held, t=now, hand=hand, elbow=elbow, shoulder=shoulder,
            target=target, stats=dict(self.stats), fingers=None if digits is None else list(digits),
            message=self.note if self.practising and now - self.note_t < NOTE_S else None,
            page=self.page, name=self.typing, notes=NOTES, guest=self.role == "guest",
            tracking=None if self.arm.follow is None else VERSIONS[self.tracking], may_change=self.may_change(),
            feel=self.feel, moving=self.arm.state == "HOME", practising=self.practising, placed=self.placed, rounds=ROUNDS, results=list(self.results),
            left=None if self.round is None else max(0.0, ROUND_S - ((self.round["end"] or now) - self.round["start"])),
            time=ROUND_S, asking=self.asking is not None, timeout=self.round is not None and self.round["timeout"], age=now - (self.round["start"] if self.step == "go" else self.since))
