"""A V sign starts the arm, then the window leads through one grasp (menu 2).

The arm never starts by itself here. At the start, after S and G, and whenever it has lost the operator for a
second, it waits for a V sign held for SIGN_S, so nobody reaching in to place the sponge is surprised by an arm
that goes on. In seven runs of 2026-12-24 (12 minutes) no such sign was seen by accident.

This file decides which step it is; vision/play_view.py draws it. The robot does not feel the sponge: a round
counts when the fist was closed low down, went up 5 cm and stayed for HOLD_S. That is practice, not a result.
"""
import math
from types import SimpleNamespace

from vision.seat import Seat

SIGN_S = 0.8                    # the V sign must be held this long ...
SIGN_GAP_S = 0.25               # ... with gaps no longer than this
GO_S = 5.0                      # after the sign the arm must start within this time, or a new sign is needed
UP, DOWN, APART = 110, 90, 50   # finger values: index and middle above UP, ring and little below DOWN
LOW, NOT_LOW = 0.125, 0.150     # robot palm: low enough to grasp; too high again
LIFTED, HOLD_S = 0.05, 3.0      # this much higher for this long
DONE_S = 4.0
SETTLE_S = 0.3                  # a fist or an open hand counts after this long
SHOW_S = 0.8                    # while waiting, the window changes to a step that has lasted this long
NOTE_S = 2.5                    # a hint stays this long
BEND, RAISED = (60, 135), (-0.12, 0.22)     # start pose: elbow bend in degrees, hand above the shoulder in m


def is_v(digits):
    """The two-finger sign from five finger values (0 fist, 180 open, thumb first). The thumb does not matter."""
    if not isinstance(digits, (list, tuple)) or len(digits) != 5:
        return False
    if not all(isinstance(v, (int, float)) and math.isfinite(v) for v in digits):
        return False
    up, down = min(digits[1:3]), max(digits[3:5])
    return up > UP and down < DOWN and up - down > APART


class Guide:
    def __init__(self, arm, hand):
        """arm: MirrorControl, hand: HandLink."""
        self.arm, self.hand = arm, hand
        arm.ask_go = True
        self.last = self.view = None
        self.new_operator()

    def new_operator(self):
        """The next person: everything from the beginning."""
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
        if self.arm.state == "STOPPED":
            self.sign_t = self.sign_seen = None
            self._go("stopped", now)
        elif self.arm.state != "LIVE":
            progress = self._waiting(body, digits, back, other, now)
        else:
            self.started = True
            self.sign_t = self.sign_seen = None
            progress = self._practice(digits, now, dt)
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
            return "Bend your elbow more"
        if raw["elbow"] > BEND[1]:
            return "Reach out a little"
        return ""

    def _waiting(self, body, digits, back, other, now):
        if self.arm.go:                          # the sign was given: the arm waits for a steady hand
            self._go("ready", now)
            return min(1.0, (now - self.since) / 1.0)
        pose = None if other else self._pose(body)
        if back:
            step = "seat"
        elif pose is None:                       # not seen, or someone else
            step = "lost" if self.started else "seat"
        elif pose and not self.started:          # the first start sets how the hand and the robot belong together
            step = "pose"
        else:
            step = "sign"
        progress = self._sign(digits if step == "sign" else None, now)
        if step == "sign" and progress >= 1.0:
            self.sign_t = self.sign_seen = None
            self.arm.give_go(now + GO_S)
            self._go("ready", now)
            return progress
        if step == "sign" and self.started and not progress:
            step = "lost"
        # The readings of a waiting person jump about: the window changes only for something that lasts.
        if progress or step == self.step or self.step not in ("seat", "pose", "sign", "lost"):
            self.next = None
            if progress:
                step = "sign"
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

    def _practice(self, digits, now, dt):
        high = self._height()
        sent = self.hand.fingers[1:]
        shut, wide = sum(v < 70 for v in sent) >= 3, sum(v > 120 for v in sent) >= 3
        self.closed = (self.closed if self.closed is not None else now) if shut else None
        self.opened = (self.opened if self.opened is not None else now) if wide else None
        fist = self.closed is not None and now - self.closed >= SETTLE_S
        let_go = self.opened is not None and now - self.opened >= SETTLE_S
        if self.step not in ("lower", "fist", "lift", "open", "done"):
            self._go("lower", now)
        if high is None:
            return 0.0
        if self.step == "lower":
            if high <= LOW:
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
            elif high >= self.low + LIFTED:
                self.held += dt
                self.stats["best_hold"] = max(self.stats["best_hold"], round(self.held, 1))
                if self.held >= HOLD_S:
                    self.stats["successes"] += 1
                    self._go("open", now)
            elif self.held:
                self.held = 0.0
                self._hint("Keep it up", now)
            return min(1.0, self.held / HOLD_S)
        elif self.step == "open":
            if let_go:
                self._go("done", now)
        elif self.step == "done" and now - self.since >= DONE_S:
            self._go("lower", now)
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
        self.view = SimpleNamespace(
            step=self.step, progress=progress, seconds=self.held, t=now, hand=hand, elbow=elbow, shoulder=shoulder,
            target=target, stats=dict(self.stats), fingers=None if digits is None else list(digits),
            message=self.note if now - self.note_t < NOTE_S else None)
