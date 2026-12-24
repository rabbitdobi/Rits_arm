"""Where every part of the arm is, from the joint angles: the limits come from this model.

A fixed range per joint cannot protect the table: the same shoulder angle is safe with the elbow
folded and hits the table with it stretched. So the parts are placed in space, each as a line with
a thickness, and a pose is allowed if all of them are clear of the table, the hand is clear of the
arm's own base, and the palm is not further out than the shoulder can lift.

Only for the arm over the top (arm_side). Metres; x forward from the base axis, z up from the
table. The base angle does not matter: the table is the same all round.
"""
import copy
import json
import math
from datetime import datetime
from pathlib import Path

import hand_shape

BENCH = Path(__file__).resolve().parent / "lab_arm_model.json"     # the lab arm, measured 2026-12-23
PATH = Path(__file__).resolve().parent / "calibration" / "arm_model.json"
TURN = 2 * math.pi / 4096
# First guesses, up to 10 cm wrong; only to have numbers before fit_model.py has measured the arm.
UPPER, FORE = 0.130, 0.124           # joint to joint
PALM, HAND = 0.10, 0.16              # wrist joint to the middle of the palm, to the fingertips
SHOULDER_HEIGHT = 0.12               # shoulder axis above the table
LEVEL, STRAIGHT = 1024, 1024         # ID 002 with a level upper arm, ID 003 with a straight elbow
WRIST_STRAIGHT = 3941                # ID 004 with the hand in line with the forearm
ARM_RADIUS, WRIST_RADIUS = 0.03, 0.04
# With the hand level its palm touches first, not the fingertips. Thickness around the line from
# wrist to fingertips, at parts of its length, from the palm touch of 2026-12-23 17:12 (fingertips
# then 2.4 cm up); touches with a slanted hand rule out more than 5.3 cm at 60%.
PALM_THICK = ((0.5, 0.053), (0.6, 0.048), (0.7, 0.036))
CLEAR = 0.02                         # everything stays this far above the table
# The arm itself always keeps CLEAR for a whole fist, however open the hand is (see set_hand). So closing
# fingers need less: this is for a loaded arm that hangs a little lower than its goal.
FINGER_CLEAR = 0.015
FIST = (0,) * 5
FIST_SPARE = 0.005                   # the arm stops this much higher still: the most sagging arm then keeps FINGER_CLEAR
REACH = 0.36                         # palm from the base axis. At 0.41-0.43 the shoulder could not lift (1.0 A,
                                     # 2026-12-23 16:16); at 0.33-0.36 it lifts with 0.65-0.8 A (2026-12-24).
                                     # 0.33 until then: the hand asked for 24 cm of way out and in and got 9
BASE_RADIUS, BASE_TOP = 0.09, 0.17   # the arm's own base and shoulder motor, with room for the hand
JOINTS = {2: (1000, 2200), 3: (1100, 2850), 4: (2000, 4050)}   # mechanical and cable sense, wide on purpose


# A start pose in the middle of the allowed space: palm 29 cm out, 14 cm high, hand level.
GOOD_START = {2: 1950, 3: 2500, 4: 3500}


class ArmModel:
    """The constants above are guesses until fit_model.py has measured this arm; see `measured`."""

    def __init__(self, upper=UPPER, fore=FORE, hand=HAND, shoulder=SHOULDER_HEIGHT, elbow_radius=ARM_RADIUS,
                 wrist_radius=WRIST_RADIUS, level=0.0, straight=0.0, wrist=0.0, measured=False):
        self.clear, self.measured = CLEAR, measured
        self.upper, self.fore, self.hand, self.shoulder = upper, fore, hand, shoulder
        self.palm = hand * PALM / HAND
        self.elbow_radius, self.wrist_radius = elbow_radius, wrist_radius
        self.set_hand()
        self.zero = tuple(math.radians(v) for v in (level, straight, wrist))    # measured zero angles, degrees

    def set_hand(self, fingers=None, wrist=None):
        """What the hand was last told: five finger values and its wrist servo's value.

        The limits always leave room for a whole fist. A flat hand may be 8 cm lower than a closing one
        needs: until 2026-12-24 the arm went down to there, and the fingers then had to close into the
        table. Without values: open and palm down, as it was when the table was touched."""
        self.fingers, self.wrist_turn = None if fingers is None else tuple(fingers), wrist
        self.palm_down = hand_shape.palm_down(wrist)
        self.low_points = [] if fingers is None else [
            (x, n + FIST_SPARE) for x, n in hand_shape.low_points(FIST, wrist, self.hand)]

    def hand_fits(self, poses, fingers, wrist):
        """True if the hand may take this shape at all these arm poses: clear of the table, or at
        least no lower than it is now. A turn of the hand must leave room for a fist, as the arm does."""
        if wrist == self.wrist_turn and self.fingers is not None:
            new, now, clear = self.shaped(fingers, wrist), self.shaped(self.fingers, wrist), min(self.clear, FINGER_CLEAR)
        else:
            new, now, clear = copy.copy(self), self, self.clear
            new.set_hand(fingers, wrist)
        return all(new.height(p) >= min(clear, now.height(p)) - 0.001 for p in poses)

    def shaped(self, fingers, wrist):
        """This arm with the hand just as it is, without the room for a fist."""
        new = copy.copy(self)
        new.set_hand(fingers, wrist)
        new.low_points = hand_shape.low_points(fingers, wrist, self.hand)
        return new

    @classmethod
    def load(cls, path=None):
        path = path or PATH
        try:
            values = {k: float(v) for k, v in json.loads(path.read_text(encoding="utf-8"))["values"].items()}
            return cls(**values, measured=True)
        except FileNotFoundError:
            return cls()
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
            raise RuntimeError(f"{path} is not valid ({exc}); measure the model again (m in the menu)") from exc

    def points(self, pose):
        """{part: (x, z)} of elbow, wrist, palm and fingertips."""
        a = (pose[2] - LEVEL) * TURN + self.zero[0]
        b = a - (pose[3] - STRAIGHT) * TURN - self.zero[1]
        c = b + (WRIST_STRAIGHT - pose[4]) * TURN + self.zero[2]
        ex, ez = self.upper * math.cos(a), self.shoulder + self.upper * math.sin(a)
        wx, wz = ex + self.fore * math.cos(b), ez + self.fore * math.sin(b)
        return dict(elbow=(ex, ez), wrist=(wx, wz),
                    palm=(wx + self.palm * math.cos(c), wz + self.palm * math.sin(c)),
                    tips=(wx + self.hand * math.cos(c), wz + self.hand * math.sin(c)))

    def pitch(self, pose):
        """Angle of the hand above level, radians."""
        p = self.points(pose)
        return math.atan2(p["tips"][1] - p["wrist"][1], p["tips"][0] - p["wrist"][0])

    def pose_for(self, out, up, pitch):
        """IDs 2-4 that put the palm `out` from the base axis and `up` above the table with the hand
        at `pitch`, elbow on top; None if the arm is too short or cannot fold that far."""
        x, z = out - self.palm * math.cos(pitch), up - self.palm * math.sin(pitch) - self.shoulder
        d = math.hypot(x, z)
        if not abs(self.upper - self.fore) + 1e-6 < d < self.upper + self.fore - 1e-6:
            return None
        a = math.atan2(z, x) + math.acos((self.upper ** 2 + d * d - self.fore ** 2) / (2 * self.upper * d))
        b = math.atan2(z - self.upper * math.sin(a), x - self.upper * math.cos(a))
        return {2: round(LEVEL + (a - self.zero[0]) / TURN),
                3: round(STRAIGHT + (a - b - self.zero[1]) / TURN),
                4: round(WRIST_STRAIGHT - (pitch - b - self.zero[2]) / TURN)}

    def height(self, pose):
        """Lowest point of the arm above the table. The fingertips count without thickness."""
        return self.lowest(pose)[1]

    def lowest(self, pose):
        """(x, z) of the lowest point."""
        p = self.points(pose)
        (ex, ez), (wx, wz), (tx, tz) = p["elbow"], p["wrist"], p["tips"]
        spots = [(ex, ez - self.elbow_radius), (wx, wz - self.wrist_radius)]
        side = self.wrist_turn is not None and self.palm_down < 1       # turned: less of its thickness below
        spots += [(wx + k * (tx - wx), wz + k * (tz - wz) - (
                   thick * self.palm_down + hand_shape.HALF_WIDTH * math.sqrt(1 - self.palm_down ** 2) if side else thick))
                  for k, thick in PALM_THICK]
        if self.low_points:
            ca, sa = (tx - wx) / self.hand, (tz - wz) / self.hand
            spots += [(wx + x * ca + n * sa, wz + x * sa - n * ca) for x, n in self.low_points]
        else:
            spots.append((tx, tz))
        return min(spots, key=lambda q: q[1])

    def margins(self, pose):
        """{limit: distance to it}, metres (joints: scaled to metres at the arm's length); negative = beyond."""
        p = self.points(pose)
        out = dict(table=self.height(pose) - CLEAR, reach=REACH - p["palm"][0])
        # Outside the base column, or above it.
        out["base"] = min(max(x - BASE_RADIUS, z - BASE_TOP)
                          for (x0, z0), (x1, z1) in ((p["wrist"], p["tips"]),)
                          for k in (0, .5, 1) for x, z in ((x0 + k * (x1 - x0), z0 + k * (z1 - z0)),))
        out["joints"] = min(min(pose[m] - low, high - pose[m]) for m, (low, high) in JOINTS.items()) * TURN * 0.15
        return out

    def blocked(self, pose, slack=0.0):
        """Names of the limits this pose breaks."""
        return [name for name, room in self.margins(pose).items() if room < -slack]

    def allowed(self, new, old):
        """True if `new` is inside every limit, or at least no worse than `old` where that is outside."""
        before = self.margins(old)
        return all(room >= min(0.0, before[name]) - 1e-9 for name, room in self.margins(new).items())

    def limit(self, old, new):
        """The furthest pose on the way from old to new that is allowed.

        Moves all joints together as far as possible, then each alone, so that the hand slides along
        a limit instead of sticking to it. The base (ID 001) is not limited here.
        """
        if self.allowed(new, old):
            return new
        pose = dict(new)
        pose.update({m: old[m] for m in (2, 3, 4)})
        for moving in ((2, 3, 4), (3,), (4,), (2,)):
            def at(k):
                return {**pose, **{m: pose[m] + int(round((new[m] - pose[m]) * k)) for m in moving}}
            if self._clear(pose, at, 1.0):
                pose = at(1.0)
                continue
            low, high = 0.0, 1.0
            for _ in range(9):
                middle = (low + high) / 2
                low, high = (middle, high) if self._clear(pose, at, middle) else (low, middle)
            pose = at(low)
        return pose

    def _clear(self, old, at, k):
        return all(self.allowed(at(k * i / 4), old) for i in (1, 2, 3, 4))

    def describe(self, pose):
        p = self.points(pose)
        text = (f"palm {p['palm'][0] * 100:.0f} cm out, {p['palm'][1] * 100:.0f} cm high; "
                f"lowest point {self.height(pose) * 100:.0f} cm")
        out = self.blocked(pose)
        return text + (f"  OUTSIDE: {', '.join(out)}" if out else "")


NOT_MEASURED = ("the arm model is not measured yet, its lengths are guesses: m in the menu (./demo.sh measure-model) "
                "before the arm may move by itself")


def save(values, touches, ruler, path=None):
    path = path or PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(dict(
        version=2, measured=datetime.now().isoformat(timespec="seconds"),
        values={k: round(v, 5) for k, v in values.items()}, ruler=ruler,
        touches=[dict(part=part, pose={str(m): v for m, v in pose.items()}) for part, pose in touches]), indent=1)
        + "\n", encoding="utf-8")
