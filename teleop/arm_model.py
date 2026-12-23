"""Where every part of the arm is, from the joint angles: the limits come from this model.

A fixed range per joint cannot protect the table: the same shoulder angle is safe with the elbow
folded and hits the table with it stretched. So the parts are placed in space, each as a line with
a thickness, and a pose is allowed if all of them are clear of the table, the hand is clear of the
arm's own base, and the palm is not further out than the shoulder can lift.

Only for the arm over the top (arm_side). Metres; x forward from the base axis, z up from the
table. The base angle does not matter: the table is the same all round.
"""
import json
import math
from pathlib import Path

PATH = Path(__file__).resolve().parent / "calibration" / "arm_model.json"
TURN = 2 * math.pi / 4096
UPPER, FORE = 0.130, 0.124           # joint to joint
PALM, HAND = 0.10, 0.16              # wrist joint to the middle of the palm, to the fingertips
SHOULDER_HEIGHT = 0.12               # shoulder axis above the table
LEVEL, STRAIGHT = 1024, 1024         # ID 002 with a level upper arm, ID 003 with a straight elbow
WRIST_STRAIGHT = 3941                # ID 004 with the hand in line with the forearm
ARM_RADIUS, WRIST_RADIUS = 0.03, 0.04
CLEAR = 0.02                         # everything stays this far above the table
REACH = 0.26                         # palm from the base axis; at 0.31 the shoulder could not lift (16:16)
BASE_RADIUS, BASE_TOP = 0.09, 0.17   # the arm's own base and shoulder motor, with room for the hand
JOINTS = {2: (1000, 2200), 3: (1100, 2850), 4: (2000, 4050)}   # mechanical and cable sense, wide on purpose


class ArmModel:
    def __init__(self, table=0.0):
        self.clear = CLEAR
        self.table = table           # correction: how much lower the hand really is than computed

    @classmethod
    def load(cls, path=None):
        try:
            value = float(json.loads((path or PATH).read_text(encoding="utf-8"))["table"])
        except FileNotFoundError:
            return cls()
        except (OSError, ValueError, KeyError, TypeError) as exc:
            raise RuntimeError(f"{path or PATH} is not valid ({exc}); delete it") from exc
        if not abs(value) <= 0.05:
            raise RuntimeError(f"{path or PATH}: a correction of {value} m cannot be right; delete it")
        return cls(value)

    def points(self, pose):
        """{part: (x, z)} of elbow, wrist, palm and fingertips."""
        a = (pose[2] - LEVEL) * TURN
        b = a - (pose[3] - STRAIGHT) * TURN
        c = b + (WRIST_STRAIGHT - pose[4]) * TURN
        ex, ez = UPPER * math.cos(a), SHOULDER_HEIGHT - self.table + UPPER * math.sin(a)
        wx, wz = ex + FORE * math.cos(b), ez + FORE * math.sin(b)
        return dict(elbow=(ex, ez), wrist=(wx, wz),
                    palm=(wx + PALM * math.cos(c), wz + PALM * math.sin(c)),
                    tips=(wx + HAND * math.cos(c), wz + HAND * math.sin(c)))

    def height(self, pose):
        """Lowest point of the arm above the table. The fingertips count without thickness."""
        p = self.points(pose)
        return min(p["elbow"][1] - ARM_RADIUS, p["wrist"][1] - WRIST_RADIUS, p["tips"][1])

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


def touch(pose, path=None):
    """The hand touches the table in this pose: correct the table height. Returns the correction."""
    lowest = ArmModel(0.0).height(pose)
    if abs(lowest) > 0.05:
        raise ValueError(f"the model puts the hand {lowest * 100:.0f} cm above the table, too far off for a correction: "
                         "is it really touching, with the fingertips?")
    path = path or PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(dict(version=1, table=round(lowest, 4))) + "\n", encoding="utf-8")
    return lowest
