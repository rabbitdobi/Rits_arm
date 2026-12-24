"""Mirror where the operator's hand goes, not each joint (arm over the top, measured arm model).

Joint by joint, one straight move of the hand needs shoulder, elbow and wrist to agree, on two arms
with other proportions, and every error adds up at the palm. Here the operator's hand is measured
relative to the own shoulder: direction of the line shoulder -> wrist, and its length from the elbow's
bend. How far it has moved since the start, times SCALE, moves the robot's palm the same way: up is
up, away from the shoulder is away from the base, sideways turns the base. The model gives the joints
for it, with the robot's hand kept at the start pose's pitch (level). The operator's wrist joint is
not used.

The palm can go only about 7 cm nearer or further. Going on beyond a limit does not count (like a
mouse at the edge of the screen, SLIP): when the hand turns back, the arm follows at once instead of
waiting until the hand is back where it left the limit.

"Away" is the way the operator's arm points at the start, whichever way they face.
"""
import math

import arm_mirror
from arm_model import GOOD_START

UPPER_M, FORE_M = 0.28, 0.25      # an average adult's arm; an error only changes the scale a little
SCALE = 0.6                       # robot centimetres per operator centimetre
INSIDE = 0.003                    # stay this far inside the model's limits
MIDDLE = (0.295, 0.16)            # palm out and up, allowed with a level hand in every shape
TILT = math.radians(35)           # the hand points up by this much more ...
TILT_FROM, TILT_TO = 0.16, 0.32   # ... between these palm heights: level, it could not go above 26 cm
DEADBAND_M = 0.004                # robot palm
SLIP = 0.10                       # at most this fast (robot m/s): a short wrong reading shifts little


def tilt(up):
    return TILT * max(0.0, min(1.0, (up - TILT_FROM) / (TILT_TO - TILT_FROM)))


def _line(start, end):
    d = [b - a for a, b in zip(start, end)]
    flat = math.hypot(d[0], d[2])
    out = {"shoulder": math.degrees(math.atan2(-d[1], flat))}
    if flat >= arm_mirror.MIN_YAW_REACH_M:
        out["base"] = math.degrees(math.atan2(d[0], -d[2]))
    return out


def measured(frame, skeleton, depth):
    """The controller's angles with "base" and "shoulder" taken from the line shoulder -> wrist."""
    arm = frame.get("human_arm") or {}
    if skeleton is not None:
        skeleton = dict(skeleton, base=None, shoulder=None, wrist=None)
        if skeleton["elbow"] is not None:        # so shoulder, elbow and wrist are all usable
            s, w = ([arm["world_points"][f"Right_{n}"][k] for k in "xyz"] for n in ("Shoulder", "Wrist"))
            skeleton.update(_line(s, w))
    if "elbow" in depth:                          # all three points measured, plausible bone lengths
        points = (arm.get("stabilized") or arm)["points"]
        s, w = ([points[f"Right_{n}"][k] for k in ("X_m", "Y_m", "Z_m")] for n in ("Shoulder", "Wrist"))
        depth = dict(_line(s, w), elbow=depth["elbow"])
    else:
        depth = {}
    return skeleton, depth


def hand_at(azimuth, elevation, bend):
    """Hand from the shoulder in metres: (away at azimuth 0, sideways, up)."""
    reach = math.sqrt(UPPER_M ** 2 + FORE_M ** 2 + 2 * UPPER_M * FORE_M * math.cos(math.radians(bend)))
    a, e = math.radians(azimuth), math.radians(elevation)
    return reach * math.cos(e) * math.cos(a), reach * math.cos(e) * math.sin(a), reach * math.sin(e)


class HandFollow:
    def __init__(self, model, scale=SCALE):
        self.model, self.scale = model, scale
        self.limited = []             # limits that kept the palm from following the hand
        self.reset()

    def reset(self):
        """A new start: the hand's place now is the start pose."""
        self.last, self.slip = (0.0, 0.0, 0.0), [0.0, 0.0]        # slip: palm out and up

    def starts_well(self, start):
        """True if the palm can follow from this pose without first moving into its range."""
        return self._ok(*self.model.points(start)["palm"], self._pitch(start)) is not None

    def _pitch(self, start):
        pitch = self.model.pitch(start) - tilt(self.model.points(start)["palm"][1])
        return pitch if self._ok(*MIDDLE, pitch) else self.model.pitch({1: 0, **GOOD_START})

    def target(self, start, zero, now, sign=1, dt=0.05):
        """Joint goals for the operator's angles `now`, given their angles `zero` at the pose `start`."""
        x0, y0, z0 = hand_at(0.0, zero["shoulder"], zero["elbow"])
        turn = 0.0 if now["base"] is None or zero.get("base") is None else now["base"] - zero["base"]
        x, y, z = hand_at(turn, now["shoulder"], now["elbow"])
        moved = tuple(self.scale * d for d in (x - x0, y - y0, z - z0))
        if math.dist(moved, self.last) < DEADBAND_M:
            moved = self.last                     # a still hand gives a still arm
        self.last = moved
        if moved == (0.0, 0.0, 0.0) and self.slip == [0.0, 0.0]:
            self.limited = []
            return dict(start)                        # not moved yet: exactly the pose it has
        out, up = self.model.points(start)["palm"]
        away, side = out + moved[0], moved[1]
        want = [math.hypot(max(away, 0.05), side) + self.slip[0], up + moved[2] + self.slip[1]]
        pose = self.reachable(*want, self._pitch(start))
        if pose is None:
            return None
        if self.limited:
            got = self.model.points({1: 0, **pose})["palm"]
            for i in (0, 1):
                self.slip[i] += max(-SLIP * dt, min(SLIP * dt, got[i] - want[i]))
        return {1: start[1] + round(sign * math.atan2(side, max(away, 0.05)) * 2048 / math.pi), **pose}

    def _ok(self, out, up, pitch):
        pose = self.model.pose_for(out, up, pitch + tilt(up))
        return pose if pose and min(self.model.margins({1: 0, **pose}).values()) >= INSIDE else None

    def _towards(self, wanted, middle, at):
        """The allowed value nearest to `wanted` on the way from `middle`, or None."""
        if at(wanted):
            return wanted
        if not at(middle):
            return None
        for _ in range(8):
            half = (wanted + middle) / 2
            wanted, middle = (wanted, half) if at(half) else (half, middle)
        return middle

    def reachable(self, out, up, pitch):
        """IDs 2-4 for the palm position nearest to the wanted one; it slides along the limits."""
        self.limited = []
        pose = self._ok(out, up, pitch)
        if pose:
            return pose
        free = self.model.pose_for(out, up, pitch + tilt(up))
        self.limited = ["reach"] if free is None else [
            name for name, room in self.model.margins({1: 0, **free}).items() if room < INSIDE]
        # Height first: a raised hand also comes nearer to the shoulder, and keeping that distance would
        # hold the palm at 17 cm. At every height the middle distance is allowed.
        wanted = up
        up = self._towards(wanted, MIDDLE[1], lambda v: self._ok(MIDDLE[0], v, pitch))
        if up is None:
            return None
        if up != wanted:
            # Off the edge by more than a motor count, or rounding would block some distances there.
            # Only at a height limit: SLIP would add it up in every frame at any other limit
            # (2026-12-24: a raised hand lost 7-11 cm of height in a run).
            up += max(-0.002, min(0.002, MIDDLE[1] - up))
        out = self._towards(out, MIDDLE[0], lambda v: self._ok(v, up, pitch))
        return None if out is None else self._ok(out, up, pitch)
