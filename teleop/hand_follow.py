"""Mirror where the operator's hand goes, not each joint (arm over the top, measured arm model).

Joint by joint, one straight move of the hand needs shoulder, elbow and wrist to agree, on two arms
with other proportions, and every error adds up at the palm. Here the operator's hand is measured
relative to the own shoulder: direction of the line shoulder -> wrist, and its length from the elbow's
bend. How far it has moved since the start, times SCALE, moves the robot's palm the same way: up is
up, away from the shoulder is away from the base, sideways turns the base. The model gives the joints
for it. The operator's wrist joint is not used, so the hand's pitch is free: it stays at the start
pose's (level) wherever that is possible, and higher up it tilts as far as a place near the base needs.
With a level hand alone the palm had a ring of 7 cm; tilting more than doubles the area.

Going on beyond a limit does not count (like a mouse at the edge of the screen, SLIP): when the hand
turns back, the arm follows at once instead of waiting until the hand is back where it left the limit.

"Away" is the way the operator's arm points at the start, whichever way they face.
"""
import math

import arm_mirror
from arm_model import GOOD_START

UPPER_M, FORE_M = 0.28, 0.25      # an average adult's arm; an error only changes the scale a little
SCALE = 0.8                       # robot centimetres per operator centimetre (0.6 until 2026-12-24)
INSIDE = 0.003                    # stay this far inside the model's limits
MIDDLE = (0.295, 0.16)            # palm out and up, allowed with a level hand in every shape
TILT = math.radians(35)           # the hand points up by this much more ...
TILT_FROM, TILT_TO = 0.16, 0.32   # ... between these palm heights: level, it could not go above 26 cm
TILT_UP = math.radians(70)        # the hand never points up by more than this
TILT_FREE = (0.16, 0.24)          # below this palm height no extra tilt (it grasps there), above the second all
TILT_STEP = math.radians(5)       # search for the least tilt in these steps, then between two of them
WRIST_FOLD = 3000                 # ID 004: hand folded up from the forearm by 93 deg, set by hand on 2026-12-23
START_COUNTS = 40                 # 3.5 deg: a start further off is first reached slowly
# A resting hand is measured about 1 cm to and fro (2026-12-24 19:26). Whether it really moves shows in how
# far it gets in NET_S: noise turns back. At rest the palm hangs on the hand like on a rope: it stays while
# the hand is within ROPE_M, then follows only by what goes beyond. (Before, passing 4 mm made it jump all
# the way, again and again.) Between the two speeds this fades out.
NET_S = 0.20
REST_SPEED, MOVE_SPEED = 0.05, 0.15   # robot palm, m/s
ROPE_M = 0.005                    # robot palm
REST_MIX = 0.5                    # weight of the newest place of a resting hand
# The motors follow their goals about 0.15 s late (2026-12-24 logs: 0.18 of the 0.26 s between hand and
# palm). So the goal runs ahead of a moving hand by its speed times LEAD_S; a slow or still hand gets none,
# or its noise would be made larger.
LEAD_S = 0.15
LEAD_MAX = 0.05                   # never further ahead than this (robot palm)
LEAD_FROM, LEAD_FULL = 0.04, 0.12  # speeds over NET_S, m/s: none below the first, all of it above the second
LEAD_MIX = 0.5                    # weight of the newest speed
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
    def __init__(self, model, scale=SCALE, tilting=True):
        self.model, self.scale, self.tilting = model, scale, tilting
        self.level = None             # the hand's pitch near the table; a new operator (R) keeps it
        self.limited = []             # limits that kept the palm from following the hand
        self.holding = False          # something is in the hand: no lead, a sponge was flung off by a fast lift
        self.reset()

    def reset(self):
        """A new start: the hand's place now is the start pose."""
        self.waiting = True           # the hand has not moved yet
        self.last, self.slip = (0.0, 0.0, 0.0), [0.0, 0.0, 0.0]   # slip: away, sideways, up
        self.still()

    def still(self):
        """The arm was stopped or the hand not seen: its speed is not known."""
        self.before, self.speed, self.calm = None, (0.0, 0.0, 0.0), None
        self.path, self.time, self.net = [], 0.0, 0.0      # places of the last NET_S; the speed over them

    def _watch(self, moved, dt):
        """Note the hand's place, its speed now (noisy) and over NET_S (sure)."""
        if self.before is not None:
            self.speed = tuple(v + LEAD_MIX * ((m - b) / max(dt, 0.02) - v)
                               for v, m, b in zip(self.speed, moved, self.before))
        self.before = moved
        self.time += dt
        self.path.append((self.time, moved))
        while len(self.path) > 2 and self.path[1][0] <= self.time - NET_S:
            self.path.pop(0)
        self.net = math.dist(moved, self.path[0][1]) / max(self.time - self.path[0][0], NET_S)

    def _lead(self):
        """How far the goal runs ahead of the hand, to make up for the motors' delay."""
        size = math.hypot(*self.speed)
        if self.holding or self.net <= LEAD_FROM or not size:
            return 0.0, 0.0, 0.0
        ahead = min(LEAD_S * min(1.0, (self.net - LEAD_FROM) / (LEAD_FULL - LEAD_FROM)), LEAD_MAX / size)
        return tuple(ahead * v for v in self.speed)

    def _steady(self, moved, dt):
        """The hand's place without the noise of a resting hand; unchanged while it moves."""
        rest = 1 - max(0.0, min(1.0, (self.net - REST_SPEED) / (MOVE_SPEED - REST_SPEED)))
        if self.calm is not None:
            weight = arm_mirror.per_frame(1 - (1 - REST_MIX) * rest, dt)
            moved = tuple(c + weight * (m - c) for c, m in zip(self.calm, moved))
        self.calm = moved
        rope, away = ROPE_M * rest, math.dist(moved, self.last)
        if away <= rope:
            return self.last
        return tuple(l + (1 - rope / away) * (m - l) for l, m in zip(self.last, moved))

    def starts_well(self, start):
        """True if following from this pose begins with this pose, not with a move into the range or of the wrist."""
        pose = self._ok(*self.model.points(start)["palm"], self._pitch(start))
        return pose is not None and all(abs(pose[m] - start[m]) <= START_COUNTS for m in pose)

    def _pitch(self, start):
        """The pitch of a level hand, from the first start: at a later one (R) the hand may be tilted."""
        if self.level is None:
            pitch = self.model.pitch(start) - tilt(self.model.points(start)["palm"][1])
            self.level = pitch if self._ok(*MIDDLE, pitch) else self.model.pitch({1: 0, **GOOD_START})
        return self.level

    def target(self, start, zero, now, sign=1, dt=0.05):
        """Joint goals for the operator's angles `now`, given their angles `zero` at the pose `start`."""
        x0, y0, z0 = hand_at(0.0, zero["shoulder"], zero["elbow"])
        turn = 0.0 if now["base"] is None or zero.get("base") is None else now["base"] - zero["base"]
        x, y, z = hand_at(turn, now["shoulder"], now["elbow"])
        moved = tuple(self.scale * d for d in (x - x0, y - y0, z - z0))
        self._watch(moved, dt)
        lead = self._lead()
        self.last = moved = self._steady(moved, dt)
        self.waiting = moved == (0.0, 0.0, 0.0) and self.slip == [0.0, 0.0, 0.0]
        if self.waiting:
            self.limited = []
            return dict(start)                        # not moved yet: exactly the pose it has
        out, up = self.model.points(start)["palm"]
        # The slip counts for the direction too. With it only in the distance, a hand drawn in to the
        # shoulder turned the base for a place 5 cm from its axis while the palm was at 24 cm: five
        # times too far sideways.
        want = [d + s for d, s in zip((out + moved[0], moved[1], up + moved[2]), self.slip)]
        pitch = self._pitch(start)
        pose, angle, ahead = self._place(want, pitch)
        if pose is None:
            return None
        if self.limited:
            far, high = self.model.points({1: 0, **pose})["palm"]
            got = (far * math.cos(angle), far * math.sin(angle), high)
            gap = [g - w for g, w in zip(got, want)]
            if want[0] < ahead:                   # first up to the axis: the direction must not change
                gap[:2] = ahead - want[0], 0.0
            part = min(1.0, SLIP * dt / max(math.hypot(*gap), 1e-9))
            self.slip = [s + part * g for s, g in zip(self.slip, gap)]
        if any(lead):                             # after the slip, which must not keep it
            limited = self.limited
            sooner, turned, _ = self._place([w + a for w, a in zip(want, lead)], pitch)
            self.limited = limited
            if sooner is not None:
                pose, angle = sooner, turned
        return {1: start[1] + round(sign * angle * 2048 / math.pi), **pose}

    def _place(self, want, pitch):
        """(IDs 2-4, the base's angle, distance in front of the axis) for a palm place."""
        ahead = max(want[0], 0.05)                # never behind the base axis
        return self.reachable(math.hypot(ahead, want[1]), want[2], pitch), math.atan2(want[1], ahead), ahead

    def _at(self, out, up, pitch):
        pose = self.model.pose_for(out, up, pitch)
        return pose if pose and min(self.model.margins({1: 0, **pose}).values()) >= INSIDE else None

    def _ok(self, out, up, pitch):
        """IDs 2-4 for this palm place with the hand tilted as little as possible, or None."""
        level = pitch + tilt(up)
        pose = self._at(out, up, level)
        if pose:
            return pose
        if not self.tilting or out >= MIDDLE[0]:  # tilting only helps to come nearer
            return None
        if self._at(MIDDLE[0], up, level) is None:
            return None                           # higher than reachable() goes: from there it would drop
        free = (up - TILT_FREE[0]) / (TILT_FREE[1] - TILT_FREE[0])
        most = min(TILT_UP, level + max(0.0, min(1.0, free)) * (TILT_UP - level))
        near = level
        while near < most:
            far = min(most, near + TILT_STEP)
            pose = self._at(out, up, far)
            if pose:
                for _ in range(5):                # no steps in the hand's angle along a path
                    half = (far + near) / 2
                    better = self._at(out, up, half)
                    far, near, pose = (half, near, better) if better else (far, half, pose)
                return pose if pose[4] >= WRIST_FOLD else None
            near = far
        return None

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
            name for name, room in self.model.margins({1: 0, **free}).items() if room < INSIDE] or ["joints"]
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
