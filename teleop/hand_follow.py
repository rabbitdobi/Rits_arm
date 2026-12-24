"""Mirror where the operator's hand goes, not each joint (arm over the top, measured arm model).

Joint by joint, one straight move of the hand needs shoulder, elbow and wrist to agree, on two arms
with other proportions, and every error adds up at the palm. Here the operator's hand is measured
relative to the own shoulder with the depth camera (HandPlace): direction and length of the line
shoulder -> wrist. How far it has moved since the start, times SCALE, moves the robot's palm the same way: up is
up, away from the shoulder is away from the base, sideways turns the base. The model gives the joints
for it. The operator's wrist joint is not used, so the hand's pitch is free: it stays at the start
pose's (level) wherever that is possible, and higher up it tilts as far as a place near the base needs.
With a level hand alone the palm had a ring of 7 cm; tilting more than doubles the area.

Going on beyond a limit does not count (like a mouse at the edge of the screen, SLIP): when the hand
turns back, the arm follows at once instead of waiting until the hand is back where it left the limit.

"Away" is towards the camera, for operator and robot. (Until 2026-12-24 it was the way the arm pointed at the
start. With a V sign beside the shoulder that is 50 deg to the side, and reaching forward turned the base.)
"""
import math

import arm_mirror
from arm_model import GOOD_START

SHOULDER_S, HIDDEN_M = 2.0, 0.15  # HandPlace: memory of the shoulder's depth; this much nearer is a hand before it
BEHIND_M = 0.10                   # a shoulder this far behind the wrist is seen itself
FARTHEST_M = 4.0                  # the D455 sometimes sends whole frames of 65.5 m (2026-12-24 21:23)
NEAREST_M = 0.08                  # a wrist nearer to the shoulder has no direction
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
# No running ahead of a moving hand to make up for the motors' delay (tried 2026-12-24, 19:20 to 20:00): the
# noise of the camera ran ahead too, and the fingertips shook twice as much, 0.9 instead of 0.46 cm.
SLIP = 0.10                       # at most this fast (robot m/s): a short wrong reading shifts little

# The height keeps its place. Every push down at the table used to raise it for good: by 23 cm in the three rounds
# of 2026-12-24 21:41, where the hand was down at the lap and 18 fists closed 3-4 cm above the sponge. Now it gives
# way by SLIP_UP at most and comes back while the hand moves up or down, by this share of the way.
SLIP_UP, SLIP_BACK = 0.05, 0.3


def tilt(up):
    return TILT * max(0.0, min(1.0, (up - TILT_FROM) / (TILT_TO - TILT_FROM)))


def _line(start, end):
    d = [b - a for a, b in zip(start, end)]
    flat = math.hypot(d[0], d[2])
    out = {"shoulder": math.degrees(math.atan2(-d[1], flat))}
    if flat >= arm_mirror.MIN_YAW_REACH_M:
        out["base"] = math.degrees(math.atan2(d[0], -d[2]))
    return out


class HandPlace:
    """Where the operator's wrist is from the shoulder, measured by the depth camera, as the controller's angles.

    The skeleton cannot tell how far a hand reaches towards the camera. In the round of 2026-12-24 21:31 it said
    17-19 cm while the hand was 45-65 cm in front of the shoulder, so the palm stayed at the base and no sponge was
    reached; where depth and skeleton disagreed, the skeleton had won. The wrist's depth is there in 91-97% of the
    frames of six runs, gaps are mostly one frame, and it is no noisier than the skeleton. The elbow is not needed:
    its angle here stands for the distance (hand_at turns it back).

    The shoulder's own depth is hidden by the hand in front of it, and missing on dark clothes. It moves little,
    so its last SHOULDER_S count, without those much nearer than the rest.
    """
    def __init__(self):
        self.reset()

    def reset(self):
        self.depths, self.nearer_since, self.ray = [], None, None

    def _shoulder(self, points, wrist, now):
        p = points.get("Right_Shoulder") or {}
        place = _xyz(p)
        if place is not None:
            self.ray = place[0] / place[2], place[1] / place[2]
            near = bool(self.depths) and self._depth() - place[2] > HIDDEN_M
            behind = wrist is not None and place[2] - wrist[2] > BEHIND_M
            # Much nearer is the hand in front of it. Only if it is that for long, and still behind the wrist, the
            # person came nearer.
            self.nearer_since = None if not (near and behind) else self.nearer_since or now
            if near and behind and now - self.nearer_since > SHOULDER_S:
                self.depths, self.nearer_since, near = [], None, False
            if not near and not arm_mirror.shoulder_covered(points):
                self.depths = [(t, z) for t, z in self.depths if now - t <= SHOULDER_S] + [(now, place[2])]
        if not self.depths or self.ray is None or not p.get("visible"):
            return None
        z = self._depth()
        return self.ray[0] * z, self.ray[1] * z, z

    def _depth(self):
        zs = sorted(z for _, z in self.depths)
        return zs[len(zs) // 2]

    def __call__(self, frame, now):
        """Angles with None where not measured, or None if there is no arm."""
        points = (frame.get("human_arm") or {}).get("points") or {}
        wrist = _xyz(points.get("Right_Wrist") or {})
        shoulder = self._shoulder(points, wrist, now)
        if shoulder is None and wrist is None:
            return None
        out = dict.fromkeys(arm_mirror.NAMES)
        if shoulder is None or wrist is None:
            return out
        length = max(NEAREST_M, min(UPPER_M + FORE_M, math.dist(shoulder, wrist)))
        out.update(_line(shoulder, wrist), elbow=math.degrees(math.acos(max(-1.0, min(1.0, (
            length ** 2 - UPPER_M ** 2 - FORE_M ** 2) / (2 * UPPER_M * FORE_M))))))
        return out


def _xyz(p):
    values = [p.get(k) for k in ("X_m", "Y_m", "Z_m")]
    return values if p.get("valid") and all(
        isinstance(v, (int, float)) and math.isfinite(v) for v in values) and 0.1 < values[2] < FARTHEST_M else None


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
        self.reset()

    def reset(self):
        """A new start: the hand's place now is the start pose."""
        self.waiting = True           # the hand has not moved yet
        self.last, self.slip = (0.0, 0.0, 0.0), [0.0, 0.0, 0.0]   # slip: away, sideways, up
        self.still()

    def still(self):
        """The arm was stopped or the hand not seen: its speed is not known."""
        self.calm = None
        self.path, self.time, self.net = [], 0.0, 0.0      # places of the last NET_S; the speed over them

    def _watch(self, moved, dt):
        """Note the hand's place and its speed over NET_S."""
        self.time += dt
        self.path.append((self.time, moved))
        while len(self.path) > 2 and self.path[1][0] <= self.time - NET_S:
            self.path.pop(0)
        self.net = math.dist(moved, self.path[0][1]) / max(self.time - self.path[0][0], NET_S)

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

    def over(self, pose, up):
        """IDs 2-4 for the palm above the place it has in `pose`, at least `up` high, or None."""
        out, now = self.model.points(pose)["palm"]
        return self.reachable(out, max(up, now), self._pitch(pose))

    def _pitch(self, start):
        """The pitch of a level hand, from the first start: at a later one (R) the hand may be tilted."""
        if self.level is None:
            pitch = self.model.pitch(start) - tilt(self.model.points(start)["palm"][1])
            self.level = pitch if self._ok(*MIDDLE, pitch) else self.model.pitch({1: 0, **GOOD_START})
        return self.level

    def target(self, start, zero, now, sign=1, dt=0.05):
        """Joint goals for the operator's angles `now`, given their angles `zero` at the pose `start`."""
        first = zero.get("base")
        turn = first if now["base"] is None else now["base"]
        x0, y0, z0 = hand_at(first or 0.0, zero["shoulder"], zero["elbow"])
        x, y, z = hand_at(turn or 0.0, now["shoulder"], now["elbow"])
        moved = tuple(self.scale * d for d in (x - x0, y - y0, z - z0))
        self._watch(moved, dt)
        before = self.last[2]
        self.last = moved = self._steady(moved, dt)
        back = SLIP_BACK * abs(moved[2] - before)
        self.slip[2] -= max(-back, min(back, self.slip[2]))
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
            self.slip[2] = max(-SLIP_UP, min(SLIP_UP, self.slip[2]))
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
