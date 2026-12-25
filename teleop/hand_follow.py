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
from arm_model import GOOD_START, REACH

SHOULDER_S, HIDDEN_M = 2.0, 0.15  # HandPlace: memory of the shoulder's depth; this much nearer is a hand before it
OTHER_RAY = 0.3                   # the shoulder seen this far beside its last place (metres at 1 m) ...
TOO_FAR_M = 0.65, 0.45            # a shoulder this far behind the wrist, the elbow, is the wall behind the person
APART_M = 0.15, 0.12              # wrist and elbow this far beside the shoulder do not hide it
BEHIND_M = 0.10                   # a shoulder this far behind the wrist is seen itself
FARTHEST_M = 4.0                  # the D455 sometimes sends whole frames of 65.5 m (2026-12-24 21:23)
NEAREST_M = 0.08                  # a wrist nearer to the shoulder has no direction
UPPER_M, FORE_M = 0.28, 0.25      # an average adult's arm; an error only changes the scale a little
SCALE = 0.8                       # robot centimetres per operator centimetre (0.6 until 2026-12-24)
# From the sponge to the bowl the palm goes 30 cm sideways, 38 cm for the hand: past the own face, and in the second
# round of 2026-12-24 22:16 the base turned to 19 deg where the bowl was at 40. So the hand's way to that side, from
# its place at the start, counts this much more. The side of the sponge stays as it is: there the hand must aim.
WIDE = 1.8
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
LEAST_DOWN = 0.08                 # m/s: a height that had to be kept (least_up) is given up this slowly
RISE_OUT_M = 0.32                 # going home it rises this far out at most: at the limit of its reach it cannot
SLIP = 0.10                       # at most this fast (robot m/s): a short wrong reading shifts little

# The height keeps its place. Every push down at the table used to raise it for good: by 23 cm in the three rounds
# of 2026-12-24 21:41, where the hand was down at the lap and 18 fists closed 3-4 cm above the sponge. Now it gives
# way by SLIP_UP at most and comes back while the hand moves up or down, by this share of the way.
SLIP_UP, SLIP_BACK = 0.05, 0.3

# The camera measures the wrist of an open hand too near. In the 28 fists of 2026-12-24 21:41 and 21:52 the hand
# seemed 5 cm (up to 12) nearer to the shoulder within two frames, stayed so, and was back with the hand open; the
# measured forearm got shorter too. The palm drew back from 35 to 28 cm while the fingers closed, and out again when
# they opened, against the sponge. So the palm stays where it is while the hand closes or opens (Grasp), height
# excepted. What the reading jumped by meanwhile is made up for until the hand is open again, then given back slowly.
CLOSING, OPENING, SHUT = 100, 120, 50   # finger values: an open hand below the first closes, a fist above the second
                                  # opens. At the start only below the third is a fist: a V sign is 90
CHANGE_S, BUSY_S = 0.5, 1.0       # the palm stays this long; at most the second with fingers seen to and fro
LATE_S = 0.3                      # fingers not seen this long: the jump may have come before they show it
JUMP_M, JUMP_SIDE_M = 0.10, 0.03  # robot palm: at most this much is made up for (the jump is mostly in depth, towards
                                  # the camera); more is a real movement
GIVE_BACK = 0.05                  # robot palm, m/s
# With 10 cm made up for, the palm stayed far out for the whole way to the bowl, where the base hardly turns. Once the
# fist is this much higher than it was, it has hold of the sponge: then this share of the hand's way is given back.
LIFTED_M, CARRY_BACK = 0.03, 0.3
# On the way to the bowl, past the own face, the hand sinks by 5-11 cm (all carries of 2026-12-24 22:29 to 22:58) and
# the sponge scraped along the bowl's edge. So a fist that closed below CARRY_FROM and was lifted keeps the height it
# has reached, up to CARRY_UP, until it is open (Carry). It is never pushed up by this. CARRY_RISE: one wrong reading
# counts little.
CARRY_FROM, CARRY_UP, CARRY_RISE = 0.16, 0.24, 0.20     # robot palm: m, m, m/s
# At the edge of the reach (36 cm) every way up swings a few mm further out before it comes back, so none was allowed:
# the palm stayed 9-13 cm too low for 2-3 s (2026-12-24 22:48 and 22:54), beside or beyond the bowl, until the
# operator drew the hand back. So with the sponge lifted the palm itself comes in to CARRY_OUT, this fast.
CARRY_OUT, CARRY_IN = 0.335, 0.10                       # robot palm: m from the base axis, m/s
# Readings are wrong now and then. Two reviews (GPT, 2026-12-25) made the palm fall by 11 cm with one reading of an open
# hand, stay up with an open hand seen on and off, and count a V sign or a fist from before a loss as a grip. So both need
# SURE_S of readings that say the same, with gaps of LATE_S at most; one that says the opposite starts anew.
SURE_S, SURE_READINGS = 0.2, 3                          # at least so many
GRIP = 70                 # finger value of a curled finger; three of four make a fist, as in hand_link.py
OFF_TABLE = 0.02          # the arm itself must have risen this much too, for SURE_S, and the palm comes in only while so
HANGS_M = 0.02            # the loaded arm hangs this much below its goal: so much above its real place is kept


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
        place, elbow = _xyz(p), _xyz(points.get("Right_Elbow") or {})
        # Dark clothes: 2.7 m, the wall, instead of 1.5. It stayed in memory, and nobody could start for 79 s
        # (2026-12-25 14:09).
        if place is not None and any(j is not None and place[2] - j[2] > far for j, far in zip((wrist, elbow), TOO_FAR_M)):
            place = None
        if place is not None:
            last, self.ray = self.ray, (place[0] / place[2], place[1] / place[2])
            # ... and at another depth is somebody else's. 2026-12-25 13:30: someone at 1.66 m behind the participant was
            # taken for a moment. Their depth stayed, and a bent elbow was "straight" for 6 s: "Bend your elbow".
            if last and self.depths and math.dist(last, self.ray) > OTHER_RAY and abs(self._depth() - place[2]) > HIDDEN_M:
                self.depths, self.nearer_since = [], None
            near = bool(self.depths) and self._depth() - place[2] > HIDDEN_M
            behind = wrist is not None and place[2] - wrist[2] > BEHIND_M or all(
                j is not None and math.dist((j[0] / j[2], j[1] / j[2]), self.ray) * place[2] > apart
                for j, apart in zip((wrist, elbow), APART_M))
            # Much nearer is the hand in front of it. Only if it is that for long, and still behind the wrist or
            # beside the whole arm, the person came nearer.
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


class Grasp:
    """Takes the jump out of the hand's place when the hand closes or opens."""
    def __init__(self):
        self.reset()

    def reset(self):
        self.shut = None              # True: a fist, False: open, None: not known yet
        self.left = self.busy = 0.0   # the palm stays for this long; it did for this long
        self.extra = (0.0, 0.0)       # added to the measured place: away, sideways
        self.at = self.sure = (0.0, 0.0)      # the last place; the last one with the fingers seen as before
        self.age = math.inf           # of `sure`
        self.unsure = False
        self.last, self.low = None, math.inf  # the measured place before; the lowest one of this fist

    def lost(self):
        """Not seen for a while: the hand may have opened or closed, and is somewhere else."""
        self.left, self.age, self.unsure = 0.0, math.inf, True

    def _look(self, fingers):
        """Open or shut? Begins a change."""
        if self.shut is None:
            if fingers > OPENING or fingers < SHUT:
                self.shut = fingers < SHUT
        elif fingers > OPENING if self.shut else fingers < CLOSING:
            self.shut, self.low = not self.shut, math.inf
            if not self.unsure:
                self.left = max(0.0, min(CHANGE_S, BUSY_S - self.busy))
                if self.age <= LATE_S:
                    self.at = self.sure
            elif not self.shut:
                self.extra = (0.0, 0.0)       # opened meanwhile: nothing to make up for
        self.unsure = False

    def __call__(self, moved, fingers, dt):
        """`moved` without the jump. `fingers`: 0 closed to 180 open, or None if not seen."""
        self.busy = self.busy + dt if self.left > 0 else max(0.0, self.busy - dt)
        self.left, self.age = max(0.0, self.left - dt), self.age + dt
        if fingers is not None:
            self._look(fingers)
        if self.left > 0:
            away, side = self.at[0] - moved[0], self.at[1] - moved[1]
            self.extra = (max(0.0 if self.shut else -JUMP_M, min(JUMP_M, away)),      # a fist never seems further out
                          max(-JUMP_SIDE_M, min(JUMP_SIDE_M, side)))
        else:
            give = 0.0
            if not self.shut or (fingers is not None and fingers >= CLOSING):
                give = GIVE_BACK * dt
            elif self.last is not None and moved[2] > self.low + LIFTED_M:
                give = CARRY_BACK * math.dist(moved, self.last)
            part = max(0.0, 1 - give / max(math.hypot(*self.extra), 1e-9))
            self.extra = self.extra[0] * part, self.extra[1] * part
        self.last, self.low = moved, min(self.low, moved[2])
        self.at = moved[0] + self.extra[0], moved[1] + self.extra[1]
        if self.shut is not None and fingers is not None and (fingers < CLOSING if self.shut else fingers > OPENING):
            self.sure, self.age = self.at, 0.0
        return (*self.at, moved[2])


def grip(digits):
    """True: a fist, False: open, None: neither or not seen. From five finger values, thumb first; three of four decide."""
    if not (isinstance(digits, (list, tuple)) and len(digits) == 5
            and all(isinstance(v, (int, float)) and math.isfinite(v) for v in digits)):
        return None
    four = sorted(digits[1:])
    return True if four[2] < GRIP else False if four[1] > OPENING else None


class Carry:
    """V2 (guide.VERSIONS): keeps the height of a sponge that was lifted, and the palm not too far out."""
    def __init__(self):
        self.reset()

    def reset(self):
        self.height = None            # the palm stays this high
        self.most_out = REACH         # how far out it may be
        self.grip = None              # True: surely a fist, False: surely open, None: not known
        self.low = None               # (sent, real) lowest palm height of this fist; None: it closed too high to count
        self.clear = 0.0              # this long off the table
        self._forget()

    def _forget(self):
        self.seen, self.time, self.readings, self.first, self.gap = None, 0.0, 0, None, 0.0

    def lost(self):
        """Not followed for a while. A height is kept; a fist not lifted yet must be seen anew."""
        self._forget()
        if self.height is None:
            self.grip, self.low, self.clear = None, None, 0.0

    def _look(self, now, at, dt):
        if now is None:
            self.gap += dt
            if self.gap > LATE_S:
                self._forget()
            return
        if now != self.seen:
            self._forget()
            self.seen, self.readings, self.first = now, 1, at
        else:
            self.time, self.readings = self.time + dt, self.readings + 1
            self.first = min(self.first, at)
        self.gap = 0.0
        if now != self.grip and self.time >= SURE_S and self.readings >= SURE_READINGS:
            self.grip, self.height, self.clear = now, None, 0.0
            self.low = self.first if now and self.first[0] <= CARRY_FROM else None

    def __call__(self, fist, sent, real, wanted, dt):
        """fist: from grip(); sent, real: palm height of the arm's goal, and its own; wanted: what the hand asks for."""
        self._look(fist, (sent, real), dt)
        off = False
        if self.low is not None:
            if self.height is None:
                self.low = min(self.low[0], sent), min(self.low[1], real)
            off = real > self.low[1] + OFF_TABLE
            self.clear = self.clear + dt if off else 0.0
        most = min(CARRY_UP, wanted, real + HANGS_M)
        if self.height is not None:
            self.height = max(self.height, min(most, self.height + CARRY_RISE * dt))
        elif self.low is not None and sent > self.low[0] + LIFTED_M and self.clear >= SURE_S:
            self.height = min(most, sent)
        if self.height is None:
            self.most_out = min(REACH, self.most_out + GIVE_BACK * dt)
        elif off:
            self.most_out = max(CARRY_OUT, self.most_out - CARRY_IN * dt)


class HandFollow:
    def __init__(self, model, scale=SCALE, tilting=True):
        self.model, self.scale, self.tilting = model, scale, tilting
        self.level = None             # the hand's pitch near the table; a new operator (R) keeps it
        self.limited = []             # limits that kept the palm from following the hand
        self.grasp = Grasp()
        self.least_up = 0.0           # guide.py: the palm stays this high above the table
        self.lifts = False            # V2 (guide.VERSIONS): with the sponge lifted keep its height and come in
        self.carry = Carry()
        self.reset()

    def reset(self):
        """A new start: the hand's place now is the start pose."""
        self.waiting = True           # the hand has not moved yet
        self.last, self.slip = (0.0, 0.0, 0.0), [0.0, 0.0, 0.0]   # slip: away, sideways, up
        self.grasp.reset()
        self.least = self.least_up = 0.0
        self.carry.reset()
        self.still()

    def still(self):
        """The arm was stopped or the hand not seen: its speed is not known."""
        self.calm = None
        self.path, self.time, self.net = [], 0.0, 0.0      # places of the last NET_S; the speed over them
        self.carry.lost()

    def lost(self):
        self.grasp.lost()
        self.carry.lost()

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
        """IDs 2-4 for the palm above the place it has in `pose`, at least `up` high, or None.

        From far out it comes nearer."""
        out, now = self.model.points(pose)["palm"]
        return self.reachable(min(out, RISE_OUT_M), max(up, now), self._pitch(pose))

    def _pitch(self, start):
        """The pitch of a level hand, from the first start: at a later one (R) the hand may be tilted."""
        if self.level is None:
            pitch = self.model.pitch(start) - tilt(self.model.points(start)["palm"][1])
            self.level = pitch if self._ok(*MIDDLE, pitch) else self.model.pitch({1: 0, **GOOD_START})
        return self.level

    def target(self, start, zero, now, sign=1, dt=0.05, fingers=None, fist=None, goal=None, present=None):
        """Joint goals for the operator's angles `now`, given their angles `zero` at the pose `start`."""
        first = zero.get("base")
        turn = first if now["base"] is None else now["base"]
        x0, y0, z0 = hand_at(first or 0.0, zero["shoulder"], zero["elbow"])
        x, y, z = hand_at(turn or 0.0, now["shoulder"], now["elbow"])
        side = (y - y0) * (WIDE if y > y0 else 1.0)
        moved = self.grasp(tuple(self.scale * d for d in (x - x0, side, z - z0)), fingers, dt)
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
        if self.lifts:
            sent, real = (self.model.points(p or start)["palm"][1] for p in (goal, present or goal))
            self.carry(fist, sent, real, want[2], dt)
        self.least = max(self.least_up, self.carry.height or 0.0, self.least - LEAST_DOWN * dt)
        want[2] = max(want[2], self.least)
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
        out = math.hypot(ahead, want[1])
        held = self.carry.most_out < REACH and out > self.carry.most_out
        pose = self.reachable(self.carry.most_out if held else out, want[2], pitch)
        if held and not self.limited:
            self.limited = ["reach"]              # beyond it the hand's way does not count
        return pose, math.atan2(want[1], ahead), ahead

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
