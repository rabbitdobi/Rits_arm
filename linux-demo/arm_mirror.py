"""Mirror the operator's right-arm joint angles onto the four XM430 joints (v3).

Angles come from two sources checked against each other:
  * MediaPipe Pose world landmarks: a smooth metric 3D skeleton inferred from the body.
  * D455 measured joint depth: real distance, but jumps at clothing edges and holes.
Shoulder elevation and elbow flexion are averaged when both agree within AGREE_DEG;
otherwise the skeleton is used. The D455 also confirms the operator stands 0.7-2.5 m away.

  base      shoulder->wrist line swinging left/right (yaw seen from above)
  shoulder  upper-arm elevation above horizontal
  elbow     elbow flexion (0 = straight)
  wrist     hand (index/pinky knuckles) bent up/down relative to the forearm

States
  WAIT    no motion. Engages by itself once the used joints are tracked and steady.
  LIVE    each joint follows sign * gain * (human change since engage), within +-range
          of the start pose, at most speed deg/s. A bad frame holds the arm where it is;
          more than HOLD_TO_WAIT s without tracking returns to WAIT (re-engages, no jump).
  STOPPED operator pressed S. Only G resumes (through WAIT).
Whenever motion stops (S, loss, glitch hold) the goal is set to where the motors are,
so no queued move keeps running.
"""

import json
import math
import time

COUNTS_PER_DEG = 4096 / 360
INTERVAL = 0.10           # seconds between goal writes
MAX_GAP = 0.40            # older or more widely spaced frames are not used for motion
HOLD_TO_WAIT = 1.0        # seconds without tracking before a fresh steady start is required
STEADY_S = 0.6            # how long the arm must be steady to engage
STEADY_MIN_FRAMES = 4
STEADY_DEG = 8.0          # max spread of each used angle over STEADY_S
OUTLIER_DEG = 25.0        # a (median-filtered) sample this far from the estimate is dropped...
OUTLIER_ACCEPT = 6        # ...unless this many in a row agree (a genuine fast move)
DEADBAND_DEG = 1.5
SMOOTHING = 0.4           # weight of each accepted sample
LAG_COUNTS = 40           # allowed motor lag behind the goal before the run stops
MIN_VISIBILITY = 0.5
MIN_YAW_REACH_M = 0.10    # horizontal reach below which yaw is undefined (arm hanging)
WRIST_MAX_FOREARM_ELEV = 65.0  # wrist pitch undefined when the forearm is near vertical
AGREE_DEG = 15.0
FUSED = ("shoulder", "elbow")
OPERATOR_Z = (0.7, 2.5)
NAMES = ("base", "shoulder", "elbow", "wrist")
MOTORS = (1, 2, 3, 4)
# Landmarks each angle needs (world visibility and, where available, image visibility).
NEEDS = {"base": ("Shoulder", "Wrist"), "shoulder": ("Shoulder", "Elbow"),
         "elbow": ("Shoulder", "Elbow", "Wrist"), "wrist": ("Elbow", "Wrist", "Index", "Pinky")}


def _sub(a, b):
    return [x - y for x, y in zip(a, b)]


def _dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def _norm(a):
    return math.sqrt(_dot(a, a))


def _angle(a, b):
    cosine = _dot(a, b) / (_norm(a) * _norm(b))
    return math.degrees(math.acos(max(-1.0, min(1.0, cosine))))


def wrap(delta):
    return (delta + 180.0) % 360.0 - 180.0


def world_angles(points, image_points=None):
    """Angles (degrees, None where undefined) from pose world points, or None if no arm.

    World axes: x right, y down, z away from the camera. image_points, when given, are the
    tracker's per-joint image results; a joint the image tracker marks invisible is unusable.
    """
    if not points:
        return None

    def get(joint):
        p = points.get(f"Right_{joint}")
        if not p or p.get("visibility", 0) < MIN_VISIBILITY:
            return None
        if image_points is not None and joint in ("Shoulder", "Elbow", "Wrist"):
            if not (image_points.get(f"Right_{joint}") or {}).get("visible"):
                return None
        return [p["x"], p["y"], p["z"]]

    pts = {j: get(j) for j in ("Shoulder", "Elbow", "Wrist", "Index", "Pinky")}
    if pts["Shoulder"] is None:
        return None
    out = dict.fromkeys(NAMES)
    s, e, w = pts["Shoulder"], pts["Elbow"], pts["Wrist"]
    if w is not None:
        reach = _sub(w, s)
        if math.hypot(reach[0], reach[2]) >= MIN_YAW_REACH_M:
            out["base"] = math.degrees(math.atan2(reach[0], -reach[2]))
    if e is not None and _norm(_sub(e, s)) >= 0.08:
        upper = _sub(e, s)
        out["shoulder"] = math.degrees(math.atan2(-upper[1], math.hypot(upper[0], upper[2])))
        if w is not None and _norm(_sub(w, e)) >= 0.08:
            out["elbow"] = 180.0 - _angle(_sub(s, e), _sub(w, e))
    if e is not None and w is not None and pts["Index"] is not None and pts["Pinky"] is not None:
        fore = _sub(w, e)
        knuckles = [(a + b) / 2 for a, b in zip(pts["Index"], pts["Pinky"])]
        hand = _sub(knuckles, w)
        forearm_elev = math.degrees(math.atan2(-fore[1], math.hypot(fore[0], fore[2]))) if _norm(fore) else 90
        if _norm(fore) >= 0.08 and 0.03 <= _norm(hand) <= 0.25 and abs(forearm_elev) <= WRIST_MAX_FOREARM_ELEV:
            unit = [x / _norm(fore) for x in fore]
            # A fixed "up" reference (camera -y) perpendicular to the forearm: it cannot flip
            # with the elbow pose. Undefined (held) when the forearm points up or down.
            up = _sub([0.0, -1.0, 0.0], [x * -unit[1] for x in unit])
            up = [x / _norm(up) for x in up]
            out["wrist"] = math.degrees(math.atan2(_dot(hand, up), _dot(hand, unit)))
    return out


def operator_distance(frame):
    """Median D455-measured distance of the right shoulder/elbow (metres), or None."""
    arm = frame.get("human_arm") or {}
    points = (arm.get("stabilized") or arm).get("points") or {}
    zs = [p.get("Z_m") for n in ("Right_Shoulder", "Right_Elbow")
          for p in [points.get(n) or {}] if p.get("valid") and isinstance(p.get("Z_m"), (int, float))]
    return sorted(zs)[len(zs) // 2] if zs else None


def depth_angles(frame):
    """Shoulder elevation and elbow flexion from D455-measured joint XYZ (camera frame)."""
    arm = frame.get("human_arm") or {}
    points = (arm.get("stabilized") or arm).get("points") or {}

    def xyz(name):
        p = points.get(name) or {}
        values = [p.get(k) for k in ("X_m", "Y_m", "Z_m")]
        if not p.get("valid") or not all(isinstance(v, (int, float)) and math.isfinite(v) for v in values):
            return None
        return values

    s, e, w = xyz("Right_Shoulder"), xyz("Right_Elbow"), xyz("Right_Wrist")
    if s is None or e is None or w is None:
        return {}
    upper, fore = _sub(e, s), _sub(w, e)
    if not (.1 <= _norm(upper) <= .65 and .1 <= _norm(fore) <= .65):
        return {}  # implausible bone lengths: a depth edge or hole
    return dict(shoulder=math.degrees(math.atan2(-upper[1], math.hypot(upper[0], upper[2]))),
                elbow=180.0 - _angle(_sub(s, e), _sub(w, e)))


def fuse(world, depth):
    """Average skeleton and depth angles where they agree; otherwise trust the skeleton."""
    if world is None:
        return None, {}
    fused, source = dict(world), {}
    for n in FUSED:
        w, d = world.get(n), depth.get(n)
        if w is None:
            continue
        if d is not None and abs(d - w) <= AGREE_DEG:
            fused[n], source[n] = (w + d) / 2, "fused"
        else:
            source[n] = "world"
    return fused, source


class AngleFilter:
    """Median-of-3, then outlier gate, then smoothing. Yaw is kept continuous (unwrapped)."""

    def __init__(self, circular=False):
        self.circular = circular
        self.reset()

    def reset(self, value=None):
        self.value, self.pending, self.recent = value, [], []

    def diff(self, a, b):
        return wrap(a - b) if self.circular else a - b

    def _unwrap(self, sample):
        ref = self.value if self.value is not None else (self.recent[-1] if self.recent else None)
        return sample if (ref is None or not self.circular) else ref + wrap(sample - ref)

    def check(self, sample):
        """Verdict for sample without changing state: 'ok', 'outlier' or 'missing'."""
        if sample is None:
            return "missing"
        if self.value is None:
            return "ok"
        candidate = self._median(self._unwrap(sample))
        if abs(candidate - self.value) <= OUTLIER_DEG:
            return "ok"
        pending = (self.pending + [candidate])[-OUTLIER_ACCEPT:]
        consistent = len(pending) == OUTLIER_ACCEPT and max(pending) - min(pending) <= OUTLIER_DEG
        return "ok" if consistent else "outlier"

    def _median(self, unwrapped):
        window = (self.recent + [unwrapped])[-3:]
        return sorted(window)[len(window) // 2]

    def update(self, sample):
        verdict = self.check(sample)
        if sample is None:
            self.pending, self.recent = [], []  # a gap breaks any run of agreeing samples
            return verdict
        unwrapped = self._unwrap(sample)
        candidate = self._median(unwrapped)
        self.recent = (self.recent + [unwrapped])[-3:]
        if self.value is None:
            self.value = candidate
        elif verdict == "outlier":
            self.pending = (self.pending + [candidate])[-OUTLIER_ACCEPT:]
        elif abs(candidate - self.value) > OUTLIER_DEG:   # accepted fast move
            self.value, self.pending = candidate, []
        else:
            self.pending = []
            self.value += SMOOTHING * (candidate - self.value)
        return verdict


class MirrorControl:
    """Called by the vision loop once per frame; owns all arm writes while live."""

    def __init__(self, bus, limits, joints=MOTORS, signs=(1, 1, 1, 1), gains=(1, 1, 1, 1),
                 range_deg=30.0, speed_deg=20.0, goal=None, clock=None, log=None, start_delay=0.0):
        if goal is None:
            raise ValueError("MirrorControl needs the locked starting goal")
        self.clock = clock or time.perf_counter
        self.bus, self.limits, self.log = bus, limits, log
        self.joints = [m for m in MOTORS if m in set(joints)]
        self.used = [NAMES[m - 1] for m in self.joints]
        self.signs = dict(zip(MOTORS, signs))
        self.gains = dict(zip(MOTORS, gains))
        self.range = int(range_deg * COUNTS_PER_DEG)                    # round inward
        self.max_step = max(1, int(speed_deg * INTERVAL * COUNTS_PER_DEG))
        self.goal = dict(goal)          # what the motors are commanded to now
        self.home = dict(goal)          # the +-range limit is always measured from here
        self.filters = {n: AngleFilter(circular=(n == "base")) for n in NAMES}
        self.state, self.reason = "WAIT", "starting"
        self.zero = self.start = None
        self.steady = []
        self.last_frame = self.last_send = self.last_good = self.last_number = None
        self.present = None
        self.note = None
        self.source, self.operator = {}, False
        self.start_delay, self.not_before = start_delay, None
        self.status = "WAIT | stand ~1.5 m back, hold your right arm still"

    # -- helpers -------------------------------------------------------------------------
    def _set(self, state, reason):
        self.state, self.reason = state, reason

    def _hold_here(self):
        """Stop any queued motion: command the motors to where they are now."""
        self.present = self.bus.positions()
        here = {m: self.present[m] for m in self.goal}
        if here != self.goal:
            self.bus.send_pose(here)
            self.goal = here

    def _record(self, captured, raw, verdicts, target, sent, skeleton, depth, distance):
        if self.log is None:
            return

        def r(d):
            return {k: (None if v is None else round(v, 2)) for k, v in (d or {}).items()}
        entry = dict(t=round(captured, 4), state=self.state, reason=self.reason, raw=r(raw),
                     skeleton=r(skeleton), depth=r(depth), source=self.source,
                     operator_z=None if distance is None else round(distance, 3), verdict=verdicts,
                     filtered={n: (None if f.value is None else round(f.value, 2)) for n, f in self.filters.items()},
                     goal=self.goal, target=target, sent=sent, present=self.present)
        self.log(json.dumps(entry, separators=(",", ":")))

    def _try_engage(self, now):
        self.steady = [(t, a) for t, a in self.steady if now - t <= STEADY_S]
        if len(self.steady) < STEADY_MIN_FRAMES or now - self.steady[0][0] < STEADY_S * 0.75:
            return
        zero = {}
        for n in NAMES:
            values = [a[n] for _, a in self.steady if a[n] is not None]
            if n in self.used and len(values) < len(self.steady):
                return
            if not values:
                zero[n] = None
                continue
            base = values[0]
            rel = sorted(wrap(v - base) if n == "base" else v - base for v in values)
            if n in self.used and rel[-1] - rel[0] > STEADY_DEG:
                return
            zero[n] = base + rel[len(rel) // 2]  # median: one odd sample cannot set the zero
        self.present = self.bus.positions()
        if any(abs(self.present[m] - self.goal[m]) > LAG_COUNTS for m in self.goal):
            self._set("STOPPED", "arm is away from its commanded pose")
            self.note = "STOPPED | arm is away from its commanded pose: check it, press G"
            return
        for n in NAMES:
            self.filters[n].reset(zero[n])
        self.zero = zero
        self.start = dict(self.goal)
        self._set("LIVE", "engaged")
        self.last_send = self.clock()
        self.last_good = now

    def _target(self):
        target = {}
        for motor, name in zip(MOTORS, NAMES):
            value = self.filters[name].value
            if motor not in self.joints or value is None or self.zero.get(name) is None:
                target[motor] = self.goal[motor]
                continue
            change = value - self.zero[name]  # filters are unwrapped, so no +-180 flip
            if abs(change) < DEADBAND_DEG:
                change = 0.0
            goal = self.start[motor] + self.signs[motor] * self.gains[motor] * change * COUNTS_PER_DEG
            home = self.home[motor]
            low, high = self.limits[motor]
            goal = max(home - self.range, min(home + self.range, goal))
            target[motor] = int(max(low, min(high, round(goal))))
        return target

    # -- main entry ----------------------------------------------------------------------
    def frame(self, frame, key, captured, now):
        # Keys first: a repeated camera frame must never swallow S or G.
        if key in (ord("s"), ord("S")) and self.state != "STOPPED":
            self._set("STOPPED", "operator pressed S")
            self.note = None
            self._hold_here()
        elif key in (ord("g"), ord("G")) and self.state == "STOPPED":
            self._set("WAIT", "G pressed")
            self.steady, self.note = [], None

        number = frame.get("depth", {}).get("color_frame_number")
        if number is not None and number == self.last_number:
            return  # same camera frame twice: not new evidence
        self.last_number = number
        gap = self.last_frame is not None and not 0 < captured - self.last_frame <= MAX_GAP
        self.last_frame = captured
        fresh = not gap and self.clock() - captured <= MAX_GAP

        arm = frame.get("human_arm") or {}
        skeleton = world_angles(arm.get("world_points"), arm.get("points")) if fresh else None
        depth = depth_angles(frame) if fresh else {}
        distance = operator_distance(frame) if fresh else None
        raw, self.source = fuse(skeleton, depth)
        self.operator = distance is not None and OPERATOR_Z[0] <= distance <= OPERATOR_Z[1]

        # Long loss is decided before this frame can count as tracking.
        if self.state == "LIVE" and captured - self.last_good > HOLD_TO_WAIT:
            self._set("WAIT", "tracking lost > 1 s")
            self.steady = []
            self._hold_here()

        tracked = raw is not None and self.operator and all(raw[n] is not None for n in self.used)
        verdicts = {}
        if self.state == "LIVE":
            if tracked:
                verdicts = {n: self.filters[n].check(raw[n]) for n in self.used}
                if all(v == "ok" for v in verdicts.values()):
                    for n in NAMES:
                        self.filters[n].update(raw[n])
                else:  # glitch: only the offending filters learn from it; arm holds
                    for n, v in verdicts.items():
                        if v == "outlier":
                            self.filters[n].update(raw[n])
                    tracked = False
            else:
                for n in self.used:
                    self.filters[n].update(None)
        if tracked:
            self.last_good = captured

        if self.not_before is None:
            self.not_before = captured + self.start_delay
        target = sent = None
        if self.state == "WAIT":
            if captured < self.not_before:
                self.steady = []
            elif tracked:
                self.steady.append((captured, raw))
                self._try_engage(captured)
            else:
                self.steady = []
        elif self.state == "LIVE" and self.clock() - self.last_send >= INTERVAL:
            self.present = self.bus.positions()
            lag = max(abs(self.present[m] - self.goal[m]) for m in self.goal)
            if lag > LAG_COUNTS + self.max_step:
                from xm430_arm_demo import DemoError
                raise DemoError(f"Position tracking failed: a motor lags its goal by {lag} counts")
            if not tracked or self.clock() - captured > MAX_GAP:
                self._hold_here()
            else:
                target = self._target()
                # Step from the last goal, but never more than one step ahead of where each
                # motor actually is: lost writes cannot pile up into a bigger jump.
                step = {}
                for m in self.goal:
                    s = self.goal[m] + max(-self.max_step, min(self.max_step, target[m] - self.goal[m]))
                    step[m] = max(self.present[m] - self.max_step, min(self.present[m] + self.max_step, s))
                if step != self.goal:
                    self.bus.send_pose(step)
                    self.goal = sent = step
            self.last_send = self.clock()
        self._status(raw, tracked, captured)
        self._record(captured, raw, verdicts, target, sent, skeleton, depth, distance)

    def _status(self, raw, tracked, captured):
        if self.state == "LIVE":
            parts = []
            for n in self.used:
                v = self.filters[n].value
                parts.append(f"{n[0].upper()}{v - self.zero[n]:+.0f}"
                             if v is not None and self.zero.get(n) is not None else f"{n[0].upper()}--")
            src = "fused" if "fused" in self.source.values() else "world"
            hold = "" if tracked else " (holding)"
            self.status = f"LIVE {' '.join(parts)} deg [{src}]{hold} | S stop, Q exit"
        elif self.state == "WAIT":
            if captured < self.not_before:
                self.status = f"WAIT | starting in {self.not_before - captured:.0f} s: walk into place"
            elif raw is None:
                self.status = "WAIT | right arm not seen: step back, whole right arm in view"
            elif not self.operator:
                self.status = "WAIT | D455 must measure your right shoulder 0.7-2.5 m away"
            elif not tracked:
                missing = [n for n in self.used if raw[n] is None]
                self.status = f"WAIT | {','.join(missing)} not measurable in this pose"
            else:
                self.status = "WAIT | hold your right arm still to start..."
        else:
            self.status = self.note or "STOPPED | press G to resume, Q to exit"
