"""Mirror the operator's right-arm joint angles onto the four XM430 joints.

The D455 + MediaPipe Pose tracker gives 3D shoulder, elbow and wrist points;
the hand tracker gives the palm. From them we compute four human angles:

  base      shoulder yaw: left/right swing of the shoulder->wrist line
  shoulder  upper-arm elevation above horizontal
  elbow     elbow flexion (0 = straight)
  wrist     wrist pitch: palm bent up (+) or down (-) relative to the forearm

Pressing G records the human angles and the robot encoder positions at that
moment. After that each joint moves by sign * gain * (human change), limited
to +-range around the G pose and to a maximum speed. No teaching is needed.
"""

import math

COUNTS_PER_DEG = 4096 / 360
INTERVAL = 0.10
MAX_GAP = 0.35          # seconds of camera/processing gap that pauses the arm
HOLD_INVALID = 0.35     # seconds tracking may drop before the arm pauses
MAX_JUMP_DEG = 35.0     # angle change between two tracked frames treated as a glitch
DEADBAND_DEG = 1.5
SMOOTHING = 0.35        # exponential smoothing weight for new angle samples
MIN_YAW_REACH_M = 0.08  # horizontal reach below which yaw is undefined (arm hanging down)
NAMES = ("base", "shoulder", "elbow", "wrist")
COUNTDOWN = 5.0         # seconds after G before engaging, so one person can walk into place
ENGAGE_WINDOW = 10.0    # after the countdown, how long to wait for a steady arm


def _vec(point):
    if not point or not point.get("valid"):
        return None
    values = [point.get(k) for k in ("X_m", "Y_m", "Z_m")]
    if not all(isinstance(v, (int, float)) and math.isfinite(v) for v in values):
        return None
    return values


def _sub(a, b):
    return [x - y for x, y in zip(a, b)]


def _dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def _norm(a):
    return math.sqrt(_dot(a, a))


def _angle(a, b):
    cosine = _dot(a, b) / (_norm(a) * _norm(b))
    return math.degrees(math.acos(max(-1.0, min(1.0, cosine))))


def human_angles(frame, raw=False):
    """Return {joint name: degrees or None}, or None if the right arm is unusable.

    Camera frame: X right in the (unmirrored) image, Y down, Z away from the D455.
    raw=True reads the unfiltered measurements (used to catch tracking jumps).
    """
    arm = frame.get("human_arm") or {}
    view = arm if raw else (arm.get("stabilized") or arm)
    if not (view.get("arms", {}).get("Right", {}).get("valid")):
        return None
    points = view.get("points", {})
    s, e, w = (_vec(points.get(f"Right_{j}")) for j in ("Shoulder", "Elbow", "Wrist"))
    if s is None or e is None or w is None:
        return None
    upper, fore, reach = _sub(e, s), _sub(w, e), _sub(w, s)
    if min(_norm(upper), _norm(fore)) < 0.05:
        return None
    horizontal = math.hypot(reach[0], reach[2])
    yaw = math.degrees(math.atan2(reach[0], -reach[2])) if horizontal >= MIN_YAW_REACH_M else None
    pitch = math.degrees(math.atan2(-upper[1], math.hypot(upper[0], upper[2])))
    elbow = 180.0 - _angle(_sub(s, e), _sub(w, e))
    wrist = None
    palm = _vec(frame.get("depth", {}).get("points", {}).get("Palm"))
    if palm is not None:
        hand = _sub(palm, w)
        if 0.03 <= _norm(hand) <= 0.25:
            unit = [x / _norm(fore) for x in fore]

            def across(v):
                return _sub(v, [x * _dot(v, unit) for x in unit])
            # Measure the bend in the arm's own plane (the robot's shoulder, elbow and wrist
            # pitch share one plane), toward the upper-arm side. Sideways bending is ignored.
            ref = across([-x / _norm(upper) for x in upper])
            if _norm(ref) < 0.3:  # nearly straight arm: use camera "up" instead
                ref = across([0.0, -1.0, 0.0])
            if _norm(ref) >= 0.3:
                ref = [x / _norm(ref) for x in ref]
                wrist = math.degrees(math.atan2(_dot(hand, ref), _dot(hand, unit)))
    return dict(base=yaw, shoulder=pitch, elbow=elbow, wrist=wrist)


def wrap(delta):
    return (delta + 180.0) % 360.0 - 180.0


class MirrorControl:
    """Called by the vision loop once per frame; owns all arm writes while live."""

    def __init__(self, bus, limits, joints=(1, 2, 3, 4), signs=(1, 1, 1, 1),
                 gains=(1, 1, 1, 1), range_deg=30.0, speed_deg=20.0, set_speed=None,
                 clock=None, goal=None, countdown=0.0, auto_start=False):
        import time
        self.clock = clock or time.perf_counter
        self.bus, self.limits = bus, limits
        self.joints = set(joints)
        self.signs = dict(zip((1, 2, 3, 4), signs))
        self.gains = dict(zip((1, 2, 3, 4), gains))
        self.range = round(range_deg * COUNTS_PER_DEG)
        self.max_step = max(1, round(speed_deg * INTERVAL * COUNTS_PER_DEG))
        self.tolerance = self.max_step + 30
        self.set_speed = set_speed
        self.active = False
        self.goal = dict(goal) if goal is not None else None  # torque already on if given
        self.anchor = self.zero = None
        self.countdown, self.armed_at = countdown, None
        # Auto-start: arm the countdown from the first frame and wait as long as it takes for
        # a steady, tracked arm. Only the very first engagement; later ones need G.
        self.auto_start = auto_start
        self.smoothed, self.fresh = {}, set()
        self.history = []
        self.last_frame = self.last_send = self.last_valid = self.last_number = None
        self.status = "READY | press G, then stand in place and hold still"

    def pause(self, reason):
        self.active = False
        self.armed_at = None
        self.history.clear()
        self.status = f"PAUSED: {reason} | G to re-engage"

    def _smooth(self, angles):
        self.fresh = {name for name, value in angles.items() if value is not None}
        for name in self.fresh:
            value, old = angles[name], self.smoothed.get(name)
            if old is None or not self.active:
                self.smoothed[name] = value
            else:
                # Accumulate wrapped steps so base yaw stays continuous past +-180.
                step = wrap(value - old) if name == "base" else value - old
                self.smoothed[name] = old + SMOOTHING * step

    def _target(self):
        target = {}
        for motor, name in zip((1, 2, 3, 4), NAMES):
            start = self.anchor[motor]
            if motor not in self.joints or name not in self.fresh or name not in self.zero:
                target[motor] = self.goal[motor]  # hold: disabled, not seen this frame, or no zero from G
                continue
            change = self.smoothed[name] - self.zero[name]
            if abs(change) < DEADBAND_DEG:
                change = 0.0
            value = start + self.signs[motor] * self.gains[motor] * change * COUNTS_PER_DEG
            low, high = self.limits[motor]
            value = max(start - self.range, min(start + self.range, value))
            target[motor] = int(round(max(low, min(high, value))))
        return target

    def _stale(self, captured):
        return self.clock() - captured > MAX_GAP

    def frame(self, frame, key, captured, now):
        if self.auto_start:
            self.auto_start = False
            self.armed_at = self.clock() + self.countdown
        number = frame.get("depth", {}).get("color_frame_number")
        if number is not None and number == self.last_number:
            return  # the same camera frame delivered twice: never counts as new evidence
        self.last_number = number
        gap = self.last_frame is not None and not 0 < captured - self.last_frame <= MAX_GAP
        self.last_frame = captured
        if key in (ord("s"), ord("S")):
            self.pause("operator pause")
            return
        if gap or self._stale(captured):
            self.pause("camera or processing gap")
            return
        angles = human_angles(frame)
        raw = human_angles(frame, raw=True)
        if angles is None or raw is None:
            self.history.clear()  # G needs a fresh run of steady, tracked frames
            if self.active and captured - self.last_valid > HOLD_INVALID:
                self.pause("right arm lost: keep shoulder, elbow, wrist in view")
            elif not self.active:
                self.status = ("Waiting for your whole right arm in view..." if self.armed_at is not None
                               else "PAUSED: right arm not tracked | step back, show the whole arm")
            self.fresh = set()
            return
        if self.active and captured - self.last_valid > HOLD_INVALID:
            self.pause("right arm was lost")
            return
        if self.history:
            previous = self.history[-1][1]
            used = [n for m, n in zip((1, 2, 3, 4), NAMES) if m in self.joints]
            for name in used:  # joints that are not moving cannot cause a stop
                if raw[name] is not None and previous[name] is not None:
                    change = wrap(raw[name] - previous[name]) if name == "base" else raw[name] - previous[name]
                    if abs(change) > MAX_JUMP_DEG:
                        if self.active:
                            self.pause(f"{name} tracking jump")
                        else:  # not moving yet: just restart the steadiness wait
                            self.history.clear()
                            self.status = f"Hold your right arm still ({name} reading jumped)..."
                        return
        self.last_valid = captured
        self.history = (self.history + [(captured, raw)])[-10:]
        self._smooth(angles)

        if key in (ord("g"), ord("G")) and not self.active:
            self.armed_at = self.clock() + self.countdown
        if self.armed_at is not None and not self.active:
            left = self.armed_at - self.clock()
            if left > 0:
                self.status = f"Starting in {left:.0f} s: stand in place, show the whole right arm"
                return
            if -left > ENGAGE_WINDOW and self.anchor is not None:
                self.armed_at = None
                self.status = "PAUSED: arm never held still | press G to try again"
                return
            span = self.history[-1][0] - self.history[0][0]
            used = [n for m, n in zip((1, 2, 3, 4), NAMES) if m in self.joints]
            steady = len(self.history) >= 6 and span >= .2 and all(
                all(h[n] is not None for _, h in self.history)
                and max(h[n] for _, h in self.history) - min(h[n] for _, h in self.history) < 6
                for n in used if n in ("shoulder", "elbow"))
            if not steady:
                self.status = "Hold your right arm still to start..."
                return
            self.armed_at = None
            positions = self.bus.positions()
            if self.goal is None:
                self.goal = self.bus.enable(positions, self.limits)
                if self.set_speed is not None:
                    self.set_speed()
            else:
                if any(abs(positions[m] - self.goal[m]) > self.tolerance for m in self.goal):
                    self.status = "PAUSED: arm is away from its last goal; check it, then press G"
                    return
                self.goal = dict(positions)
                self.bus.send_pose(self.goal)  # hold where the arm actually is
            self.anchor = dict(self.goal)
            self.smoothed = {k: v for k, v in angles.items() if v is not None}
            self.zero = dict(self.smoothed)  # angles unseen now stay held until the next G
            missing = [n for m, n in zip((1, 2, 3, 4), NAMES) if m in self.joints and n not in self.zero]
            self.active = True
            self.last_send = self.clock()
            self.status = "LIVE | move slowly. S pause, Q exit" + (
                f" | holding {','.join(missing)} (not seen at G)" if missing else "")
            return
        if not self.active or self.clock() - self.last_send < INTERVAL:
            return
        from xm430_arm_demo import require_near
        require_near(self.goal, self.bus.positions(), self.tolerance, "Position tracking failed")
        if self._stale(captured):
            self.pause("processing too slow")
            return
        target = self._target()
        step = {m: self.goal[m] + max(-self.max_step, min(self.max_step, target[m] - self.goal[m]))
                for m in self.goal}
        if step != self.goal:
            self.bus.send_pose(step)
            self.goal = step
        shown = " ".join(f"{n[0].upper()}{self.smoothed[n] - self.zero[n]:+.0f}"
                         if n in self.fresh and n in self.zero else f"{n[0].upper()}--" for n in NAMES)
        self.status = f"LIVE {shown} deg | S pause, Q exit"
        self.last_send = self.clock()
