"""A clear twist of the forearm turns the robot hand between two resting positions.

Copying the operator's palm angle does not work while grasping: in 8 runs without any wish to turn, the
measured angle still wandered by about 50 deg either way, whatever it was measured against, because an arm
that reaches and lifts turns by itself. With the palm seen edge-on, palm and back are also confused at
times, a jump of about 150 deg.

What tells a wish apart: the arm rests and only the forearm turns. So the angle counts from the last moment
the arm moved, and the turn has to pass through the angles between. In those 8 runs (13 minutes) that
answered wrongly once; a made-up turn of 75 deg laid over them at 66 places was seen in 95%.
"""
import math

import numpy as np

TURN_DEG = 50.0          # a turn this far ...
DWELL_S = 0.3            # ... kept this long is a wish
FLIP_DEG = 140.0         # further is palm and back confused, not a forearm
SWING_DEG = 15.0         # the forearm points elsewhere by more than this, or
REACH_M = 0.07           # the wrist is elsewhere by more than this: the arm moves
SETTLE_S = 4.0           # a resting arm drifts; its angle is followed this slowly
LOST_S = 1.0             # nothing seen for this long, or a new angle kept this long without a turn: start anew
GAP_S = 0.25             # a longer gap does not count as keeping the turn
STEADY_DEG = 20.0
NAMES = ("Right_Shoulder", "Right_Elbow", "Right_Wrist")


def wrap(deg):
    return (deg + 180.0) % 360.0 - 180.0


def arm_points(human_arm):
    """(shoulder, elbow, wrist) in metres from depth, else from the body model; None if unknown."""
    from vision.palm_angle import metric_arm
    human_arm = human_arm or {}
    arm = metric_arm(human_arm.get("points"))
    if arm is not None:
        return arm
    world, arm = human_arm.get("world_points") or {}, []
    for name in NAMES:
        p = world.get(name) or {}
        xyz = [p.get(k) for k in "xyz"]
        if not all(isinstance(v, (int, float)) and math.isfinite(v) for v in (*xyz, p.get("visibility"))):
            return None
        if p["visibility"] < 0.5:
            return None
        arm.append(np.array(xyz, dtype=float))
    return arm if np.linalg.norm(arm[2] - arm[1]) > 0.08 else None


class Twist:
    def __init__(self):
        self.reset()

    def reset(self):
        self.rest = self.since = self.t = self.aim = self.place = self.odd = None
        self.between = False       # this turn was seen on its way, between rest and TURN_DEG

    def _start(self, deg, t, aim, place):
        self.rest, self.aim, self.place, self.t = deg, aim, place, t
        self.since = self.odd = None
        self.between = False

    def update(self, deg, t, arm, hold=False):
        """+1 or -1 at the moment a twist is recognised, else 0.

        deg: palm angle about the forearm, None if unknown; hold: something is gripped."""
        if hold or (self.t is not None and t - self.t > LOST_S):
            self.reset()
        if arm is None or hold:
            return 0
        aim, place = (arm[2] - arm[1]) / np.linalg.norm(arm[2] - arm[1]), arm[2]
        moved = self.rest is not None and (float(aim @ self.aim) < math.cos(math.radians(SWING_DEG))
                                           or np.linalg.norm(place - self.place) > REACH_M)
        if moved:                                  # also while the palm is not seen
            self.reset()
        if deg is None:
            return 0
        if self.rest is None:
            self._start(deg, t, aim, place)
            return 0
        dt, self.t = t - self.t, t
        if dt > GAP_S:                             # the way there may have been missed
            self.since, self.between = None, False
        turned = wrap(deg - self.rest)
        size, sign = abs(turned), 1 if turned > 0 else -1
        if size <= TURN_DEG:
            self.since = self.odd = None
            self.between = sign if size > 0.2 * TURN_DEG else False
            part = 1 - math.exp(-min(max(dt, 0.0), 0.3) / SETTLE_S)
            self.rest = wrap(self.rest + part * turned)
            aim = self.aim + part * (aim - self.aim)
            self.aim, self.place = aim / np.linalg.norm(aim), self.place + part * (place - self.place)
            return 0
        # Beyond a turn. Unexplained but steady (a flip, or the way there was not seen): the new rest.
        if self.odd is None or abs(wrap(deg - self.odd[1])) > STEADY_DEG:
            self.odd = (t, deg)
        if size >= FLIP_DEG or self.between != sign:
            self.since, self.between = None, False
            if t - self.odd[0] >= LOST_S:
                self._start(deg, t, aim, place)
            return 0
        if self.since is None:
            self.since = t
        if t - self.since < DWELL_S:
            return 0
        self._start(deg, t, aim, place)
        return sign
