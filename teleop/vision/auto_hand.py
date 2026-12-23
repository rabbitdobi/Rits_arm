"""Hand calibration without keys, for an operator standing 1.5 m from the keyboard.

Fingers: they follow at once, with the usual open and fist references of the recorded runs
(START_OPEN, START_FIST). Each finger changes to the operator's own references once it has moved
through a clear range: the 95th and 5th percentiles of the last 20 s. Until 2026-12-23 nothing
moved before all five had done so, 43 s in the 18:05 run. Later the range follows slowly, both
ways, whenever the last 20 s show the hand open and closed; frames with a misjudged palm do not
count. (Until 2026-12-23 it only widened: one second of bad frames left the hand opening to 60%
for the rest of the run.) Pressing O or F still works and then takes over from the automatic range.

Wrist: palm_angle.py by default (relative to the elbow, checked with depth). The older way, kept for
comparison (--camera-wrist): the palm's rotation about the forearm (elbow -> wrist from the pose model), measured
from "palm facing the camera": 0 deg palm to camera, about 90 deg palm sideways, 180 deg back
of the hand to the camera. No neutral key is needed and raising or swinging the arm does not
count as rotation. Only with the forearm pointing at the camera is there no reference; the
wrist then holds. (A first version measured from "thumb up"; on the 2026-12-21 18:32 run three
frames with a raised forearm and the palm to the camera read -63/-30/-82 deg that way and
-6/15/9 deg this way.)
"""
from collections import deque
import math

import numpy as np

from palm_angle import SERVO_ZERO_DEG, metric_arm, palm_plane

WINDOW_MS = 20000
MIN_SPAN = 0.3          # feature units (finger reach / palm length); open-fist was ~0.9 on 2026-12-21
MIN_SAMPLES = 30
# Medians of 17 runs with the hand clearly opened and closed, 2026-12-21 to 23 (thumb to pinky).
START_OPEN = (1.32, 1.84, 1.95, 1.84, 1.62)
START_FIST = (0.47, 0.82, 0.81, 0.68, 0.64)
OWN_RANGE = 0.6         # an operator's own range counts from this part of the usual one: less is a half-closed hand
LEARN_MS = 15000        # after the first range, keep widening freely for this long
FOLLOW_MS = 15000       # later, time constant towards the range of the last 20 s
BOTH_POSES = 0.7        # ... which must be at least this part of the range learnt at the start
GLIDE_MS = 1000         # a changed range comes in this slowly: at once, a still finger moved by a third
MARGIN = 0.07           # this part of the range at each end already counts as open or fist
TO_CAMERA = np.array([0.0, 0.0, -1.0])  # MediaPipe world axes: +z points away from the camera


class AutoFingerRange:
    def __init__(self):
        self.history = deque()
        self.open, self.fist = np.array(START_OPEN), np.array(START_FIST)
        self.used = self.open, self.fist       # follows open and fist smoothly
        self.span = self.open - self.fist
        self.own = np.zeros(5, dtype=bool)     # fingers that use the operator's own range
        self.since = np.zeros(5)               # ... and since when
        self.last_t = None
        self.given = None                  # (open, fist) as handed to the controller, with the margin
        self.manual = False
        self.status = "open and close your hand a few times"

    def new_operator(self, unified):
        """R: forget the last person's hand and start from the usual range again."""
        self.__init__()
        unified.reset()

    def update(self, unified, targets, t):
        """Learn the range from targets['fingers']['features']; write it into unified.calibration."""
        if self.manual:
            return
        current = unified.calibration
        if self.given is not None and (set(current) != {"open", "fist"}
                                       or not np.array_equal(current["open"], self.given[0])
                                       or not np.array_equal(current["fist"], self.given[1])):
            self.manual = True  # O or F was pressed: leave the keys in charge
            self.status = "manual O/F calibration"
            return
        fingers = targets.get("fingers") or {}
        features = fingers.get("features") if fingers.get("palm_ok", True) else None
        if features is None or len(features) != 5 or not all(math.isfinite(v) for v in features):
            return
        self.history.append((t, np.array(features, dtype=float)))
        while self.history and t - self.history[0][0] > WINDOW_MS:
            self.history.popleft()
        if len(self.history) >= MIN_SAMPLES:
            self._learn(t)
        glide = 0.0 if self.last_t is None else 1 - math.exp(-min(500.0, max(0.0, t - self.last_t)) / GLIDE_MS)
        self.used = tuple(u + glide * (v - u) for u, v in zip(self.used, (self.open, self.fist)))
        self.last_t = t
        edge = MARGIN * (self.used[0] - self.used[1])
        self.given = self.used[0] - edge, self.used[1] + edge
        unified.calibration = {"open": self.given[0], "fist": self.given[1]}
        names = ("thumb", "index", "middle", "ring", "pinky")
        missing = [n for n, own in zip(names, self.own) if not own]
        self.status = ("fingers calibrated automatically" if not missing else
                       "open and close your hand a few times (" + ", ".join(missing) + ")")

    def _learn(self, t):
        samples = np.array([f for _, f in self.history])
        hi, lo = np.percentile(samples, 95, axis=0), np.percentile(samples, 5, axis=0)
        first = ~self.own & (hi - lo >= np.maximum(MIN_SPAN, OWN_RANGE * self.span))
        widen = self.own & (t - self.since < LEARN_MS)
        # Per finger: a hand held open or closed for long shows no range and changes nothing.
        step = 1 - math.exp(-min(500.0, max(0.0, t - (t if self.last_t is None else self.last_t))) / FOLLOW_MS)
        # Not of the present range: once stretched, that would never be reached again.
        both = hi - lo >= np.maximum(MIN_SPAN, BOTH_POSES * np.minimum(self.span, self.open - self.fist))
        follow = self.own & ~widen & both
        self.open = np.select([first, widen, follow], [hi, np.maximum(self.open, hi),
                                                       self.open + step * (hi - self.open)], self.open)
        self.fist = np.select([first, widen, follow], [lo, np.minimum(self.fist, lo),
                                                       self.fist + step * (lo - self.fist)], self.fist)
        self.span = np.where(first | widen, self.open - self.fist, self.span)
        self.since = np.where(first, t, self.since)
        self.own = self.own | first


def _vec(p):
    return np.array([p["x"], p["y"], p["z"]], dtype=float)


def forearm_twist(hand_world, arm_world, min_visibility=0.5):
    """(angle_rad, reason): palm rotation about the forearm, 0 = palm to camera; None if unknown."""
    if hand_world is None or len(hand_world) != 21:
        return None, "hand_unavailable"
    if not arm_world or "Right_Elbow" not in arm_world or "Right_Wrist" not in arm_world:
        return None, "elbow_not_seen"
    elbow, wrist = arm_world["Right_Elbow"], arm_world["Right_Wrist"]
    if min(elbow.get("visibility", 0), wrist.get("visibility", 0)) < min_visibility:
        return None, "elbow_not_seen"
    axis = _vec(wrist) - _vec(elbow)
    if np.linalg.norm(axis) < 0.08:
        return None, "forearm_too_short"
    axis /= np.linalg.norm(axis)
    p = np.array([[q.x, q.y, q.z] for q in hand_world], dtype=float)
    normal = np.cross(p[5] - p[0], p[17] - p[0])  # out of the palm for a right hand
    ref = TO_CAMERA - np.dot(TO_CAMERA, axis) * axis
    normal = normal - np.dot(normal, axis) * axis
    if np.linalg.norm(ref) < 0.4:
        return None, "forearm_at_camera"
    if np.linalg.norm(normal) < 1e-6:
        return None, "palm_edge_on"
    ref /= np.linalg.norm(ref)
    normal /= np.linalg.norm(normal)
    return math.atan2(np.dot(axis, np.cross(ref, normal)), np.dot(ref, normal)), "forearm_twist"


def apply(auto, unified, targets, hand_world, arm_world, t, palm=None, pixels=None, depth=None, arm=None):
    """Update finger calibration and replace the wrist estimate in `targets` in place.

    palm: a PalmAngle, or None for the camera-based angle. pixels: the 21 hand points in the depth
    image; depth: (raw image, metres per unit, (fx, fy, ppx, ppy)); arm: the depth-tracked arm
    points. twist_rad is 0 at the robot's palm stop and 180 deg at its back stop.
    """
    auto.update(unified, targets, t)
    wrist = targets.setdefault("wrist", {})
    if palm is None:
        angle, reason = forearm_twist(hand_world, arm_world)
        method = "forearm_axis"
    else:
        plane = palm_plane(*depth, pixels) if depth is not None and pixels is not None else None
        points = None if hand_world is None else [(q.x, q.y, q.z) for q in hand_world]
        degrees, reason, details = palm.update(points, arm_world, t / 1000, plane, metric_arm(arm))
        angle = None if degrees is None else math.radians(degrees - SERVO_ZERO_DEG)
        method = "elbow_plane"
        wrist.update(depth_used=plane is not None, **details)
    wrist.update(valid=angle is not None, reason=reason, twist_rad=angle,
                 method=method, servo_preview_deg=None, clamped=False)
    if hand_world is not None and len(hand_world) == 21:  # logged for offline checks of the wrist
        if pixels is not None:
            targets["hand_px"] = [[round(float(x), 1), round(float(y), 1)] for x, y in pixels]
        targets["hand_world"] = [[round(q.x, 4), round(q.y, 4), round(q.z, 4)] for q in hand_world]
    fingers = targets.get("fingers") or {}
    if not fingers.get("valid"):
        targets["message"] = auto.status
