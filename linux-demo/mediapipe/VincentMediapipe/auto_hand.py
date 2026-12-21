"""Hand calibration without keys, for an operator standing 1.5 m from the keyboard.

Fingers: the open and fist references are learnt from what the operator shows. Open and
close the hand a few times; once every finger has moved through a clear range, the 95th and
5th percentiles of the last 20 s become "open" and "fist", and the range only widens after
that. Pressing O or F still works and then takes over from the automatic range.

Wrist: the palm's rotation about the forearm (elbow -> wrist from the pose model), measured
from "thumb up" (index knuckle straight above the little-finger knuckle). No neutral key is
needed and raising or swinging the arm does not count as rotation. With the forearm nearly
vertical "up" gives no reference, so the wrist holds.
"""
from collections import deque
import math

import numpy as np

WINDOW_MS = 20000
MIN_SPAN = 0.3          # feature units (finger reach / palm length); open-fist was ~0.9 on 2026-12-21
MIN_SAMPLES = 30
UP = np.array([0.0, -1.0, 0.0])  # MediaPipe world axes: +y points down


class AutoFingerRange:
    def __init__(self):
        self.history = deque()
        self.open = self.fist = None
        self.manual = False
        self.status = "open and close your hand a few times"

    def update(self, unified, targets, t):
        """Learn the range from targets['fingers']['features']; write it into unified.calibration."""
        if self.manual:
            return
        current = unified.calibration
        if self.open is not None and (set(current) != {"open", "fist"}
                                      or not np.array_equal(current["open"], self.open)
                                      or not np.array_equal(current["fist"], self.fist)):
            self.manual = True  # O or F was pressed: leave the keys in charge
            self.status = "manual O/F calibration"
            return
        features = (targets.get("fingers") or {}).get("features")
        if features is None or len(features) != 5 or not all(math.isfinite(v) for v in features):
            return
        self.history.append((t, np.array(features, dtype=float)))
        while self.history and t - self.history[0][0] > WINDOW_MS:
            self.history.popleft()
        if len(self.history) < MIN_SAMPLES:
            return
        samples = np.array([f for _, f in self.history])
        hi, lo = np.percentile(samples, 95, axis=0), np.percentile(samples, 5, axis=0)
        if self.open is None:
            span = hi - lo
            if np.any(span < MIN_SPAN):
                names = ("thumb", "index", "middle", "ring", "pinky")
                missing = [n for n, s in zip(names, span) if s < MIN_SPAN]
                self.status = "open and close your hand a few times (" + ", ".join(missing) + ")"
                return
            self.open, self.fist = hi, lo
        else:
            self.open, self.fist = np.maximum(self.open, hi), np.minimum(self.fist, lo)
        unified.calibration = {"open": self.open.copy(), "fist": self.fist.copy()}
        self.open, self.fist = unified.calibration["open"], unified.calibration["fist"]
        self.status = "fingers calibrated automatically"


def _vec(p):
    return np.array([p["x"], p["y"], p["z"]], dtype=float)


def forearm_twist(hand_world, arm_world, min_visibility=0.5):
    """(angle_rad, reason): palm rotation about the forearm, 0 = thumb up; angle None if unknown."""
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
    side = np.array([hand_world[5].x - hand_world[17].x, hand_world[5].y - hand_world[17].y,
                     hand_world[5].z - hand_world[17].z], dtype=float)  # pinky knuckle -> index knuckle
    up = UP - np.dot(UP, axis) * axis
    side = side - np.dot(side, axis) * axis
    if np.linalg.norm(up) < 0.4:
        return None, "forearm_vertical"
    if np.linalg.norm(side) < 1e-4:
        return None, "palm_edge_on"
    up /= np.linalg.norm(up)
    side /= np.linalg.norm(side)
    return math.atan2(np.dot(axis, np.cross(up, side)), np.dot(up, side)), "forearm_twist"


def apply(auto, unified, targets, hand_world, arm_world, t):
    """Update finger calibration and replace the wrist estimate in `targets` in place."""
    auto.update(unified, targets, t)
    angle, reason = forearm_twist(hand_world, arm_world)
    wrist = targets.setdefault("wrist", {})
    wrist.update(valid=angle is not None, reason=reason, twist_rad=angle,
                 method="forearm_axis", servo_preview_deg=None, clamped=False)
    if hand_world is not None and len(hand_world) == 21:  # logged for offline checks of the wrist
        targets["hand_world"] = [[round(q.x, 4), round(q.y, 4), round(q.z, 4)] for q in hand_world]
    fingers = targets.get("fingers") or {}
    if not fingers.get("valid"):
        targets["message"] = auto.status
