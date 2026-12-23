"""Hand calibration without keys, for an operator standing 1.5 m from the keyboard.

Fingers: the open and fist references are learnt from what the operator shows. Open and
close the hand a few times; once every finger has moved through a clear range, the 95th and
5th percentiles of the last 20 s become "open" and "fist", and the range only widens after
that. Pressing O or F still works and then takes over from the automatic range.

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
TO_CAMERA = np.array([0.0, 0.0, -1.0])  # MediaPipe world axes: +z points away from the camera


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
