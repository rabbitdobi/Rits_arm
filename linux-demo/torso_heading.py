"""Estimate torso yaw in the same horizontal plane as arm_heading."""

import math


def pair_yaw(points, joint, min_span):
    """Right-to-left transverse axis, positive toward camera +x when facing -z."""
    pair = []
    for side in ("Right", "Left"):
        p = (points or {}).get(side + "_" + joint) or {}
        vals = (p.get("x"), p.get("z"), p.get("visibility"))
        if not all(isinstance(v, (int, float)) and math.isfinite(v) for v in vals):
            return None
        if vals[2] < 0.6:
            return None
        pair.append(vals)
    (rx, rz, _), (lx, lz, _) = pair
    dx, dz = lx - rx, lz - rz
    if dx <= 0 or not min_span <= math.hypot(dx, dz) <= 0.65:
        return None
    return math.degrees(math.atan2(dz, dx))


def torso_yaw(points):
    """Reject ambiguous side/back views and inconsistent transverse axes."""
    shoulder = pair_yaw(points, "Shoulder", 0.16)
    hip = pair_yaw(points, "Hip", 0.09)
    if shoulder is None or hip is None or abs(shoulder - hip) > 35:
        return None
    return (shoulder + hip) / 2


class TorsoTracker:
    """Smooth the torso only. Never substitute a stale observation for missing axes."""

    def __init__(self):
        self.last = None
        self.time = None

    def update(self, points, now):
        value = torso_yaw(points)
        if value is None:
            return None
        if self.time is not None and 0 < now - self.time <= 0.2:
            value = self.last + (1 - math.exp(-(now - self.time) / 0.075)) * (
                value - self.last
            )
        self.time = now
        self.last = value
        return value
