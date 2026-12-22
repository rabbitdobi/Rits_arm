"""Short, measurement-supported elbow recovery. Never advance the tracking clock."""

import math
from statistics import median


def endpoint_distance(points):
    ends = []
    for name in ("Right_Shoulder", "Right_Wrist"):
        point = points.get(name) or {}
        xyz = tuple(point.get(k) for k in ("X_m", "Y_m", "Z_m"))
        if not point.get("valid") or not all(
            isinstance(x, (float, int)) and math.isfinite(x) for x in xyz
        ):
            return None
        ends.append(xyz)
    return math.dist(*ends)


def reach_angle(history, points):
    """Elbow flexion from current shoulder-wrist distance and prior segment lengths."""
    reach = endpoint_distance(points)
    if len(history) < 20 or reach is None:
        return None
    upper, fore = map(median, zip(*history))
    if not abs(upper - fore) < reach <= upper + fore:
        return None
    cosine = (reach**2 - upper**2 - fore**2) / (2 * upper * fore)
    return math.degrees(math.acos(max(-1, min(1, cosine))))


class ElbowRecovery:
    """Predictions cannot seed further predictions. Require two consistent observations."""

    def __init__(self):
        self.anchor = self.pending = None
        self.rate = 0.0
        self.distance = None

    def near_extension(self, points, mapped, raw, filtered):
        # Surface depth may place the elbow too far along an extended arm.
        # Do not invert an impossible triangle. Check collinearity and endpoint
        # continuity against the last accepted measurement instead.
        distance = endpoint_distance(points)
        if (
            self.anchor is None
            or self.distance is None
            or distance is None
            or abs(distance - self.distance) > 0.03
            or self.anchor[1] > 20
            or max(mapped, raw, filtered) > 25
            or abs(raw - filtered) > 6
            or abs(mapped - raw) > 12
        ):
            return None
        return median((mapped, raw, filtered))

    def observe(self, t, value, points):
        self.distance = endpoint_distance(points)
        self.rate = 0.0
        if self.anchor is not None:
            last, angle = self.anchor
            if 0 < t - last <= 0.1:
                self.rate = max(-90.0, min(90.0, (value - angle) / (t - last)))
        self.anchor = t, value
        self.pending = None

    def estimate(self, t, measured, reach, mapped):
        prev, self.pending = self.pending, None
        if self.anchor is None:
            return None
        last, angle = self.anchor
        age = t - last
        if not 0 < age <= 0.30 or mapped is None or not math.isfinite(mapped):
            return None
        if measured is not None:
            value = measured
        elif reach is not None and 15 <= reach <= 145 and abs(reach - mapped) <= 12:
            value = (reach + mapped) / 2
        else:
            return None
        expected = angle + self.rate * min(0.12, age)
        if not (
            0 <= value <= 150
            and abs(value - expected) <= 12
            and abs(value - angle) <= 15
        ):
            return None
        self.pending = t, value
        if prev is None or not 0 < t - prev[0] <= 0.1 or abs(value - prev[1]) > 8:
            return None
        return 0.75 * value + 0.25 * expected
