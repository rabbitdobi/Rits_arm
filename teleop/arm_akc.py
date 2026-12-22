"""Offline AKC variant for D455 logs. No motor interface. See MIRROR_AB.md."""

import math
from collections import deque
from statistics import median
from typing import NamedTuple

JOINTS = ("Right_Shoulder", "Right_Elbow", "Right_Wrist", "Left_Shoulder")


def xyz(p):
    if not p:
        return None
    vals = tuple(p.get(k) for k in ("X_m", "Y_m", "Z_m"))
    if (
        p.get("visible")
        and p.get("valid")
        and all(isinstance(x, (int, float)) and math.isfinite(x) for x in vals)
        and vals[2] > 0
    ):
        return vals


def ray(p, intr):
    """Undo radial/tangential distortion on the aligned color pixel."""
    if not p:
        return None
    u, v = p.get("image_x"), p.get("image_y")
    if not p.get("visible") or not all(
        isinstance(a, (float, int)) and 0 <= a < 1 for a in (u, v)
    ):
        return None
    x0 = (u * intr["width"] - intr["ppx"]) / intr["fx"]
    y0 = (v * intr["height"] - intr["ppy"]) / intr["fy"]
    k1, k2, p1, p2, k3 = intr["coeffs"]
    x, y = x0, y0
    for _ in range(10):
        r = x * x + y * y
        radial = 1 + r * (k1 + r * (k2 + r * k3))
        if not 0.5 < radial < 2:
            return None
        a, b = x * radial, y * radial
        x = (x0 - 2 * p1 * a * b - p2 * (r + 2 * a * a)) / radial
        y = (y0 - 2 * p2 * a * b - p1 * (r + 2 * b * b)) / radial
    return x, y, 1.0


def intersections(direction, center, length):
    """Metric ray/sphere intersection; never fabricate an unreachable projected point."""
    a = sum(x * x for x in direction)
    b = sum(x * y for x, y in zip(direction, center))
    d = b * b - a * (sum(x * x for x in center) - length**2)
    if d < -1e-10:
        return []
    root = math.sqrt(max(0, d))
    return [
        tuple(z * x for x in direction)
        for z in sorted({(b - root) / a, (b + root) / a})
        if z > 0
    ]


def flex(s, e, w):
    u = math.dist(s, e)
    f = math.dist(w, e)
    if min(u, f) < 0.08:
        return None
    cos = (math.dist(s, w) ** 2 - u * u - f * f) / (2 * u * f)
    return math.degrees(math.acos(max(-1, min(1, cos))))


class Estimate(NamedTuple):
    angle: float
    shoulder: tuple
    elbow: tuple
    score: float


class AKC:
    def __init__(self, intrinsics):
        self.intr = intrinsics
        self.samples = deque(maxlen=90)
        self.widths = deque(maxlen=90)
        self.last = None

    def observe(self, t, points):
        """Use clear raw readings only, without recursion through reconstructed data."""
        s, e, w, l = (xyz(points.get(k, {})) for k in JOINTS)
        if None in (s, e, w):
            return
        u, f = math.dist(s, e), math.dist(e, w)
        if not (0.15 <= u <= 0.47 and 0.13 <= f <= 0.42):
            return
        self.samples.append((u, f))
        if l and 0.18 <= math.dist(s, l) <= 0.65:
            self.widths.append(math.dist(s, l))
        self.last = (t, s, e, w)

    def predict(self, t, points, pose_angle):
        if (
            self.last is None
            or len(self.samples) < 20
            or pose_angle is None
            or not math.isfinite(pose_angle)
        ):
            return None
        old, s0, e0, w0 = self.last
        dt = t - old
        if not 0 < dt <= 0.35:
            return None
        sp, ep, wp, lp = (points.get(k, {}) for k in JOINTS)
        sr, er = ray(sp, self.intr), ray(ep, self.intr)
        w, l = xyz(wp), xyz(lp)
        if not sr or not er or not w or math.dist(w, w0) > 0.06 + 1.8 * dt:
            return None
        u, f = map(median, zip(*self.samples))
        # Surface lengths drift with viewing angle. Bias the reference toward
        # the last visible arm without letting one frame define the full scale.
        u = 0.25 * u + 0.75 * math.dist(s0, e0)
        f = 0.25 * f + 0.75 * math.dist(e0, w0)
        width = median(self.widths) if len(self.widths) >= 20 else None
        choices = []

        def options(direction, center, length, previous_z, cap):
            # Include the temporal prior itself, then shrink uncertain roots
            # towards that prior rather than snapping between mirror solutions.
            yield tuple(v * previous_z for v in direction)
            for root in intersections(direction, center, length):
                dz = root[2] - previous_z
                if abs(dz) <= cap:
                    yield tuple(v * (previous_z + 0.5 * dz) for v in direction)

        for e in options(er, w, f, e0[2], 0.04 + 0.7 * dt):
            for s in options(sr, e, u, s0[2], 0.03 + 0.3 * dt):
                angle = flex(s, e, w)
                if angle is None or angle > 150:
                    continue
                ds, de = math.dist(s, s0), math.dist(e, e0)
                if ds > 0.06 + 0.50 * dt or de > 0.08 + 1.4 * dt:
                    continue
                width_error = abs(math.dist(s, l) - width) if l and width else 0
                residual = abs(math.dist(s, e) - u) + abs(math.dist(e, w) - f)
                if residual > 0.12:
                    continue
                score = (
                    abs(s[2] - s0[2])
                    + abs(e[2] - e0[2])
                    + 0.5 * width_error
                    + 1.5 * residual
                    + 0.002 * abs(angle - pose_angle)
                )
                choices.append(Estimate(angle, s, e, score))
        choices.sort(key=lambda c: c.score)
        if not choices:
            return None
        best = choices[0]
        if abs(best.angle - pose_angle) > 25:
            return None
        if any(
            c.score - best.score < 0.025 and abs(c.angle - best.angle) > 12
            for c in choices[1:]
        ):
            return None
        return best
