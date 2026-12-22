"""Offline right-elbow reconstruction in D455 camera coordinates (metres).

Only measured observations can change the reference pose or length history.
This module has no controller or hardware outputs.
"""
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "mediapipe" / "VincentMediapipe"))
from arm_mirror import overlapped
from elbow_presence import JOINTS, angle, flexion, xyz
from mirror_depth_quality import BoneQuality


def delta(a, b):
    return tuple(x - y for x, y in zip(a, b))


def offset(origin, vector, scale):
    return tuple(x + scale * y for x, y in zip(origin, vector))


def dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def circle_point(s, w, upper, fore, previous):
    """Pick the point on the two-sphere intersection nearest a translated elbow.

    The shoulder and wrist alone cannot resolve swivel. Project the previous
    elbow relative to the new shoulder onto the plane. Reject undefined directions
    and flat triangles.
    """
    reach = math.dist(s, w)
    if not abs(upper - fore) < reach < upper + fore:
        return None
    axis = tuple(x / reach for x in delta(w, s))
    along = (upper**2 - fore**2 + reach**2) / (2 * reach)
    radius2 = upper**2 - along**2
    radial = offset(previous, axis, -dot(previous, axis))
    norm = math.sqrt(dot(radial, radial))
    if radius2 <= 0 or norm < .025:
        return None
    return offset(offset(s, axis, along), radial, math.sqrt(radius2) / norm)


def measured(points):
    return tuple(xyz(p) if p.get("visible") else None
                 for p in (points.get(k) or {} for k in JOINTS))


class ElbowGeometry:
    def __init__(self):
        self.quality = BoneQuality()
        self.anchor = self.last_ms = None

    def update(self, ms, points):
        if not isinstance(ms, (int, float)) or not math.isfinite(ms):
            raise ValueError("invalid camera timestamp")
        if self.last_ms is not None and (ms <= self.last_ms or ms - self.last_ms > 350):
            self.quality = BoneQuality()
            self.anchor = self.last_ms = None
            return {"reason": "clock_gap"}
        self.last_ms = ms
        s, e, w = measured(points)
        if not s or not w or not .7 <= s[2] <= 2.5:
            self.anchor = None
            return {"reason": "endpoints"}
        if e and "elbow" not in overlapped(points):
            status = self.quality.inspect(points, learn=True)
            self.anchor = None
            if status != "ok":
                return {"reason": status}
            old = angle((s, e, w))
            if old is None or not 20 <= old <= 145:
                return {"reason": "ambiguous_pose"}
            self.anchor = ms, s, e, w, old
            return {"reason": "measured"}

        if self.anchor is None:
            return {"reason": "no_anchor"}
        then, s0, e0, w0, old = self.anchor
        age = (ms - then) / 1000
        if not 0 < age <= .35:
            return {"reason": "expired"}
        if math.dist(s0, s) > .04 + .4 * age or math.dist(w0, w) > .04 + 1.5 * age:
            return {"reason": "motion"}
        upper, fore, reach = math.dist(s0, e0), math.dist(e0, w0), math.dist(s, w)
        rigid = flexion(upper, fore, reach)
        if rigid is None or not 15 <= rigid <= 150:
            return {"reason": "unreachable"}
        if abs(rigid - old) > min(35, 10 + 160 * age):
            return {"reason": "reach_jump"}
        # Depth samples lie on clothing, so the apparent segment lengths vary.
        # Near extension a small reach error causes a large angle error. Dampen
        # that change and scale both segments equally to fit the new endpoints.
        gain = .5 * math.sin(math.radians(old))**2
        degrees = old + gain * (rigid - old)
        expected = math.sqrt(upper**2 + fore**2 + 2 * upper * fore * math.cos(math.radians(degrees)))
        scale = reach / expected
        if abs(scale - 1) > .08:
            return {"reason": "length_change"}
        # Between a stationary elbow and an elbow moving with the shoulder.
        midpoint = offset(s0, delta(s, s0), .5)
        elbow = circle_point(s, w, upper * scale, fore * scale, delta(e0, midpoint))
        if elbow is None or math.dist(elbow, e0) > .035 + age:
            return {"reason": "ambiguous_swivel"}
        return dict(reason="candidate", xyz_m=elbow, degrees=degrees, age_ms=ms - then,
                    rigid_deg=rigid, anchor_xyz=e0, anchor_deg=old, scale=scale)
