"""Forearm rotation (palm direction) from the hand model, the D455 depth and the elbow's plane.

The angle is measured from the elbow's hinge, so swinging the arm does not change it. Shoulder,
elbow and wrist come from D455 depth: the body model's elbow plane was 30-60 deg off on
2026-12-23. Palm to the camera read about -55 deg there and the back of the hand about +130, the
whole reach of a forearm; the far side of the circle is never used.

One picture leaves several readings: the tilt may be mirrored in depth, and palm and back may be
confused when the hand is seen edge-on. A plane fitted to the depth on the palm
gives the tilt. All readings feed a probability over the circle, which moves on when evidence
builds up. Choosing one reading per frame, close to the last one, locked on to a wrong one for
8 s on the 14:27 run.
"""
import math

import numpy as np

PALM = (0, 1, 5, 9, 13, 17)
FLIP = np.array([-1.0, -1.0, 1.0])   # normal of the same picture with the depth order reversed
MIN_PIXELS = 25
HINGE_SECONDS = 0.5                  # the elbow plane moves slowly; its points are noisy
HINGE_KEEP_SECONDS = 5.0
FORGET_SECONDS = 1.0
MIDDLE_DEG, REACH_DEG = 40.0, 100.0  # middle of a forearm's reach, and how far it goes each way
SERVO_ZERO_DEG = -50.0               # this angle is the robot wrist's palm stop
BIN = 5.0
GRID = np.arange(-180.0, 180.0, BIN)


def _unit(a):
    return a / max(float(np.linalg.norm(a)), 1e-9)


def _wrap(deg):
    return (deg + 180.0) % 360.0 - 180.0


def _bump(center, sigma):
    return np.exp(-0.5 * (_wrap(GRID - center) / sigma) ** 2)


def _about(axis, ref, normal):
    """Signed angle in degrees from ref to normal about axis; None along the axis."""
    ref, normal = ref - ref @ axis * axis, normal - normal @ axis * axis
    if np.linalg.norm(ref) < 0.15 or np.linalg.norm(normal) < 0.15:
        return None
    return math.degrees(math.atan2(axis @ np.cross(ref, normal), ref @ normal))


def palm_plane(depth, scale, intrinsics, points):
    """Unit normal towards the camera of the depth surface inside the palm, or None.

    points: 21 (x, y) pixels in the depth image; intrinsics: fx, fy, ppx, ppy of that image.
    """
    if depth is None or intrinsics is None:
        return None
    import cv2
    palm = np.asarray(points, dtype=float)[list(PALM)]
    if not np.all(np.isfinite(palm)):
        return None
    height, width = depth.shape[:2]
    x0, y0 = np.maximum(np.floor(palm.min(axis=0)).astype(int), 0)
    x1, y1 = np.minimum(np.ceil(palm.max(axis=0)).astype(int) + 1, (width, height))
    if x1 - x0 < 3 or y1 - y0 < 3 or (x1 - x0) * (y1 - y0) > 90000:
        return None
    mask = np.zeros((y1 - y0, x1 - x0), np.uint8)
    cv2.fillConvexPoly(mask, cv2.convexHull(np.round(palm - (x0, y0)).astype(np.int32)), 1)
    ys, xs = np.nonzero(mask)
    if len(xs) > 600:
        ys, xs = ys[::len(xs) // 300], xs[::len(xs) // 300]
    z = depth[ys + y0, xs + x0] * float(scale)
    good = z > 0.3
    if good.sum() < MIN_PIXELS:
        return None
    good &= np.abs(z - np.median(z[good])) < 0.08
    if good.sum() < max(MIN_PIXELS, 0.7 * len(z)):
        return None
    z = z[good]
    fx, fy, ppx, ppy = intrinsics
    p = np.column_stack(((xs[good] + x0 - ppx) * z / fx, (ys[good] + y0 - ppy) * z / fy, z))
    p -= np.median(p, axis=0)
    for _ in range(3):
        a = np.column_stack((p[:, :2], np.ones(len(p))))
        try:
            slope = np.linalg.lstsq(a, p[:, 2], rcond=None)[0]
        except np.linalg.LinAlgError:
            return None
        rest = np.abs(p[:, 2] - a @ slope)
        spread = float(np.sqrt(np.mean(rest ** 2)))
        keep = rest <= max(0.006, 2 * spread)
        if keep.sum() < MIN_PIXELS:
            return None
        if keep.all():
            break
        p = p[keep]
    if spread > 0.012:
        return None
    return _unit(np.array([slope[0], slope[1], -1.0]))


def metric_arm(points):
    """(shoulder, elbow, wrist) in camera metres from the depth-tracked points, or None."""
    out = []
    for name in ("Right_Shoulder", "Right_Elbow", "Right_Wrist"):
        p = (points or {}).get(name) or {}
        xyz = [p.get(k) for k in ("X_m", "Y_m", "Z_m")]
        if not p.get("valid") or not all(isinstance(v, (int, float)) and math.isfinite(v) for v in xyz):
            return None
        out.append(np.array(xyz, dtype=float))
    s, e, w = out
    if not (0.12 < np.linalg.norm(e - s) < 0.5 and 0.12 < np.linalg.norm(w - e) < 0.45):
        return None
    return out


class PalmAngle:
    def __init__(self):
        self.hinge = self.hinge_t = self.belief = self.last_t = None
        reach = np.maximum(0.0, np.abs(_wrap(GRID - MIDDLE_DEG)) - REACH_DEG)
        self.reach = np.exp(-0.5 * (reach / 25.0) ** 2) + 1e-3

    def _track_hinge(self, upper, fore, t):
        """Palm direction at zero rotation: the elbow's hinge, kept while the arm is straight."""
        cross = np.cross(fore, upper)
        bend = float(np.linalg.norm(cross))
        if self.hinge is None or t - self.hinge_t > HINGE_KEEP_SECONDS:
            self.hinge = _unit(cross) if bend >= 0.4 else None
            self.hinge_t = t
        elif bend > 0.3:
            step = 1 - math.exp(-max(0.0, min(0.5, t - self.hinge_t)) / HINGE_SECONDS)
            self.hinge = _unit(self.hinge + step * min(1.0, (bend - 0.3) / 0.4) * (_unit(cross) - self.hinge))
            self.hinge_t = t

    def update(self, hand_world, arm_world, t, plane=None, arm=None, min_visibility=0.5):
        """(degrees, reason, details). t in seconds; plane from palm_plane(), arm from metric_arm()."""
        if hand_world is None or len(hand_world) != 21:
            return None, "hand_unavailable", {}
        if arm is not None:
            fore = _unit(arm[2] - arm[1])
            self._track_hinge(_unit(arm[1] - arm[0]), fore, t)
        else:
            names = ("Right_Elbow", "Right_Wrist")
            if not arm_world or any(n not in arm_world or arm_world[n].get("visibility", 0) < min_visibility
                                    for n in names):
                return None, "elbow_not_seen", {}
            elbow, wrist = (np.array([arm_world[n][k] for k in "xyz"], dtype=float) for n in names)
            if np.linalg.norm(wrist - elbow) < 0.08:
                return None, "forearm_too_short", {}
            fore = _unit(wrist - elbow)
        if self.hinge is None or t - self.hinge_t > HINGE_KEEP_SECONDS:
            self.belief = None
            return None, "bend_elbow_once", {}

        hand = np.asarray(hand_world, dtype=float)
        palm = hand[list(PALM)]
        order = _unit(np.cross(hand[5] - hand[0], hand[17] - hand[0]))  # out of the palm of a right hand
        normal = np.linalg.svd(palm - palm.mean(axis=0))[2][2]
        normal = normal if normal @ order >= 0 else -normal
        # How far to believe "palm" against "back": little when seen edge-on.
        sure = 0.5 + 0.4 * min(1.0, abs(order[2]) / 0.4)
        likely = np.full(len(GRID), 0.1)
        share = 1.0 if plane is None else 0.25
        seen = [(n, share / 2) for n in (normal, normal * FLIP)]
        if plane is not None:
            seen.append((plane if order[2] < 0 else -plane, 1 - share))
        used = False
        for n, weight in seen:
            angle = _about(fore, self.hinge, n)
            if angle is not None:
                likely += weight * (sure * _bump(angle, 18.0) + (1 - sure) * _bump(angle + 180, 18.0))
                used = True
        if not used:
            return None, "palm_edge_on", {}
        dt = None if self.last_t is None else t - self.last_t
        if self.belief is None or not 0 < dt <= FORGET_SECONDS:
            prior = np.ones(len(GRID))
        else:
            spread = _bump(-180.0, max(6.0, 150.0 * dt))
            prior = np.real(np.fft.ifft(np.fft.fft(self.belief) * np.fft.fft(spread / spread.sum())))
            prior = np.maximum(prior, 0) + 0.002 / len(GRID)
        belief = prior * likely * self.reach
        self.belief, self.last_t = belief / belief.sum(), t
        peak = float(GRID[int(np.argmax(self.belief))])
        near = np.abs(_wrap(GRID - peak)) <= 35
        mass = float(self.belief[near].sum())
        angle = peak + float((self.belief[near] * _wrap(GRID[near] - peak)).sum()) / mass
        info = dict(confidence=round(mass, 2), palm_sure=round(sure, 2))
        if mass < 0.7:
            return None, "unsure", info
        return _wrap(angle - MIDDLE_DEG) + MIDDLE_DEG, "elbow_plane", info
