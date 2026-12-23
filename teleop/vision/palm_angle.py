"""Forearm rotation (palm direction) from the hand model, the D455 depth and the elbow's plane.

Zero is anatomical: the palm faces along the elbow's hinge ("thumb towards the bend"), positive
turns the palm up (supination). People reach about +-90 deg from there, so the angle has no
wrap-around in use, and the robot's hand turns about its own arm plane in the same way. The
earlier camera-based angle changed when the arm merely swung, sat outside the wrist's travel for
half of the two 2026-12-23 runs, and crossed its +-180 border.

One picture cannot tell a palm tilted towards the camera from one tilted away: the hand model
often returns the mirrored tilt, 180 deg off when the palm is seen edge-on. Both readings are
kept and one is chosen per frame, by a plane fitted to the depth pixels on the palm, by the
reach of a human forearm, and by the previous angle. (The body model's own hand points were
tried as well: 51-75 deg median error against the depth plane. Not used.)
"""
import math

import numpy as np

PALM = (0, 1, 5, 9, 13, 17)
FLIP = np.array([-1.0, -1.0, 1.0])   # normal of the same picture with the depth order reversed
REACH_DEG = 95.0
MIN_PIXELS = 25
HINGE_SECONDS = 0.5                  # the elbow plane moves slowly; its landmarks are noisy
FORGET_SECONDS = 1.0
EDGE = 0.4                           # below this the picture does not tell the palm from the back
KEEP = 1.0                           # cost per degree away from the previous angle


def _unit(a):
    return a / max(float(np.linalg.norm(a)), 1e-9)


def _wrap(deg):
    return (deg + 180.0) % 360.0 - 180.0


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


class PalmAngle:
    def __init__(self):
        self.hinge = self.last = self.last_t = self.hinge_t = None

    def _track_hinge(self, arm, t):
        """Palm direction at zero rotation: the elbow's hinge, kept while the arm is straight."""
        cross = np.cross(arm[1], arm[0])
        bend = float(np.linalg.norm(cross))
        if self.hinge is None or t - self.hinge_t > 5.0:
            if bend < 0.4:
                self.hinge = None
                return None
            self.hinge = _unit(cross)
        elif bend > 0.3:
            step = 1 - math.exp(-max(0.0, min(0.5, t - self.hinge_t)) / HINGE_SECONDS)
            self.hinge = _unit(self.hinge + step * min(1.0, (bend - 0.3) / 0.4) * (_unit(cross) - self.hinge))
        self.hinge_t = t
        return self.hinge

    def update(self, hand_world, arm_world, t, plane=None, min_visibility=0.5):
        """(degrees, reason, details). t in seconds; plane from palm_plane()."""
        if hand_world is None or len(hand_world) != 21:
            return None, "hand_unavailable", {}
        names = ("Right_Shoulder", "Right_Elbow", "Right_Wrist")
        if not arm_world or any(n not in arm_world for n in names):
            return None, "elbow_not_seen", {}
        if min(arm_world[n].get("visibility", 0) for n in names) < min_visibility:
            return None, "elbow_not_seen", {}
        shoulder, elbow, wrist = (np.array([arm_world[n][k] for k in "xyz"], dtype=float) for n in names)
        if min(np.linalg.norm(elbow - shoulder), np.linalg.norm(wrist - elbow)) < 0.08:
            return None, "forearm_too_short", {}
        axis = _unit(wrist - elbow)
        hinge = self._track_hinge((_unit(elbow - shoulder), axis), t)
        if hinge is None:
            return None, "bend_elbow_once", {}

        hand = np.asarray(hand_world, dtype=float)
        palm = hand[list(PALM)]
        order = np.cross(hand[5] - hand[0], hand[17] - hand[0])  # out of the palm of a right hand
        normal = np.linalg.svd(palm - palm.mean(axis=0))[2][2]
        normal = normal if normal @ order >= 0 else -normal
        # The depth plane is whichever side is seen: the palm if order points to the camera, else
        # the back. Seen nearly edge-on, either may be.
        facing = -order[2] / max(float(np.linalg.norm(order)), 1e-9)
        sides = [] if plane is None else [plane, -plane] if abs(facing) < EDGE else [plane if facing > 0 else -plane]
        if self.last_t is not None and not 0 <= t - self.last_t <= FORGET_SECONDS:
            self.last = None
        best = None
        for flipped, n in ((False, normal), (True, normal * FLIP)):
            side = max(sides, key=lambda q: float(n @ q), default=None)
            off = None if side is None else math.degrees(math.acos(max(-1.0, min(1.0, float(n @ side)))))
            angle = _about(axis, hinge, _unit(n + side) if off is not None and off < 60 else n)
            if angle is None:
                continue
            cost = 3 * max(0.0, abs(angle) - REACH_DEG) + (off or 0.0)
            if self.last is not None:
                cost += KEEP * abs(_wrap(angle - self.last))
            if best is None or cost < best[0]:
                best = cost, angle, flipped, off
        if best is None:
            return None, "palm_edge_on", {}
        _, angle, flipped, off = best
        info = dict(flipped=flipped, depth_off_deg=None if off is None else round(off, 1))
        if off is not None and off > 75:
            return None, "depth_disagrees", info
        if abs(angle) > REACH_DEG + 30:
            return None, "beyond_reach", info
        self.last, self.last_t = angle, t
        return angle, "elbow_plane", info
