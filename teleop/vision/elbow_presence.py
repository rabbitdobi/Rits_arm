"""Right elbow dropout audit. Outputs belong only to the camera log, never to control."""
import math
from collections import deque
from statistics import median

JOINTS = ("Right_Shoulder", "Right_Elbow", "Right_Wrist")


def xyz(point):
    values = tuple(point.get(k) for k in ("X_m", "Y_m", "Z_m"))
    spread = point.get("spread_m")
    if (point.get("valid") and all(isinstance(v, (float, int)) and math.isfinite(v) for v in values)
            and values[2] > 0 and (point.get("valid_fraction") or 0) >= .6
            and isinstance(spread, (float, int)) and 0 <= spread <= .05):
        return values


def flexion(upper, fore, reach):
    if not (upper > .08 and fore > .08 and abs(upper - fore) <= reach <= upper + fore):
        return None
    cosine = (reach**2 - upper**2 - fore**2) / (2 * upper * fore)
    return math.degrees(math.acos(max(-1., min(1., cosine))))


def angle(chain):
    s, e, w = chain
    return flexion(math.dist(s, e), math.dist(e, w), math.dist(s, w))


def pose_angle(arm):
    coords = []
    for key in JOINTS:
        point = (arm.get("world_points") or {}).get(key, {})
        v = tuple(point.get(axis) for axis in "xyz")
        if (point.get("visibility") or 0) < .6 or not all(
                isinstance(x, (float, int)) and math.isfinite(x) for x in v):
            return None
        coords.append(v)
    return angle(coords)


def distinct(points):
    coords = []
    for key in (*JOINTS, "Left_Shoulder"):
        p = points.get(key, {})
        x, y = p.get("predicted_image_x"), p.get("predicted_image_y")
        if not all(isinstance(v, (float, int)) and 0 <= v < 1 for v in (x, y)):
            return False
        coords.append((x * 4 / 3, y))
    s, e, w, left = coords
    width = math.dist(s, left)
    return (width > .05 and min(math.dist(s, e), math.dist(e, w)) > .2 * width
            and math.dist(s, w) > .25 * width)


class PresenceAudit:
    """Compare shoulder-wrist reach with Pose delta from a recent measured elbow.

    The prediction never updates the anchor or the length history. A separately
    sampled weak elbow is reserved for comparison and cannot support its own prediction.
    """
    def __init__(self):
        self.history = deque(maxlen=60)
        self.anchor = None

    def log_frame(self, arm, raw, scale, deproject):
        """Add independent sensor evidence to the log copy only."""
        from realsense_source import sample_point

        audit = self.update(arm)
        if audit is None:
            return arm
        elbow = arm["points"]["Right_Elbow"]
        sample = sample_point(raw, scale, elbow["predicted_image_x"],
                              elbow["predicted_image_y"], deproject)
        return dict(arm, weak_elbow_depth=sample, presence_audit=audit)

    def update(self, arm):
        t = arm["timestamp_ms"] / 1000
        points = arm["points"]
        shoulder, elbow, wrist = (points[k] for k in JOINTS)
        s, w = xyz(shoulder), xyz(wrist)
        weak = elbow["image_issue"] == "low_presence"
        if not weak and not elbow.get("visible"):
            self.anchor = None
            return None
        if not (s and w and shoulder.get("visible") and wrist.get("visible")
                and .7 <= s[2] <= 2.5 and distinct(points)):
            self.anchor = None
            return {"reason": "endpoints_or_overlap"} if weak else None
        pose = pose_angle(arm)
        if not weak:
            self.anchor = None
            e = xyz(elbow)
            if not e or pose is None:
                return None
            u, f = math.dist(s, e), math.dist(e, w)
            observed = angle((s, e, w))
            if .15 <= u <= .47 and .13 <= f <= .42 and observed is not None:
                self.history.append((u, f))
                self.anchor = (t, s, w, u, f, observed, pose)
            return None

        if (elbow.get("presence") or 0) < .4 or (elbow.get("visibility") or 0) < .75 or pose is None:
            self.anchor = None
            return {"reason": "weak_pose"}
        if self.anchor is None or len(self.history) < 10:
            return {"reason": "no_anchor"}
        then, s0, w0, u, f, old, pose0 = self.anchor
        age = t - then
        if not 0 < age <= .35:
            return {"reason": "expired"}
        if math.dist(s, s0) > .04 + .4 * age or math.dist(w, w0) > .04 + 1.5 * age:
            return {"reason": "motion"}
        typical_upper, typical_fore = map(median, zip(*self.history))
        if abs(u - typical_upper) > .06 or abs(f - typical_fore) > .06:
            return {"reason": "length"}
        reach = flexion(u, f, math.dist(s, w))
        if reach is None or not 20 <= reach <= 145:
            return {"reason": "ambiguous_reach"}
        delta = pose - pose0
        if abs(reach - old - delta) > 15 or abs(reach - old) > 20:
            return {"reason": "disagreement"}
        # Both inputs are changes from the same measured pose, in degrees.
        candidate = old + .5 * (reach - old + delta)
        if not 0 <= candidate <= 150 or abs(candidate - old) > min(15, 100 * age):
            return {"reason": "step"}
        # With no measured elbow, apply only half the supported change.
        # This limits excursion to 7.5 degrees from the last real sample.
        return dict(reason="candidate", degrees=round((old + candidate) / 2, 3), age_ms=round(age * 1000),
                    anchor_deg=round(old, 3))
