"""Mirror the operator's right-arm joint angles onto the four XM430 joints (v3).

Angles come from two sources checked against each other:
  * MediaPipe Pose world landmarks: a smooth metric 3D skeleton inferred from the body.
  * D455 measured joint depth: real distance, but jumps at clothing edges and holes.
Shoulder elevation and elbow flexion are averaged when both agree within AGREE_DEG;
otherwise the skeleton is used. The D455 also confirms the operator stands 0.7-2.5 m away.

  base      shoulder->elbow line swinging left/right (yaw seen from above)
  shoulder  upper-arm elevation above horizontal
  elbow     elbow flexion (0 = straight)
  wrist     hand (index/pinky knuckles) bent up/down relative to the forearm

States
  WAIT    no motion. Engages by itself once the used joints are tracked and steady.
  LIVE    each joint follows sign * gain * (human change since engage), within +-range
          of the start pose, at most speed deg/s. A bad frame holds the arm where it is;
          more than HOLD_TO_WAIT s without tracking returns to WAIT (re-engages, no jump).
  STOPPED G resumes a manual stop via WAIT. A travel conflict requires a new lock.
Whenever motion stops (S, loss, glitch hold) the goal is set to where the motors are,
so no queued move keeps running.
"""

import json
import math
import time

from elbow_recovery import ElbowRecovery, reach_angle
from torso_heading import TorsoTracker
from mirror_depth_quality import BoneQuality, damp_elbow

COUNTS_PER_DEG = 4096 / 360
INTERVAL = 0.04           # minimum seconds between goal writes (in practice: every frame)
STEP_DT_MAX = 0.15        # speed limit per write assumes at most this much elapsed time
MAX_GAP = 0.40            # older or more widely spaced frames are not used for motion
HOLD_TO_WAIT = 1.0        # seconds without tracking before a fresh steady start is required
STEADY_S = 0.6            # how long the arm must be steady to engage
STEADY_MIN_FRAMES = 4
STEADY_DEG = 8.0          # max spread of each used angle over STEADY_S
JUMP_DEG = 35.0           # a (median-of-3) sample this far from the previous one is a suspect...
CONFIRM_DEG = 15.0        # ...accepted once later samples stay within this of it (a real move)...
CONFIRM_S = 0.045         # ...for this long: the next sample up to ~20 fps, the one after at 30 fps
# The filters below were tuned on runs with a new frame every 67 ms (15 fps). Their weights and
# steps are given per such frame and scaled down for shorter intervals (per_frame), so a faster
# vision loop filters the same. An interval counts as FRAME_S at most: one late frame never gets
# more influence than it was tuned for.
FRAME_S = 0.067
DEADBAND_DEG = 1.5
SMOOTHING = 0.65          # weight of an accepted sample per FRAME_S (higher = less lag)
LAG_COUNTS = 60           # allowed motor lag behind the goal (beyond normal motion lag)
RAISED_S = 0.3            # a shoulder goal raised this recently: it is still on its way up
HOLD_SLACK_COUNTS = 12    # a stop keeps the goal of a motor within this of it (gravity sag, ~1 deg)
MIN_VISIBILITY = 0.5
MIN_YAW_REACH_M = 0.10    # upper arm shorter than this seen from above: yaw undefined (hanging)
WRIST_MAX_FOREARM_ELEV = 65.0  # wrist pitch undefined when the forearm is near vertical
AGREE_DEG = 15.0          # depth and skeleton (after bias removal) within this are averaged
BIAS_WINDOW = 40          # recent depth-minus-skeleton differences used to estimate the bias...
BIAS_WINDOW_S = 2.6       # ...at least this many and at least this long
FUSED = ("shoulder", "elbow")
# Base heading from depth. The skeleton guesses how far the elbow is in front of or behind
# the shoulder: over 14 bench runs (2026-12-18 and 12-21, 9656 frames) its out-of-plane
# angle was 16 deg off (median) a reference from image position + bone length, depth 8 deg,
# and it squeezed the operator's left/right swing into a much smaller range.
BASE_DEPTH_BONE_M = (0.18, 0.42)  # upper arm measured outside this: a depth edge, not the arm
BASE_DISAGREE_DEG = 100.0         # depth this far from the skeleton heading is not used
BASE_SPIKE_DEG = 40.0             # nor a jump this big from the previous depth heading
BASE_CONFIRM_FRAMES = 3           # after a longer loss, depth counts again once this many...
BASE_CONFIRM_S = 0.12             # ...over at least this long...
BASE_CONFIRM_DEG = 25.0           # ...consecutive readings follow each other this closely
OPERATOR_Z = (0.7, 2.5)
OVERLAP_SEGMENT = 0.35    # 2D upper arm or forearm shorter than this x shoulder width: overlapped
OVERLAP_WRIST = 0.25      # 2D wrist closer to the shoulder than this x shoulder width: overlapped
HOME_CLEAR_M, HOME_TURN = 0.17, 120   # it turns further than this many counts only with the palm this high
HOME_SPEED_DEG = 40.0      # going back to the start pose between two rounds
HOME_NEAR = 40             # counts, 3.5 deg: near enough if a limit (a closed hand, the sag) stops it there
HOME_UP_M, HOME_S = 0.25, 12.0   # ...first up to this palm height, over bowl and sponge; given up after this long
RESYNC_SPEED_DEG = 30.0   # after a pause the arm catches up to the operator this slowly
RESYNC_DONE_DEG = 4.0
STEADY_GAP_S = 0.35       # following the hand: a few frames without depth do not start the steady window over
DISTANCE_KEEP_S = 1.0      # waiting: a missing distance is no reason to start over for this long
RESUME_S = 0.25           # resuming: about this long of tracked frames...
RESUME_FRAMES = 3
RESUME_DEG = 20.0         # ...that agree within this (no glitch in progress)
BASE_BAND_DEG = 5.0       # base follows heading changes beyond this band (ignores small drift)
BASE_BAND_SKELETON_DEG = 15.0  # ...the noisier skeleton-only heading (--no-base-depth) needs more
BASE_STEADY_DEG = 15.0    # max heading spread while engaging or joining (STEADY_DEG for the others)
BASE_SETTLE_S = 0.5       # once the heading is steady this long, the band gap closes slowly
BASE_SETTLE_DEG_S = 10.0
# A motor that stays this far from its goal without moving for STALL_S is pushing against
# something. Bench 2026-12-16: the shoulder (ID 002) stopped at ~820 counts (the board) while
# its goal went down to ~520; it pushed there until its overload protection cut the torque.
STALL_COUNTS = int(6 * 4096 / 360)
STALL_S = 0.4
STALL_MOVED = int(1.5 * 4096 / 360)   # moving less than this in STALL_S counts as not moving
STALL_BACKOFF = int(2 * 4096 / 360)   # once blocked, stay this far off the obstacle
STALL_LIGHT_COUNTS = int(3 * 4096 / 360)  # a smaller lag counts too if it lasts STALL_LIGHT_S
STALL_LIGHT_S = 1.0
# The shoulder lagging UPWARD is its load, not an obstacle: with the uHand on the arm it settles
# 25-50 counts below its goal (~16 mA per count). Runs of 12-21 and 12-22: all 8 upward
# "obstacles" were this; each lowered the ceiling for the rest of the run and one ended it.
# So an upward lag never lowers the ceiling. Only the push is limited, until the operator
# lowers the arm or the motor gets higher.
LIFT_STRAIN_MA = 700      # above the ~500 mA of a normal hold with the hand on
LIFT_STRAIN_S = 5.0       # this long over it: ease off to a normal holding push
# Short rests do not cool the motor: both overload trips of 2026-12-23 (13:54 and 14:45) came with
# the elbow stretched and 850-920 mA for most of the last 20 s. The effort is the RMS current over
# about EFFORT_S. Above TIRED_MA the shoulder gives way in steps of 3 deg while it still strains,
# and may not push harder than a normal hold until the effort is below RESTED_MA.
EFFORT_S = 10.0
TIRED_MA, RESTED_MA = 750, 600
TIRED_STRAIN_S = 1.0
TIRED_STRAIN_MA = 550     # while tired, keep giving way down to a load at which it does recover
# Coming down (arm over the top). On 2026-12-23 16:16 the hand fell on the table at up to 0.7 m/s and
# was then pressed on it with 1.7 A. Its goal now comes down at most this fast, slower towards the
# table: LAND_SPEED where the arm model (arm_model.py) ends its way down.
FALL_SPEED, LAND_SPEED, SLOW_ABOVE = 0.20, 0.04, 0.13   # m/s, m/s, metres above that end
# Supply voltage. The XM430 works from 10.0 V and flags an error below 9.5 V. Run 12-22 19:35: a
# weak battery fell to 8.4 V while the shoulder lifted at 1.6 A, and ID 001 ended the run.
VOLT_SLOW = 10.5          # below this, slow down in proportion
VOLT_HOLD = 9.8           # below this for two readings (or once below VOLT_NOW), stop moving
VOLT_NOW = 9.5
VOLT_REST_S = 1.0         # move again after this long above VOLT_SLOW
VOLT_DEAD_S = 5.0         # not back by then: the supply cannot even hold the arm
VOLT_HOLDS = 3            # this many holds within VOLT_WINDOW_S: stop until G
VOLT_WINDOW_S = 30.0
ON_THE_WAY = 0.015        # m above the model's 2 cm: from here down only gently (0.3 s more to grasping height), so
                          # that a sagging arm on its way keeps the room for a fist
# Following the hand, less smoothing shakes: with 0.95 and 0.65 the fingertips shook 0.49 instead of 0.38 cm in
# replays of four runs of 2026-12-24, and the palm came 30 ms earlier.
FOLLOW_SHARE = 0.7        # part of the way to the target sent per FRAME_S
FOLLOW_MIX = 0.5          # weight of the newest reading (SMOOTHING, joint by joint)
LIFT_LEAD = int(9 * 4096 / 360)  # following the hand, the shoulder may be sent this far above where it is
RECOVER_REACH_M = 0.02    # from outside two limits at once the palm may go this much further out on its way back
# Following the hand, elbow and wrist lag by their load too: raised and stretched, the elbow hung 4 deg low for a
# second (2026-12-24 20:49) and could not go there again for the rest of the run. The table is known from the
# model, so what stopped them is forgotten once they have been away from it for a while; if it is still there it
# is found again.
# The base too. On 2026-12-25 it met the bowl at +19 deg at the end of a round (14:48) and was kept from going
# further than +17 for the rest of the run, also for the next two people: they could not get over the bowl. What
# stopped it low is forgotten at once when the hand is FORGET_UP_M higher: over the rim the way is free.
FORGET_S, FORGET_COUNTS = 3.0, int(5 * 4096 / 360)
FORGET_UP_M = 0.04
FORGET_DEG_S = 45.0       # the base gets its room back this fast: the arm must not swing off with the sponge
STALL_RESEND_S = 0.5      # a blocked motor still at the obstacle gets its goal sent again
SHOULDER_DOWN_DEG = 15.0  # optional max shoulder travel downward from the start (--shoulder-down-deg)
# The upper arm meets the board at ID 002 ~817-825 counts (bench 2026-12-16 and 12-18). The
# shoulder never goes below this, whatever the start pose: a higher start has more way down.
SHOULDER_BOARD_COUNTS = 850
ABSOLUTE_LIMITS = {2: (-60.0, 90.0), 3: (0.0, 140.0), 4: (-80.0, 80.0)}  # robot degrees
NAMES = ("base", "shoulder", "elbow", "wrist")
MOTORS = (1, 2, 3, 4)
# Landmarks each angle needs (world visibility and, where available, image visibility).
NEEDS = {"base": ("Shoulder", "Elbow"), "shoulder": ("Shoulder", "Elbow"),
         "elbow": ("Shoulder", "Elbow", "Wrist"), "wrist": ("Elbow", "Wrist", "Index", "Pinky")}


def _sub(a, b):
    return [x - y for x, y in zip(a, b)]


def _dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def _norm(a):
    return math.sqrt(_dot(a, a))


def _angle(a, b):
    cosine = _dot(a, b) / (_norm(a) * _norm(b))
    return math.degrees(math.acos(max(-1.0, min(1.0, cosine))))


def wrap(delta):
    return (delta + 180.0) % 360.0 - 180.0


def world_angles(points, image_points=None):
    """Angles (degrees, None where undefined) from pose world points, or None if no arm.

    World axes: x right, y down, z away from the camera. image_points, when given, are the
    tracker's per-joint image results; a joint the image tracker marks invisible is unusable.
    """
    if not points:
        return None

    def get(joint):
        p = points.get(f"Right_{joint}")
        if not p or p.get("visibility", 0) < MIN_VISIBILITY:
            return None
        if image_points is not None and joint in ("Shoulder", "Elbow", "Wrist"):
            if not (image_points.get(f"Right_{joint}") or {}).get("visible"):
                return None
        return [p["x"], p["y"], p["z"]]

    pts = {j: get(j) for j in ("Shoulder", "Elbow", "Wrist", "Index", "Pinky")}
    if all(v is None for v in pts.values()):
        return None
    out = dict.fromkeys(NAMES)
    s, e, w = pts["Shoulder"], pts["Elbow"], pts["Wrist"]
    if s is not None and e is not None:
        out["base"] = arm_heading(s, e)
    if s is not None and e is not None and _norm(_sub(e, s)) >= 0.08:
        upper = _sub(e, s)
        out["shoulder"] = math.degrees(math.atan2(-upper[1], math.hypot(upper[0], upper[2])))
        if w is not None and _norm(_sub(w, e)) >= 0.08:
            out["elbow"] = 180.0 - _angle(_sub(s, e), _sub(w, e))
    if e is not None and w is not None and pts["Index"] is not None and pts["Pinky"] is not None:
        fore = _sub(w, e)
        knuckles = [(a + b) / 2 for a, b in zip(pts["Index"], pts["Pinky"])]
        hand = _sub(knuckles, w)
        forearm_elev = math.degrees(math.atan2(-fore[1], math.hypot(fore[0], fore[2]))) if _norm(fore) else 90
        if _norm(fore) >= 0.08 and 0.03 <= _norm(hand) <= 0.25 and abs(forearm_elev) <= WRIST_MAX_FOREARM_ELEV:
            unit = [x / _norm(fore) for x in fore]
            # A fixed "up" reference (camera -y) perpendicular to the forearm: it cannot flip
            # with the elbow pose. Undefined (held) when the forearm points up or down.
            up = _sub([0.0, -1.0, 0.0], [x * -unit[1] for x in unit])
            up = [x / _norm(up) for x in up]
            out["wrist"] = math.degrees(math.atan2(_dot(hand, up), _dot(hand, unit)))
    for name in overlapped(image_points):
        out[name] = None
    return out


def overlapped(image_points, covered=False):
    """Angles that cannot be trusted because the arm's joints overlap in the camera image.

    With the hand at the shoulder or the forearm pointing at the camera, shoulder, elbow
    and wrist pile up in the picture and the 3D skeleton guesses; on the bench (2026-12-12)
    that made the elbow jump 22 -> 102 deg in 0.3 s. Lengths are relative to the 2D
    shoulder width, so the check does not depend on distance. covered=True allows the wrist
    in front of the shoulder.
    """
    if not image_points:
        return set()

    def xy(name):
        p = image_points.get(name) or {}
        x, y = p.get("image_x"), p.get("image_y")
        if not isinstance(x, (int, float)) or not isinstance(y, (int, float)):
            return None
        return (x * 4 / 3, y)  # 4:3 colour image: make x and y the same unit

    s, e, w, other = (xy(n) for n in ("Right_Shoulder", "Right_Elbow", "Right_Wrist", "Left_Shoulder"))
    if s is None or other is None:
        return set()
    width = math.dist(s, other)
    if width < 1e-3:
        return set()
    bad = set()
    if e is not None and math.dist(s, e) / width < OVERLAP_SEGMENT:
        bad |= {"shoulder", "elbow", "wrist", "base"}
    if e is not None and w is not None and math.dist(e, w) / width < OVERLAP_SEGMENT:
        bad |= {"elbow", "wrist"}
    if not covered and w is not None and math.dist(s, w) / width < OVERLAP_WRIST:
        bad |= {"elbow", "wrist"}
    return bad


def arm_heading(s, e):
    """Left/right heading of the upper arm (shoulder->elbow, degrees, seen from above), or None.

    The robot's base turns the plane its shoulder and elbow work in, like the human upper
    arm does. The shoulder->wrist line used before (until 2026-12-16) also turned whenever
    the elbow bent: on the 2026-12-16 bench run it read about -75 deg with the elbow
    straight and -5 to -30 deg with it bent, so the base swung with every elbow move. The
    upper arm does not move when only the elbow bends. Undefined (None) while the upper arm
    hangs almost straight down.
    """
    upper = _sub(e, s)
    if math.hypot(upper[0], upper[2]) < MIN_YAW_REACH_M:
        return None
    return math.degrees(math.atan2(upper[0], -upper[2]))


def shoulder_covered(image_points):
    """True if the only overlap is the wrist in front of the shoulder, as when reaching at the camera."""
    return bool(overlapped(image_points)) and not overlapped(image_points, covered=True)


def operator_distance(frame):
    """Median D455-measured distance of the right shoulder/elbow (metres), or None."""
    arm = frame.get("human_arm") or {}
    points = (arm.get("stabilized") or arm).get("points") or {}
    # A covered shoulder has the depth of the hand in front of it.
    names = ("Right_Elbow",) if shoulder_covered(arm.get("points")) else ("Right_Shoulder", "Right_Elbow")
    zs = [p.get("Z_m") for n in names
          for p in [points.get(n) or {}] if p.get("valid") and isinstance(p.get("Z_m"), (int, float))]
    return sorted(zs)[len(zs) // 2] if zs else None


def depth_angles(frame):
    """Base heading, shoulder elevation and elbow flexion from D455 joint XYZ (camera frame).

    The heading needs only shoulder and elbow; the other two also need the wrist.
    """
    arm = frame.get("human_arm") or {}
    points = (arm.get("stabilized") or arm).get("points") or {}

    def xyz(name):
        p = points.get(name) or {}
        values = [p.get(k) for k in ("X_m", "Y_m", "Z_m")]
        if not p.get("valid") or not all(isinstance(v, (int, float)) and math.isfinite(v) for v in values):
            return None
        return values

    s, e, w = xyz("Right_Shoulder"), xyz("Right_Elbow"), xyz("Right_Wrist")
    if s is None or e is None:
        return {}
    out, upper = {}, _sub(e, s)
    if BASE_DEPTH_BONE_M[0] <= _norm(upper) <= BASE_DEPTH_BONE_M[1]:
        heading = arm_heading(s, e)
        if heading is not None:
            out["base"] = heading
    if w is None:
        return out
    fore = _sub(w, e)
    if not (.1 <= _norm(upper) <= .65 and .1 <= _norm(fore) <= .65):
        return out  # implausible bone lengths: a depth edge or hole
    return dict(out, shoulder=math.degrees(math.atan2(-upper[1], math.hypot(upper[0], upper[2]))),
                elbow=180.0 - _angle(_sub(s, e), _sub(w, e)))


# MediaPipe's world skeleton compresses elbow flexion: on the bench (2026-12-12, 5406
# frames over three runs, overlapped frames excluded) D455-measured flexion spanned
# 10-145 deg while the skeleton spanned about 25-100 deg, so a deep bend barely moved
# the robot. Checked against two independent references: frames with the arm parallel
# to the image (2D angle = true angle) gave median errors of 4.2 deg for depth and
# 10.6 deg for the skeleton, and a reconstruction from 2D positions + bone lengths
# agreed with depth (skeleton 80-90 -> depth 138-142, reconstruction 121-130 deg).
# This table maps skeleton flexion to the median depth-measured flexion per 10 deg bin;
# it is the fallback when depth is missing or implausible.
ELBOW_CALIBRATION = ((25, 10.6), (35, 13.3), (45, 21.7), (55, 53.7), (65, 74.3), (75, 110.5),
                     (85, 137.8), (95, 141.9), (105, 142.7), (115, 144.4))
ELBOW_AGREE_DEG = 35.0    # depth within this of the calibrated skeleton is trusted...
ELBOW_DEPTH_WEIGHT = 0.75  # ...and weighted this much: it was the most accurate source
ELBOW_OFFSET_DECAY = 0.95  # per FRAME_S without depth (~1.3 s to fade to a third)


def per_frame(weight, dt):
    """A filter weight given per FRAME_S, for a frame that came dt seconds after the last."""
    return 1 - (1 - weight) ** (max(0.0, dt) / FRAME_S)


def calibrated_elbow(skeleton_deg):
    """Skeleton elbow flexion mapped onto the depth-measured scale (piecewise linear)."""
    table = ELBOW_CALIBRATION
    if skeleton_deg <= table[0][0]:
        return table[0][1] * skeleton_deg / table[0][0] if skeleton_deg > 0 else 0.0
    for (x0, y0), (x1, y1) in zip(table, table[1:]):
        if skeleton_deg <= x1:
            return y0 + (y1 - y0) * (skeleton_deg - x0) / (x1 - x0)
    return table[-1][1]


class BaseHeading:
    """Upper-arm heading from depth, with the skeleton filling the gaps.

    The base copies *changes* of the heading, so what matters is that switching sources
    never looks like a move. The first readings after a reset (skeleton) fix the frame;
    depth is shifted onto it once, when three consecutive readings agree, and keeps that
    shift. Without depth, the skeleton continues with its latest offset from depth.
    """

    def __init__(self):
        self.reset()

    def reset(self):
        """New operator: forget the alignment."""
        self.shift, self.offset = None, 0.0   # output - depth, output - skeleton
        self.locked, self.last, self.lost = False, None, 0.0   # lost: seconds without depth
        self.pending, self.pending_s, self.gaps = [], 0.0, []

    def __call__(self, skeleton, depth, dt=FRAME_S):
        """(heading, source); (None, None) without a skeleton heading."""
        if skeleton is None or (depth is not None and abs(wrap(depth - skeleton)) > BASE_DISAGREE_DEG):
            depth = None
        if depth is not None and self.locked and abs(wrap(depth - self.last)) > BASE_SPIKE_DEG:
            depth = None  # a spike must neither move the base nor teach the offset
        if depth is None:
            self.lost += dt
            self.pending = []
            if self.lost > CONTINUITY_HOLD_S:
                self.locked, self.gaps = False, []
            return (None, None) if skeleton is None else (wrap(skeleton + self.offset), "world")
        if not self.locked:
            if self.pending and abs(wrap(depth - self.pending[-1][0])) > BASE_CONFIRM_DEG:
                self.pending = []
            self.pending_s = self.pending_s + dt if self.pending else 0.0
            self.pending.append((depth, wrap(depth - skeleton)))
            if len(self.pending) < BASE_CONFIRM_FRAMES or self.pending_s < BASE_CONFIRM_S:
                return wrap(skeleton + self.offset), "world"
            if self.shift is None:
                self.shift = wrap(self.offset - self._median([g for _, g in self.pending]))
            self.locked, self.pending = True, []
        self.last, self.lost = depth, 0.0
        value = wrap(depth + self.shift)
        self.gaps = (self.gaps + [wrap(value - skeleton)])[-5:]
        self.offset = wrap(self.offset + per_frame(.3, dt) * wrap(self._median(self.gaps) - self.offset))
        return value, "fused"

    @staticmethod
    def _median(angles):
        rel = sorted(wrap(a - angles[0]) for a in angles)
        return wrap(angles[0] + rel[len(rel) // 2])


class Fusion:
    """Skeleton angles corrected by D455 depth angles.

    Bench data (2026-12-12) showed depth elbow flexion reading ~23 deg higher than the
    skeleton on average, with more frame-to-frame jitter. So depth is compared after
    removing a running median of the difference, and averaged in only when it agrees.
    """

    def __init__(self, base_depth=True):
        self.base = BaseHeading() if base_depth else None
        self.diffs = {n: [] for n in FUSED}   # (time, depth - skeleton)
        self.time = 0.0
        self.elbow_offset = 0.0
        self.previous_depth = None
        self.previous_elbow = None

    def bias(self, n):
        d = sorted(v for _, v in self.diffs[n])
        return d[len(d) // 2] if len(d) >= 5 else 0.0

    def __call__(self, world, depth, *, checked_depth=None, dt=FRAME_S):
        self.time += dt
        if world is None:
            self.previous_depth = self.previous_elbow = None
            if self.base is not None:
                self.base(None, None, dt)
            return None, {}
        fused, source = dict(world), {}
        if self.base is not None:
            fused["base"], src = self.base(world.get("base"), depth.get("base"), dt)
            if src is not None:
                source["base"] = src
        if world.get("elbow") is not None:
            mapped = calibrated_elbow(world["elbow"])
            d = depth.get("elbow")
            if d is not None and abs(d - (mapped + self.elbow_offset)) <= ELBOW_AGREE_DEG:
                fused["elbow"] = ELBOW_DEPTH_WEIGHT * d + (1 - ELBOW_DEPTH_WEIGHT) * mapped
                source["elbow"] = "fused"
                # Remember how far depth sits from the mapped skeleton right now...
                self.elbow_offset += per_frame(0.3, dt) * ((fused["elbow"] - mapped) - self.elbow_offset)
            else:
                # ...so that losing depth does not snap the angle back (it decays instead).
                self.elbow_offset *= ELBOW_OFFSET_DECAY ** (dt / FRAME_S)
                fused["elbow"], source["elbow"] = mapped + self.elbow_offset, "world"
            # The calibration table can amplify a modest Pose change into a
            # large bend. Keep an already consistent depth track only when
            # raw XYZ, stabilized XYZ and the *uncalibrated* pose corroborate it.
            if (checked_depth is not None and d is not None and self.previous_depth is not None
                    and self.previous_elbow is not None and abs(d - checked_depth) <= 8
                    and abs(d - self.previous_depth) <= 10 and abs(d - self.previous_elbow) <= 18
                    and abs(d - world["elbow"]) <= 15 and mapped - d > ELBOW_AGREE_DEG):
                # Keep the fallback estimator independent of this correction.
                fused["elbow"] = d
                source["elbow"] = "depth_consensus"
        # A normal fused observation can seed continuity after a brief
        # quality dropout. Only the current checked sample may override Pose.
        self.previous_depth = depth.get("elbow") if source.get("elbow") in ("fused", "depth_consensus") else None
        self.previous_elbow = fused.get("elbow")
        for n in FUSED:
            if n == "elbow":
                continue
            w, d = world.get(n), depth.get(n)
            if w is None:
                continue
            source[n] = "world"
            if d is None:
                continue
            corrected = d - self.bias(n)
            if abs(corrected - w) <= AGREE_DEG:
                fused[n], source[n] = (w + corrected) / 2, "fused"
            if abs(d - w) <= 60:  # ignore wild depth (holes, edges) when learning the bias
                diffs = self.diffs[n]
                diffs.append((self.time, d - w))
                while len(diffs) > BIAS_WINDOW and self.time - diffs[1][0] >= BIAS_WINDOW_S:
                    diffs.pop(0)
        return fused, source


def fuse(world, depth):
    """Stateless version (no bias): average where skeleton and depth agree."""
    return Fusion()(world, depth)


# Switching between the depth-based and the skeleton-only estimate used to jump the angle:
# on the 2026-12-21 21:38 bench run the elbow switched 127 times in ~2 min of LIVE, with a
# median jump of 19 deg at a switch versus 3 deg otherwise, and 74 of the 97 fallback runs
# lasted 1-3 frames (depth missing for a moment, not a real change of source).
CONTINUITY_HOLD_S = .22          # keep the last depth-based angle through a gap this long
CONTINUITY_WINDOW_S = .35        # ...as long as the previous output is this recent
CONTINUED = ("base",) + FUSED
CONTINUITY_SPEED = dict(base=150.0, shoulder=90.0, elbow=150.0)  # max deg/s while crossing over
CONTINUITY_SPIKE = dict(base=BASE_SPIKE_DEG, shoulder=30.0, elbow=35.0)  # a one-frame depth jump this big is a gap


class Continuity:
    """Bridge short depth gaps and cross over smoothly when the source changes.

    Applied after Fusion. Depth-based ("fused", "depth_consensus") and skeleton-only
    ("world") estimates of the same joint can sit 15-40 deg apart; without this, every
    switch between them moved the robot by that difference in one frame. `self.mode`
    reports per joint: "held" = last depth-based angle kept through a short gap (source
    becomes "held": no new measurement), "blend" = moving from the previous output towards
    the new source at CONTINUITY_SPEED (source keeps the measurement's label, so
    source-specific checks such as the elbow depth guard still apply).
    Only used while LIVE: calibration, resume and joint zeroing see fresh measurements.
    """

    def __init__(self):
        self.reset()

    def reset(self):
        self.state = {n: dict(value=None, kind=None, t=None, held=0.0, blending=False) for n in CONTINUED}
        self.mode = {}

    def __call__(self, angles, source, now):
        self.mode = {}
        if angles is None:
            self.reset()
            return angles, source
        angles, source = dict(angles), dict(source)
        for n in CONTINUED:
            v, s, st = angles.get(n), source.get(n), self.state[n]
            if v is None or s is None:
                continue  # missing (downstream holds; the window runs out) or not fused
            recent = st["t"] is not None and 0 <= now - st["t"] <= CONTINUITY_WINDOW_S
            if not recent:
                st.update(held=0.0, blending=False)
            # Frames without this angle do not use up the hold.
            step_s = min(now - st["t"], FRAME_S) if recent else 0.0
            if n == "base" and st["value"] is not None:
                v = angles[n] = st["value"] + wrap(v - st["value"])  # no +-180 flip
            kind = "depth" if s in ("fused", "depth_consensus") else "skeleton"
            spike = (kind == "depth" and recent and st["kind"] == "depth"
                     and abs(v - st["value"]) > CONTINUITY_SPIKE[n])
            if (recent and st["kind"] == "depth" and (kind == "skeleton" or spike)
                    and st["held"] + step_s <= CONTINUITY_HOLD_S):
                angles[n], source[n] = st["value"], "held"
                self.mode[n] = "held"
                st.update(held=st["held"] + step_s, t=now)
                continue
            if recent and st["kind"] is not None and kind != st["kind"]:
                st["blending"] = True
            if recent and (st["blending"] or spike):
                step = CONTINUITY_SPEED[n] * step_s
                out = st["value"] + max(-step, min(step, v - st["value"]))
                st["blending"] = abs(v - out) > .5
                angles[n] = out
                self.mode[n] = "blend"
            st.update(value=angles[n], kind=kind, t=now, held=0.0)
        return angles, source


class AngleFilter:
    """Median-of-3, then a frame-to-frame jump check, then smoothing.

    A sample that jumps more than JUMP_DEG from the previous accepted one is held back;
    if the samples of the next CONFIRM_S confirm it (within CONFIRM_DEG) the move is real and is accepted,
    otherwise it was a one-frame glitch and is dropped. Fast but continuous moves, which
    change a few tens of degrees per frame at most, pass. Yaw is kept unwrapped.
    """

    def __init__(self, circular=False):
        self.circular = circular
        self.reset()

    def reset(self, value=None):
        self.value, self.recent, self.last, self.suspect = value, [], value, None
        self.suspect_s = 0.0      # how long the suspect has been confirmed

    def diff(self, a, b):
        return wrap(a - b) if self.circular else a - b

    def _unwrap(self, sample):
        ref = self.last if self.last is not None else self.value
        return sample if (ref is None or not self.circular) else ref + wrap(sample - ref)

    def _candidate(self, sample):
        unwrapped = self._unwrap(sample)
        window = (self.recent + [unwrapped])[-3:]
        return unwrapped, sorted(window)[len(window) // 2]

    def check(self, sample, dt=FRAME_S):
        """Verdict for sample without changing state: 'ok', 'outlier' or 'missing'."""
        if sample is None:
            return "missing"
        if self.last is None:
            return "ok"
        _, candidate = self._candidate(sample)
        if abs(candidate - self.last) <= JUMP_DEG:
            return "ok"
        if self._confirms(candidate) and self.suspect_s + dt >= CONFIRM_S:
            return "ok"
        return "outlier"

    def _confirms(self, candidate):
        return self.suspect is not None and abs(candidate - self.suspect) <= CONFIRM_DEG

    def update(self, sample, dt=FRAME_S, mix=SMOOTHING):
        verdict = self.check(sample, dt)
        if sample is None:
            self.recent, self.suspect = [], None
            return verdict
        unwrapped, candidate = self._candidate(sample)
        if verdict == "outlier":
            self.suspect_s = self.suspect_s + dt if self._confirms(candidate) else 0.0
            self.suspect = candidate
            return verdict
        self.recent = (self.recent + [unwrapped])[-3:]
        self.suspect = None
        self.last = candidate
        if len(self.recent) == 3:
            # The median is a frame late. Let small changes through at once, but give a jump (20 deg or
            # more, perhaps one wrong reading) no weight.
            ahead = unwrapped - candidate
            candidate += 0.8 * ahead * max(0.0, 1 - abs(ahead) / 20)
        self.value = candidate if self.value is None else self.value + per_frame(mix, dt) * (candidate - self.value)
        return verdict


def finger_grip(frame):
    """True: a fist, False: open, None: neither or not seen."""
    from hand_follow import grip
    fingers = (frame.get("targets") or {}).get("fingers") or {}
    return grip(fingers.get("targets_0_180")) if fingers.get("valid") else None


def openness(frame):
    """The operator's four fingers together, 0 closed to 180 open, or None if they are not seen."""
    fingers = (frame.get("targets") or {}).get("fingers") or {}
    values = fingers.get("targets_0_180") if fingers.get("valid") else None
    if not (isinstance(values, list) and len(values) == 5
            and all(isinstance(v, (int, float)) and math.isfinite(v) for v in values)):
        return None
    return sum(sorted(values[1:])[1:3]) / 2


class MirrorControl:
    """Called by the vision loop once per frame; owns all arm writes while live."""

    def __init__(self, bus, limits, joints=MOTORS, signs=(1, 1, 1, 1), gains=(1, 1, 1, 1),
                 range_deg=30.0, speed_deg=20.0, goal=None, clock=None, log=None, start_delay=0.0,
                 robot_zero=None, absolute_limits=None, shoulder_down_deg=None,
                 shoulder_board=SHOULDER_BOARD_COUNTS,
                 adaptive_shoulder=False, soft_return=False, shoulder_floor=None,
                 depth_guard=False, audit_overlap=False, torso_compensation=0.0, recover_elbow=False,
                 elbow_consensus=False, base_depth=True, base_band_deg=None, model=None, follow_hand=None, level_hand=False):
        if goal is None:
            raise ValueError("MirrorControl needs the locked starting goal")
        self.clock = clock or time.perf_counter
        self.bus, self.limits, self.log = bus, limits, log
        self.model = model              # ArmModel: keeps the arm off the table, its base and too far out
        self.landing = False            # the last goal was slowed on its way down
        self.edge = []                  # limits of the model that cut the last goal short
        self.joints = [m for m in MOTORS if m in set(joints)]
        self.used = [NAMES[m - 1] for m in self.joints]
        self.slow_start = False         # started from a pose the palm cannot follow from
        self.follow = None              # HandFollow: the palm copies the hand's path, not joint by joint
        self.fingers = None             # how open the operator's hand is, 0 to 180, for HandFollow
        self.grip = None                # True: a fist, False: open, None: neither or not seen
        if follow_hand is not None:
            if model is None or self.joints != list(MOTORS) or robot_zero is not None or recover_elbow:
                raise ValueError("Following the hand needs the arm model and all four joints, relative")
            from hand_follow import HandFollow, HandPlace
            self.place = HandPlace()
            self.follow = HandFollow(model, follow_hand, tilting=not level_hand)
            self.used.remove("wrist")   # the robot's hand stays level: the operator's wrist is not needed
        # Needed for the first start. The base has no heading while the upper arm hangs
        # straight down (a common seated rest pose), so it may join later, unless it is
        # the only joint in use.
        self.required = [n for n in self.used if n != "base"] or list(self.used)
        self.signs = dict(zip(MOTORS, signs))
        self.gains = dict(zip(MOTORS, gains))
        ranges = range_deg if isinstance(range_deg, (list, tuple)) else (range_deg,) * 4
        self.ranges = {m: int(r * COUNTS_PER_DEG) for m, r in zip(MOTORS, ranges)}  # round inward
        self.range = min(self.ranges.values())
        self.speed_counts = speed_deg * COUNTS_PER_DEG  # counts per second
        self.max_step = max(1, int(self.speed_counts * STEP_DT_MAX))
        self.goal = dict(goal)          # what the motors are commanded to now
        self.home = dict(goal)          # the +-range limit is always measured from here
        # Lowest goal per motor beyond the +-range: the shoulder's way down is short (the
        # board), and a motor found pushing against something is not driven further.
        self.floor = {m: -(1 << 31) for m in MOTORS}
        self.ceiling = {m: 1 << 31 for m in MOTORS}
        if shoulder_down_deg is not None and robot_zero is None:  # relative mode only
            self.floor[2] = goal[2] - int(shoulder_down_deg * COUNTS_PER_DEG)
        if shoulder_board is not None:
            # A start already below the board line may not go down at all (never pushed up).
            self.floor[2] = max(self.floor[2], min(shoulder_board, goal[2]))
        # A measured workcell limit may only tighten the existing bounds.
        if shoulder_floor is not None:
            if (robot_zero is not None or 2 not in self.joints or not isinstance(shoulder_floor, int)
                    or not limits[2][0] <= shoulder_floor <= min(goal[2], limits[2][1])):
                raise ValueError("Shoulder floor requires a relative shoulder starting at or above it")
            self.floor[2] = max(self.floor[2], shoulder_floor)
        if not 0 <= torso_compensation <= 1 or (torso_compensation and 1 not in self.joints):
            raise ValueError("Torso compensation requires base ID 001 and a weight in [0, 1]")
        self.torso_tracker = TorsoTracker()
        self.torso_compensation = torso_compensation
        self.torso = None
        self.depth_guard = depth_guard
        self.elbow_consensus = elbow_consensus
        if recover_elbow and (robot_zero is not None or not {2, 3}.issubset(self.joints)):
            raise ValueError("Elbow recovery requires relative shoulder and elbow control")
        self.recover_elbow = recover_elbow
        self.recovery = ElbowRecovery()
        self.recovered = None
        self.audit_overlap = audit_overlap or recover_elbow
        self.quality = BoneQuality()
        self.depth_status = None
        self.shadow_elbow = None
        self.configured_floor = shoulder_floor
        self.adaptive_shoulder = adaptive_shoulder
        self.soft_return = soft_return
        self.interrupted = {}
        self.returned_at = {}
        self.stall_check_t = None
        self.stall = {}                 # motor -> (time, position) when it started lagging
        # Goals lead a motor by at most two steps, so at low speeds the lag never reaches
        # STALL_COUNTS: scale the threshold down with them.
        self.stall_counts = min(STALL_COUNTS, int(1.5 * self.max_step))
        self.blocked = {}               # motor -> position where it was found stuck
        self.block_left = {}            # motor -> since when it is away from there
        self.block_height = None        # how high the hand was when the base was found stuck
        self.widened = None             # when the base last got some of its room back; None: nothing to give back
        self.lift = None                # shoulder too heavy to go higher: dict(at, cap)
        self.volts = None               # lowest motor voltage in the last reading
        self.volt_low = 0               # readings in a row below VOLT_HOLD
        self.volt_hold = None           # paused for the supply: dict(since, good)
        self.volt_holds = []            # when recent pauses began
        self.volt_rest = None           # after a pause: dict(good), motion needs a rested supply
        self.strain_since = None        # shoulder pushing up over LIFT_STRAIN_MA since then
        self.last_watch = float("-inf") # last load reading in WAIT
        self.effort = None              # shoulder: (time, mean squared current in mA^2)
        self.tired = False              # effort was over TIRED_MA and is not yet below RESTED_MA
        self.fault = None               # latched: a new lock is required after a limit conflict
        self.tracking = "WAIT"          # per-frame evidence, separate from the engagement state
        self.telemetry = None
        self.resent = {}                # motor -> when its back-off goal was last sent
        self.filters = {n: AngleFilter(circular=(n == "base")) for n in NAMES}
        self.state, self.reason = "WAIT", "starting"
        self.zero = self.start = None
        self.steady = []
        self.last_frame = self.last_send = self.last_good = self.last_number = None
        self.present = None
        self.raised_at = float("-inf")  # when the shoulder was last sent higher or seen going up
        self.shoulder_low = None
        self.sag = 0
        self.note = None
        self.source, self.operator = {}, False
        # Absolute mode: with the robot's straight-arm encoder readings known, shoulder,
        # elbow and wrist copy the operator's actual angles (a bent elbow makes a bent robot
        # elbow), instead of changes from the start pose. The base stays relative.
        self.robot_zero = {int(k): v for k, v in robot_zero.items()} if robot_zero else None
        self.absolute = {m for m in (2, 3, 4) if self.robot_zero is not None}
        self.abs_limits = dict(ABSOLUTE_LIMITS, **(absolute_limits or {}))
        self.fusion = Fusion(base_depth=base_depth)
        self.base_band = float(base_band_deg if base_band_deg is not None else
                               BASE_BAND_DEG if base_depth else BASE_BAND_SKELETON_DEG)
        self.continuity = Continuity()
        self.resync = False
        self.catching_up = set()  # joints returning after a long gap: they move slowly
        self.joint_good = {}      # last time each joint had a usable reading
        self.base = None          # base heading the robot follows (after band and freeze)
        self.base_steady_since = None
        self.base_prev = None     # time of the last base update (for the slow settle)
        self.joining = {}         # joint -> recent readings, while a joint with no zero yet joins
        self.start_delay, self.not_before = start_delay, None
        # Beginner mode (guide.py): the arm starts, and goes on after a pause, only when told so.
        self.ask_go, self.go, self.go_until = False, False, -math.inf
        self.homing, self.home_until = None, None   # poses still to pass on the way to the start pose
        self.near_t = -math.inf         # when the operator was last measured at a working distance
        self.last_raw = None                       # the newest angles, for the guide
        self.view_verdicts = {}
        self.view_issue = None
        self.view_distance = None
        self.status = "WAIT | stand ~1.5 m back, hold your right arm still"

    # -- helpers -------------------------------------------------------------------------
    def _set(self, state, reason):
        self.state, self.reason = state, reason
        self.go = False                            # used up by the start, and by every pause and stop

    def give_go(self, until):
        """Beginner mode: the operator gave the sign. Only a waiting arm takes it, and only for a while."""
        if self.state == "WAIT":
            self.go, self.go_until = True, until

    def pause(self, reason):
        """Hold the arm where it is until the next start (guide.py: between two rounds)."""
        self.go = False                            # also if it is waiting already, after a loss
        if self.state == "LIVE":
            self._hold_here()
            self.steady = []
            self._set("WAIT", reason)

    def go_home(self):
        """Back to the start pose by itself, slowly: up, round, down. Then the next start maps the hand anew.

        Same limits, stall and voltage checks as following a hand. Right after a round (guide.py), the window warns. S stops
        it, and G lets it finish."""
        up, home = self.follow.over(self.goal, HOME_UP_M), self.follow.over(self.home, HOME_UP_M)
        self.homing = ([] if self.goal == self.home else [
            pose for pose in (up and {**up, 1: self.goal[1]}, home and {**home, 1: self.home[1]}) if pose]) + [dict(self.home)]
        self.home_until = None
        if self.last_send is None:
            self.last_send = self.clock()           # nothing was sent yet: right after the program starts
        if self.state != "STOPPED":
            if self.state == "LIVE":
                self._hold_here()
            self._set("HOME", "going to the start pose")

    def _home_target(self):
        """The pose to go to now, or None when it is there (or cannot get there)."""
        if self.home_until is None:
            self.home_until, self.home_seen = self.clock() + HOME_S, (None, 0.0)
        if self.goal != self.home_seen[0]:
            self.home_seen = dict(self.goal), self.clock()
        elif self.clock() - self.home_seen[1] > 0.4 and (len(self.homing) > 1 or all(
                abs(self.home[m] - self.goal[m]) <= HOME_NEAR for m in self.goal)):
            self.homing.pop(0)                      # a limit keeps it from a point on the way, or from the last degrees
            self.home_seen = None, 0.0
            low = self.model.points(self.present or self.goal)["palm"][1] < HOME_CLEAR_M
            if not low:
                self._forget_base()
            if self.homing and low and abs(self.home[1] - self.goal[1]) > HOME_TURN:
                self.homing, self.home_until = [dict(self.home)], -math.inf    # it cannot rise: do not sweep the bowl
        while self.homing and all(abs(self.homing[0][m] - self.goal[m]) <= (0 if len(self.homing) == 1 else 20)
                                  for m in self.goal):
            self.homing.pop(0)
            if self.model.points(self.present or self.goal)["palm"][1] >= HOME_CLEAR_M:
                self._forget_base()                 # up over the bowl: nothing found lower down keeps it from turning
        if self.homing and self.clock() < self.home_until:
            return self.homing[0]
        there = not self.homing
        self.homing, self.home_until = None, None
        self._hold_here()
        self.zero = self.start = None               # the next V sign sets where the hand is
        self.catching_up, self.resync, self.slow_start, self.steady = set(), False, False, []
        self._set("WAIT", "at the start pose" if there else "could not reach the start pose")
        return None

    def _positions(self):
        positions = self.bus.fast_positions()
        sample = getattr(self.bus, "telemetry", None)
        self.telemetry = sample if isinstance(sample, dict) else None
        if self.shoulder_low is None or positions[2] < self.shoulder_low:
            self.shoulder_low = positions[2]
        elif positions[2] > self.shoulder_low + 4:      # more than noise: it is going up
            self.shoulder_low, self.raised_at = positions[2], self.clock()
        return positions

    def _resting(self):
        """The loaded shoulder hangs on its goal, and is not on its way up to it."""
        return self.model is not None and self.clock() - self.raised_at > RAISED_S

    def _hold_here(self):
        """Stop any queued motion: command the motors to where they are now.

        If the read fails, the last reading (or the current goal) is used so that the
        stop command is still sent.
        """
        try:
            self.present = self._positions()
        except Exception:  # noqa: BLE001 - a failed read must not block the stop
            pass
        self.stall = {}  # lag before a stop is no evidence of contact after it
        if self.follow is not None:
            self.follow.still()
        source = self.present or self.goal
        # A motor already resting at its goal keeps that goal. Under gravity the shoulder sits a
        # few counts below its goal, so re-commanding the reading on every lost frame walked it
        # down (bench 2026-12-18: unused ID 002 went 969 -> 837 over 40 losses).
        # Under load it sags by more than that slack: in the 2026-12-23 17:34 run 13 lost frames took
        # it 14 deg down (1950 -> 1792). So the shoulder keeps its goal while resting on it: that
        # push carries the arm. Only one that was being raised a moment ago stops at the reading,
        # else it would go on rising after S. A tired one keeps its (already eased) goal always.
        resting = self.tired or self._resting()
        here = {m: self.goal[m] if abs(source[m] - self.goal[m]) <= HOLD_SLACK_COUNTS
                or (m == 2 and resting and 0 < self.goal[m] - source[m] <= self.stall_counts) else source[m]
                for m in self.goal}
        if self.model is not None and here[2] == source[2] < self.goal[2]:
            # Raised a moment ago: it stops here, but with the push that carries the arm. Without it the arm sank by
            # its sag each time: near the table, with the hand seen on and off, down to the board (replay of
            # 2026-12-24 19:48 and 20:46).
            here[2] = min(self.goal[2], source[2] + min(self.sag, self.stall_counts))
        # A stop never moves a motor: one already under the board line is held where it is
        # (not pushed further), rather than pulled back up to the line.
        here = {m: max(self.limits[m][0], min(self.limits[m][1], v)) for m, v in here.items()}
        if here != self.goal:
            self.bus.send_pose(here)
            self.goal = here

    def _record(self, captured, raw, verdicts, target, sent, skeleton, depth, distance):
        self.view_verdicts = dict(verdicts)
        self.view_distance = distance
        if self.log is None:
            return

        def r(d):
            return {k: (None if v is None else round(v, 2)) for k, v in (d or {}).items()}
        entry = dict(t=round(captured, 4), state=self.state, reason=self.reason, raw=r(raw),
                     skeleton=r(skeleton), depth=r(depth), source=self.source,
                     continuity=self.continuity.mode or None,
                     operator_z=None if distance is None else round(distance, 3), verdict=verdicts,
                     filtered={n: (None if f.value is None else round(f.value, 2)) for n, f in self.filters.items()},
                     goal=self.goal, target=target, sent=sent, present=self.present,
                     blocked=self.blocked or None, lift=self.lift, tired=self.tired or None, landing=self.landing or None, edge=self.edge or None,
                     effort_ma=None if self.effort is None else round(math.sqrt(self.effort[1])),
                     supply_v=self.volts, supply_hold=self.volt_hold is not None, tracking=self.tracking,
                     telemetry=self.telemetry, fault=self.fault, stall_check_t=self.stall_check_t,
                     blocked_bounds={m: self._bounds(m) for m in self.blocked})
        if self.torso_compensation:
            entry["torso_yaw"] = self.torso
        if self.depth_guard or self.audit_overlap or self.elbow_consensus:
            entry.update(depth_status=self.depth_status, shadow_elbow=self.shadow_elbow,
                         recovered_elbow=self.recovered)
        self.log(json.dumps(entry, separators=(",", ":"), default=str))

    def _try_engage(self, now):
        # The first start needs a steady pose (it defines the mapping). Resuming keeps the
        # mapping, so a few consistent frames are enough and the operator can keep moving.
        first = self.zero is None
        window_s, min_frames, spread_deg = ((STEADY_S, STEADY_MIN_FRAMES, STEADY_DEG) if first
                                            else (RESUME_S, RESUME_FRAMES, RESUME_DEG))
        self.steady = [(t, a) for t, a in self.steady if now - t <= window_s]
        if len(self.steady) < min_frames or now - self.steady[0][0] < window_s * (0.75 if first else 0.5):
            return
        zero = {}
        for n in NAMES:
            values = [a[n] for _, a in self.steady if a[n] is not None]
            if n in self.used and len(values) < len(self.steady):
                if first and n in self.required:
                    return       # the first start defines the mapping: every joint is needed
                # Resuming, or the base while the upper arm hangs straight down (no heading):
                # this joint rejoins later, on its own, starting from where it is then.
                values = []
            if not values:
                zero[n] = None
                continue
            base = values[0]
            rel = sorted(wrap(v - base) if n == "base" else v - base for v in values)
            # The upper-arm heading is the jumpiest reading, so it gets a wider window
            # than the other joints; otherwise it held up the start on the bench.
            limit = max(spread_deg, BASE_STEADY_DEG) if n == "base" else spread_deg
            if n in self.used and rel[-1] - rel[0] > limit:
                return
            zero[n] = base + rel[len(rel) // 2]  # median: one odd sample cannot set the zero
        self.present = self._positions()
        if not self._supply_rested(self.clock()):
            return
        if self.configured_floor is not None and self.present[2] < self.configured_floor:
            self._set("STOPPED", "shoulder below configured floor")
            return
        if any(abs(self.present[m] - self.goal[m]) > LAG_COUNTS for m in self.goal):
            self._set("STOPPED", "arm is away from its commanded pose")
            self.note = "STOPPED | arm is away from its commanded pose: check it, press G"
            return
        if self.zero is None:
            # First start: this pose of the operator corresponds to the robot's start pose,
            # for the whole run.
            for n in NAMES:
                self.filters[n].reset(zero[n])
            self.zero = zero
            self.start = dict(self.goal)
            if self.follow is not None:
                self.follow.reset()
            self.resync = False
        else:
            # Resuming: keep the same correspondence (re-zeroing here used to shift it by
            # up to 47 deg and pin joints at their limit). The arm catches up slowly.
            for n in NAMES:
                value = zero[n]  # None: not seen now; it rejoins (slowly) when it reappears
                if value is not None and n == "base" and self.zero.get(n) is not None:
                    value = self.zero[n] + wrap(value - self.zero[n])
                if value is not None and self.zero.get(n) is None:
                    self.zero[n] = value  # first time this angle is seen: it starts here
                # The palm needs a direction. Not seen now is not "as at the start": on 2026-12-25 16:29 the base
                # swept back from +57 deg through the bowl. It keeps the last one, and a far reading must repeat.
                if value is not None or n != "base" or self.follow is None:
                    self.filters[n].reset(value)
            self.resync = True
            if self.follow is not None:
                self.follow.lost()
        self.base = self.filters["base"].value
        self.base_steady_since, self.base_prev = None, None
        self.joining = {}
        self.stall = {}
        self.volt_low, self.volt_hold = 0, None
        self.strain_since = None  # self.lift stays: a pause does not make the arm lighter
        self.recovery = ElbowRecovery()
        self.interrupted.clear()
        self.returned_at.clear()
        self.joint_good = {n: (now if zero.get(n) is not None else float("-inf")) for n in NAMES}
        self.slow_start = self.slow_start and not first
        if first:
            # Only absolute joints have somewhere to travel: to the operator's actual angles.
            self.catching_up = {NAMES[m - 1] for m in self.joints if m in self.absolute}
            if self.follow is not None and not self.follow.starts_well(self.start):
                self.catching_up = set(self.used)      # the palm first comes into its range, slowly
                self.slow_start = True
        else:
            self.catching_up = {n for n in self.used if zero.get(n) is not None}
        self.resync = bool(self.catching_up)
        self._set("LIVE", "engaged" if not self.resync else "resumed")
        self.last_send = self.clock()
        self.last_good = now

    def _bounds(self, m):
        low, high = self.limits[m]
        if m not in self.absolute:
            low = max(low, self.home[m] - self.ranges[m])
            high = min(high, self.home[m] + self.ranges[m])
        return max(low, self.floor[m]), min(high, self.ceiling[m])

    def _check_stall(self, now):
        """Stop pushing a motor that lags its goal without moving (it is against something).

        Two tiers: a lag over stall_counts for STALL_S, or over STALL_LIGHT_COUNTS for
        STALL_LIGHT_S. Lag can indicate either contact or load. Back off and
        cap that direction, or latch a stop if the retreat has no valid range.
        The shoulder pushing upward is handled by _check_lift instead.
        """
        self._track_effort(now)
        self._forget_blocks(now)
        for m in self.joints:
            gap = self.goal[m] - self.present[m]
            # Retry a lost retreat only while the lag is small. Never reissue a
            # large pushing command just before declaring a travel conflict.
            if (m in self.blocked and 0 < abs(gap) <= STALL_LIGHT_COUNTS
                    and abs(self.present[m] - self.blocked[m]) <= STALL_MOVED
                    and now - self.resent.get(m, float("-inf")) >= STALL_RESEND_S):
                self.bus.send_pose(dict(self.goal))
                self.resent[m] = now
            if m == 2:
                if gap > 0:
                    self._check_lift(gap, now)
                    if self.fault:
                        return
                    continue
                self.strain_since = None
            if abs(gap) <= STALL_LIGHT_COUNTS:
                self.stall.pop(m, None)
                continue
            since = self.stall.get(m)
            direction = 1 if gap > 0 else -1
            if since is None or since[2] != direction or abs(self.present[m] - since[1]) > STALL_MOVED:
                self.stall[m] = (now, self.present[m], direction)  # moving, or a new push
                continue
            waited = now - since[0]
            if not (waited >= STALL_LIGHT_S or (abs(gap) > self.stall_counts and waited >= STALL_S)):
                continue
            self._retreat(m, now)
            if self.fault:
                return

    def free(self):
        """Key H (guide.py): forget what stopped a motor, rise and go back to the start pose. Also when it stands where
        it cannot get away from. After S it still waits for G. A fault stays one."""
        if self.fault is not None:
            return
        self._forget_base()
        for m in (3, 4):
            if m in self.blocked:
                self.floor[m], self.ceiling[m] = -(1 << 31), 1 << 31
                del self.blocked[m]
                self.block_left.pop(m, None)
        self.stall.clear()
        self.go_home()

    def _forget_base(self):
        if 1 in self.blocked:
            del self.blocked[1]
            self.block_left.pop(1, None)
            self.widened = self.clock()

    def _forget_blocks(self, now):
        if self.widened is not None:
            more = int(FORGET_DEG_S * min(.2, max(0.0, now - self.widened)) * 4096 / 360)
            self.floor[1], self.ceiling[1], self.widened = self.floor[1] - more, self.ceiling[1] + more, now
            if self.floor[1] <= self.limits[1][0] and self.ceiling[1] >= self.limits[1][1]:
                self.widened = None
        for m in (1, 3, 4):
            if self.follow is None or m not in self.blocked:
                self.block_left.pop(m, None)
                continue
            over = (m == 1 and self.block_height is not None
                    and self.model.height(self.present) > self.block_height + FORGET_UP_M)
            if not over and abs(self.present[m] - self.blocked[m]) < FORGET_COUNTS:
                self.block_left.pop(m, None)
            elif over or now - self.block_left.setdefault(m, now) >= FORGET_S:
                if m == 1:
                    self.widened = now
                else:
                    self.floor[m], self.ceiling[m] = -(1 << 31), 1 << 31      # as at the start; only 2 has a floor
                del self.blocked[m]
                self.block_left.pop(m, None)

    def _track_effort(self, now):
        current = ((self.telemetry or {}).get(2) or {}).get("current_ma")
        if current is None or 2 not in self.joints:
            return
        if self.effort is None:
            self.effort = (now, 0.0)
        before, mean = self.effort
        # Time without readings (stopped) counts as 1 s at most: nobody saw the motor rest.
        mean += (current ** 2 - mean) * (1 - math.exp(-max(0.0, min(1.0, now - before)) / EFFORT_S))
        self.effort = (now, mean)
        self.tired = mean > (RESTED_MA if self.tired else TIRED_MA) ** 2

    def _watch_waiting(self, now):
        """In WAIT nothing moves, but a stretched arm still loads the shoulder: let it give way."""
        if 2 not in self.joints or now - self.last_watch < 0.1:
            return
        self.last_watch = now
        self.present = self._positions()
        self._track_effort(now)
        gap = self.goal[2] - self.present[2]
        if gap > 0:
            self._check_lift(gap, now)
        else:
            self.strain_since = None

    def _check_lift(self, gap, now):
        """Limit how hard the shoulder pushes upward, without calling its load an obstacle."""
        here = self.present[2]
        if self.lift is not None and not self.tired and here > self.lift["at"] + STALL_MOVED:
            self.lift = None  # it got higher after all (e.g. the elbow folded in)
        if self.lift is not None and now - self.resent.get(2, float("-inf")) >= STALL_RESEND_S:
            # Goal writes are not acknowledged: a lost one would leave the harder push active.
            self.bus.send_pose(dict(self.goal))
            self.resent[2] = now
        # Pushing hard for long heats the motor, moving or not. A high current at a small lag can
        # mean a lost goal write, so easing off also sends the goal again.
        current = ((self.telemetry or {}).get(2) or {}).get("current_ma")
        if gap <= STALL_LIGHT_COUNTS if current is None else abs(current) < (
                TIRED_STRAIN_MA if self.tired else LIFT_STRAIN_MA):
            self.strain_since = None
        elif self.strain_since is None:
            self.strain_since = now
        elif now - self.strain_since >= (TIRED_STRAIN_S if self.tired else LIFT_STRAIN_S):
            self._cap_lift(here, STALL_LIGHT_COUNTS, now)
            self.strain_since = None
            return
        if self.tired and (self.lift is None or self.lift["cap"] - self.lift["at"] > STALL_LIGHT_COUNTS):
            self._cap_lift(here, STALL_LIGHT_COUNTS, now)
            return
        lead = max(STALL_LIGHT_COUNTS, self.stall_counts)
        since = self.stall.get(2)
        if gap < lead:  # the goal is never commanded further ahead than `lead`
            self.stall.pop(2, None)
        elif since is None or since[2] != 1 or abs(here - since[1]) > STALL_MOVED:
            self.stall[2] = (now, here, 1)
        elif now - since[0] >= STALL_S:
            self._cap_lift(here, lead, now)

    def _supply_low(self, now):
        """Track the supply voltage. True while motion must pause to let it recover."""
        values = [x["voltage_v"] for x in (self.telemetry or {}).values() if x.get("voltage_v")]
        self.volts = min(values) if values else None
        if self.volts is None:
            return self.volt_hold is not None
        self.volt_low = self.volt_low + 1 if self.volts < VOLT_HOLD else 0
        hold = self.volt_hold
        if hold is None:
            if self.volt_low < 2 and self.volts >= VOLT_NOW:
                return False
            self.volt_hold = dict(since=now, good=None)
            self.volt_rest = dict(good=None)
            self.volt_holds = [t for t in self.volt_holds if now - t <= VOLT_WINDOW_S] + [now]
            if len(self.volt_holds) >= VOLT_HOLDS:
                self._supply_stop()
            return True
        if self.volts < VOLT_SLOW:
            hold["good"] = None
            if now - hold["since"] >= VOLT_DEAD_S:
                self._supply_stop()
            return True
        if hold["good"] is None:
            hold["good"] = now
        if now - hold["good"] < VOLT_REST_S:
            return True
        self.volt_hold = self.volt_rest = None
        # Return to the operator's pose slowly: a rush would pull the voltage down again.
        self.catching_up |= {n for n in self.used if self.zero.get(n) is not None}
        self.resync = bool(self.catching_up)
        return False

    def _supply_rested(self, now):
        """After a voltage pause, WAIT (also via G or R) may not move before the supply is back."""
        if self.volt_rest is None:
            return True
        values = [x["voltage_v"] for x in (self.telemetry or {}).values() if x.get("voltage_v")]
        self.volts = min(values) if values else None
        if self.volts is None or self.volts < VOLT_SLOW:
            self.volt_rest["good"] = None
            self.view_issue = f"Low supply voltage {self.volts or 0:.1f} V: check the battery"
            return False
        if self.volt_rest["good"] is None:
            self.volt_rest["good"] = now
        if now - self.volt_rest["good"] < VOLT_REST_S:
            return False
        self.volt_rest = None
        return True

    def _supply_stop(self):
        self._set("STOPPED", f"supply voltage low ({self.volts:.1f} V)")
        self.note = f"STOPPED | {self.reason}: charge the battery or check the power cable"
        self.volt_hold, self.volt_holds, self.volt_low = None, [], 0

    def _supply_scale(self):
        """1 at a healthy voltage, down to 0.2 at VOLT_HOLD."""
        if self.volts is None:
            return 1.0
        return max(0.2, min(1.0, 0.2 + 0.8 * (self.volts - VOLT_HOLD) / (VOLT_SLOW - VOLT_HOLD)))

    def _hold_light(self, now):
        """Stop motion with no more push than a normal hold (the shoulder keeps carrying its load).

        The pose is chosen once per pause: following a sagging arm would walk it down.
        """
        self.stall = {}
        if self.volt_hold is not None and self.volt_hold.get("held"):
            if now - self.resent.get("supply", float("-inf")) >= STALL_RESEND_S:
                self.bus.send_pose(dict(self.goal))  # writes are not acknowledged
                self.resent["supply"] = now
            return
        if self.volt_hold is not None:
            self.volt_hold["held"] = True
        self.resent["supply"] = now
        pose = dict(self.present)
        if self.goal[2] > pose[2]:
            # Resting under load it keeps its goal: less push at every pause would walk it down.
            keep = self._resting() and self.goal[2] - pose[2] <= self.stall_counts
            pose[2] = self.goal[2] if keep else min(self.goal[2], pose[2] + STALL_LIGHT_COUNTS)
        pose = {m: max(self.limits[m][0], min(self.limits[m][1], v)) for m, v in pose.items()}
        pose = {m: self.goal[m] if abs(self.goal[m] - self.present[m]) <= STALL_LIGHT_COUNTS else v
                for m, v in pose.items()}
        self.bus.send_pose(pose)
        self.goal = pose
        verify = getattr(self.bus, "verify_hold", None)
        if self.state == "STOPPED" and verify is not None:
            # Nothing is polled or sent again once stopped: be sure that this write arrived.
            for attempt in range(3):
                try:
                    verify(pose)
                    break
                except Exception:  # noqa: BLE001 - the last failure ends the run (exit hold)
                    if attempt == 2:
                        raise
                    self.bus.send_pose(pose)

    def _inside(self, step):
        """Keep the goal within the arm model's limits. The hand slides along them."""
        self.edge = []
        if self.model is None:
            return step
        # The arm hangs below the shoulder's goal by its sag (1.5 deg in the 17:34 run, which put the
        # hand 8 mm lower than the limit): judge the poses it will really have.
        # While it is being raised the gap is not sag but the way still to go: the last sag stays.
        gap = 0 if self.present is None else max(0, min(self.stall_counts, self.goal[2] - self.present[2]))
        self.sag = sag = gap if self._resting() else min(gap, self.sag)
        real = lambda pose: {**pose, 2: pose[2] - sag}
        inside = self.model.limit(real(self.goal), real(step))
        inside = {**inside, 2: inside[2] + sag}
        if inside != step:
            self.edge = self.model.blocked(real(step))
        return inside

    def _on_the_way(self, step):
        """Shorten a step whose joints could pass too low in between, one being faster than another.

        In a replay (15:32 run) goals 2.2 and 4.1 cm above the table had the hand at 0.2 cm for a
        moment. Every mix of where the joints are and where they are sent must be clear."""
        if self.model is None or self.present is None:
            return step
        # Also clear of the arm's own base, and not further out than the shoulder can lift: with the
        # elbow ahead of a slow shoulder the palm went 3 cm beyond that. Outside a limit already: only
        # ways that do not go further outside.
        now = self.model.margins(self.present)
        least = {"table": min(ON_THE_WAY, now["table"] - 0.0005), "base": min(0.001, now["base"]),
                 "reach": min(0.001, now["reach"])}

        def rooms(pose):
            pairs = [{self.present[m], pose[m], (self.present[m] + pose[m]) // 2} for m in (2, 3, 4)]
            for a in pairs[0]:
                for b in pairs[1]:
                    for c in pairs[2]:
                        yield self.model.margins({1: 0, 2: a, 3: b, 4: c})

        def clear(pose):
            return all(room[name] >= v for room in rooms(pose) for name, v in least.items())

        if clear(step):
            return step
        allowed = lambda pose: self.model.allowed(pose, self.goal)
        if not clear(self.goal):
            # Even what was sent before is not clear on its way: stop elbow and wrist where they are.
            hold = {**self.goal, 3: self.present[3], 4: self.present[4]}
            if clear(hold):
                return hold
            # Nor is that. Too low and too far out at once, every joint alone makes one of them worse, and
            # the arm could never leave. Table and base stay as they are at worst; too far out only costs
            # load, so for the way back it may be a little further.
            now = list(rooms(self.goal))
            least = {name: min(v, min(room[name] for room in now)) for name, v in least.items()}
            least["reach"] -= RECOVER_REACH_M
            allowed = lambda pose: True             # rooms() covers this pose itself too
            if clear(step):
                return step
        floor = min(self.model.height(self.goal), self.model.height(step)) - 0.001      # nor down faster
        fits = lambda pose: (self.model.height(pose) >= floor and allowed(pose)
                             and clear(pose))
        # Joint by joint, the one that lifts most first. Shortening all alike stopped every lift near
        # the table: levelling the hand dips the fingertips until the shoulder is up (17:55 run).
        pose = {**self.goal, 1: step[1]}
        order = sorted((2, 3, 4), key=lambda m: -self.model.height({**self.goal, m: step[m]}))
        for m in order:
            start, end = pose[m], step[m]
            if fits({**pose, m: end}):
                pose[m] = end
                continue
            low, high = 0.0, 1.0
            for _ in range(5):
                middle = (low + high) / 2
                low, high = (middle, high) if fits({**pose, m: start + round((end - start) * middle)}) else (low, middle)
            pose[m] = start + round((end - start) * low)
        return pose

    def _land(self, step, dt):
        """Shorten a step that brings the hand down too fast. The base turns freely."""
        self.landing = False
        if self.model is None:
            return step
        height = self.model.height
        # From where the arm is, if that is lower than its goal: a sagging arm counts as low.
        before, after = min(height(self.goal), height(self.present)), height(step)
        room = max(0.0, before - self.model.clear)
        allowed = min((LAND_SPEED + min(1.0, room / SLOW_ABOVE) * (FALL_SPEED - LAND_SPEED)) * dt, room)
        start = height(self.goal)
        if after >= start or after >= before - allowed:
            return step
        self.landing = True
        low, high = 0.0, 1.0             # the largest part of the step that is still allowed
        part = lambda k: {m: v if m == 1 else self.goal[m] + int((v - self.goal[m]) * k) for m, v in step.items()}
        for _ in range(8):
            middle = (low + high) / 2
            if height(part(middle)) >= min(start, before - allowed):
                low = middle
            else:
                high = middle
        return part(low)

    def _cap_lift(self, here, lead, now):
        """Keep the shoulder's goal at most `lead` counts above where it is."""
        cap = here + lead
        if self.model is not None and self.model.height(self.present) < self.model.clear + 0.01:
            cap = max(cap, self.goal[2])       # giving way here would lay the hand on the table
        low, _ = self._bounds(2)
        if cap < low and lead <= STALL_LIGHT_COUNTS:
            cap = low  # only easing off: the lowest allowed goal is as far as it goes
        elif cap < low:
            # Stuck well below its lowest allowed goal: easing off would need a goal below the
            # board line, so stop for good (G and R do not clear it).
            self._conflict(2, low, cap)
            return
        self.lift = dict(at=here, cap=cap)
        self.stall.pop(2, None)   # strain_since runs on: resetting it here every STALL_S kept it from ever easing off
        pose = dict(self.goal)
        pose[2] = max(self.limits[2][0], min(self.limits[2][1], min(pose[2], cap)))
        self.bus.send_pose(pose)
        self.goal = pose
        self.resent[2] = now

    def _conflict(self, m, low, high):
        """No goal both allowed and safe: hold every axis at its reading and latch a stop."""
        here = self.present[m]
        self.fault = dict(motor=m, measured=here, previous_goal=self.goal[m],
                          proposed_low=low, proposed_high=high)
        self.blocked[m] = here
        self._set("STOPPED", f"ID {m:03} travel conflict")
        self.note = f"STOPPED | {self.reason}. Check load and travel before restarting."
        self.stall.clear()
        pose = {j: max(self.limits[j][0], min(self.limits[j][1], v))
                for j, v in self.present.items()}
        self.bus.send_pose(pose)
        self.goal = pose
        verify = getattr(self.bus, "verify_hold", None)
        if verify is not None:
            verify(pose)

    def _retreat(self, m, now):
        """Apply an observed stall, independent of the timer that detected it."""
        gap = self.goal[m] - self.present[m]
        here = self.present[m]
        low, high = self._bounds(m)
        if gap < 0:
            low = max(low, here + STALL_BACKOFF)
        else:
            high = min(high, here - STALL_BACKOFF)
        if low >= high:
            # No room to retreat. Do not push through the board or discard
            # a previously detected obstacle. Hold all axes at the reading.
            self._conflict(m, low, high)
            return
        if gap < 0:
            self.floor[m] = max(self.floor[m], here + STALL_BACKOFF)
        else:
            self.ceiling[m] = min(self.ceiling[m], here - STALL_BACKOFF)
        self.blocked[m] = here
        if m == 1:
            self.widened = None
            self.block_height = self.model.height(self.present) if self.model is not None else None
        self.stall.pop(m, None)
        pose = dict(self.goal)
        pose[m] = max(self.floor[m], min(self.ceiling[m], here))
        pose[m] = max(self.limits[m][0], min(self.limits[m][1], pose[m]))
        self.bus.send_pose(pose)
        self.goal = pose
        self.resent[m] = now

    def _join(self, n, sample, now):
        """Zero for a joint joining late, once its readings have been steady, else None."""
        recent = [(t, v) for t, v in self.joining.get(n, []) if now - t <= STEADY_S] + [(now, sample)]
        self.joining[n] = recent
        if len(recent) < STEADY_MIN_FRAMES or now - recent[0][0] < STEADY_S * 0.75:
            return None
        first = recent[0][1]
        rel = sorted(wrap(v - first) if n == "base" else v - first for _, v in recent)
        if rel[-1] - rel[0] > (max(STEADY_DEG, BASE_STEADY_DEG) if n == "base" else STEADY_DEG):
            return None
        del self.joining[n]
        return first + rel[len(rel) // 2]

    def _update_base(self, now):
        """Base heading with a band: small drift is ignored, a steady offset closes slowly.

        Until 2026-12-16 the base also froze while the elbow bent faster than 30 deg/s,
        because the shoulder->wrist heading turned with the elbow. The heading now comes
        from the upper arm, which an elbow bend does not move, and in a replay of the five
        bench runs the freeze held the base for ~40% of the time, so the robot base
        often went the other way from the operator's arm.
        """
        heading = self.filters["base"].value
        if heading is None:
            return
        dt = now - self.base_prev if self.base_prev is not None else 0.0
        self.base_prev = now
        if self.base is None:
            self.base = heading
            return
        gap = heading - self.base  # the base filter is unwrapped: no +-180 flips
        if abs(gap) > self.base_band:
            excess = gap - math.copysign(self.base_band, gap)
            self.base += excess
            gap -= excess
            if abs(excess) > 0.5:  # a real move; the filter's last creep does not restart the wait
                self.base_steady_since = None
                return
        if abs(gap) > 0.5:
            if self.base_steady_since is None:
                self.base_steady_since = now
            elif now - self.base_steady_since >= BASE_SETTLE_S:
                self.base += math.copysign(min(abs(gap), BASE_SETTLE_DEG_S * min(dt, STEP_DT_MAX)), gap)

    def _target_by_hand(self, fresh):
        """All joints together, for the palm; none moves unless the hand's place is known."""
        if not {"shoulder", "elbow"} <= fresh or any(self.zero.get(n) is None for n in ("shoulder", "elbow")):
            self.follow.still()
            return dict(self.goal)
        target = self.follow.target(self.start, self.zero, {n: f.value for n, f in self.filters.items()},
                                    self.signs[1], min(STEP_DT_MAX, self.clock() - self.last_send), self.fingers,
                                    self.grip, self.goal, self.present)
        if target is None:
            return dict(self.goal)
        return {m: int(max(self._bounds(m)[0], min(self._bounds(m)[1], v))) for m, v in target.items()}

    def _target(self, fresh=None, recovery=None):
        if self.follow is not None:
            return self._target_by_hand(set(self.used) if fresh is None else fresh)
        target = {}
        for motor, name in zip(MOTORS, NAMES):
            value = self.base if name == "base" else self.filters[name].value
            if name == "elbow" and recovery is not None:
                value = recovery
            if (motor not in self.joints or value is None or self.zero.get(name) is None
                    or (fresh is not None and name not in fresh)):
                target[motor] = self.goal[motor]
                continue
            low, high = self.limits[motor]
            if motor in self.absolute:
                angle = self.gains[motor] * value
                lo, hi = self.abs_limits[motor]
                angle = max(lo, min(hi, angle))
                goal = self.robot_zero[motor] + self.signs[motor] * angle * COUNTS_PER_DEG
                goal = max(self.floor[motor], min(self.ceiling[motor], goal))
                target[motor] = int(max(low, min(high, round(goal))))
                continue
            change = value - self.zero[name]  # filters are unwrapped, so no +-180 flip
            if abs(change) < DEADBAND_DEG:
                change = 0.0
            delta = self.signs[motor] * self.gains[motor] * change * COUNTS_PER_DEG
            if motor == 2 and self.adaptive_shoulder and delta < 0:
                # Fit 40 degrees of human motion into the available downward travel.
                # Never amplify a configured gain. Re-evaluate after a stall back-off.
                bottom = max(low, self.floor[2], self.home[2] - self.ranges[2])
                available = max(0, self.start[2] - bottom)
                delta = max(delta, -available * abs(change) / 40.0)
            goal = self.start[motor] + delta
            home = self.home[motor]
            goal = max(home - self.ranges[motor], min(home + self.ranges[motor], goal))
            goal = max(self.floor[motor], min(self.ceiling[motor], goal))
            target[motor] = int(max(low, min(high, round(goal))))
        return target

    # -- main entry ----------------------------------------------------------------------
    @staticmethod
    def measure(frame):
        """(skeleton angles, depth angles, operator distance) for one tracker frame."""
        arm = frame.get("human_arm") or {}
        return (world_angles(arm.get("world_points"), arm.get("points")), depth_angles(frame),
                operator_distance(frame))

    def frame(self, frame, key, captured, now):
        self.telemetry = self.stall_check_t = None
        self.continuity.mode = {}
        self.tracking = "HOLD"
        if self.fault is not None:
            self.tracking = "STOPPED"
            self.source = {}
            self.depth_status = self.shadow_elbow = self.recovered = None
            self._record(captured, {}, {}, None, None, {}, {}, None)
            return
        # Keys first: a repeated camera frame must never swallow S or G.
        if key in (ord("s"), ord("S")) and self.state != "STOPPED":
            self._set("STOPPED", "operator pressed S")
            self.note = None
            self._hold_here()
        elif key in (ord("g"), ord("G")) and self.state == "STOPPED":
            self._set("HOME" if self.homing else "WAIT", "G pressed")
            self.home_until = None
            self.steady, self.note = [], None
        elif key in (ord("r"), ord("R")) and not self.absolute:
            # New operator: after the walk-in delay, their steady pose maps to where the robot
            # is now (no jump). Range limits, floor and blocked joints still come from the lock.
            # Not in absolute mode (the new person's actual angles would move the arm), and a
            # stop stays a stop: after S, R only re-maps and G still has to resume.
            self._hold_here()
            if self.fusion.base is not None:
                self.fusion.base.reset()
            if self.follow is not None:
                self.place.reset()              # another shoulder
            self.zero = self.start = None
            self.catching_up, self.resync = set(), False
            self.not_before = None
            self.steady = []
            if self.state == "STOPPED":
                self.note = "STOPPED | new operator: press G to start"
            else:
                self._set("WAIT", "R pressed: recalibrate")
                self.note = None

        number = frame.get("depth", {}).get("color_frame_number")
        if number is not None and number == self.last_number:
            self.view_verdicts = {}
            self.view_issue = "Camera frame repeated"
            # Same camera frame twice: not new evidence, but a stuck camera must still end LIVE.
            if self.state == "LIVE" and captured - self.last_good > HOLD_TO_WAIT:
                self._set("WAIT", "camera repeats the same frame")
                self.steady = []
                self._hold_here()
            return
        self.last_number = number
        gap = self.last_frame is not None and not 0 < captured - self.last_frame <= MAX_GAP
        dt = FRAME_S if gap or self.last_frame is None else min(captured - self.last_frame, FRAME_S)
        self.last_frame = captured
        fresh = not gap and self.clock() - captured <= MAX_GAP

        skeleton, depth, distance = self.measure(frame) if fresh else (None, {}, None)
        self.view_issue = None if fresh else "Camera frame delayed"
        if fresh and (frame.get("human_arm") or {}).get("operator") == "other person":
            self.view_issue = "Someone else in view is ignored. New operator: press R"
        self.depth_status = self.shadow_elbow = self.recovered = None
        reach = mapped_overlap = extension = None
        checked_depth = None
        if fresh and (self.depth_guard or self.audit_overlap or self.elbow_consensus):
            arm = frame.get("human_arm") or {}
            points = arm.get("points") or {}
            visible = (skeleton or {}).get("elbow") is not None
            in_view = distance is not None and OPERATOR_Z[0] <= distance <= OPERATOR_Z[1]
            self.depth_status = self.quality.inspect(points, visible and in_view)
            if (self.elbow_consensus and self.state == "LIVE" and visible and in_view
                    and self.depth_status == "ok" and self.view_verdicts.get("elbow") == "ok"
                    and captured - self.joint_good.get("elbow", float("-inf")) <= 0.2):
                checked_depth = depth_angles({"human_arm": {"points": points}}).get("elbow")
            if (self.audit_overlap and in_view and not visible and self.depth_status in ("ok", "length")
                    and overlapped(points) == {"elbow", "wrist"} and "elbow" in depth):
                # Keep overlap evidence separate from measured tracking and fusion.
                world = world_angles(arm.get("world_points")) or {}
                current = depth_angles({"human_arm": {"points": points}})
                if world.get("elbow") is not None and "elbow" in current:
                    camera = current["elbow"]
                    mapped = calibrated_elbow(world["elbow"])
                    mapped_overlap = mapped
                    reach = reach_angle(self.quality.history, points)
                    if self.depth_status == "length":
                        extension = self.recovery.near_extension(points, mapped, camera, depth["elbow"])
                    if (self.depth_status == "ok" and abs(mapped - camera) <= 15
                            and abs(camera - depth["elbow"]) <= 12):
                        self.shadow_elbow = round((mapped + camera) / 2, 2)
        in_range = distance is not None and OPERATOR_Z[0] <= distance <= OPERATOR_Z[1]
        usable = depth if in_range else {k: v for k, v in depth.items() if k != "base"}
        if self.follow is not None:
            raw = self.place(frame, captured) if fresh else None
            self.fingers = openness(frame) if fresh else None
            self.grip = finger_grip(frame) if fresh else None
            self.source = {n: "depth" for n in FUSED + ("base",) if (raw or {}).get(n) is not None}
        else:
            raw, self.source = self.fusion(skeleton, usable, checked_depth=checked_depth, dt=dt)
        self.last_raw = raw
        # Keep skeleton.base in the camera frame for offline comparison. Correct
        # before collecting the neutral window, using the same frame as arm_heading.
        self.torso = None
        if self.torso_compensation and fresh:
            self.torso = self.torso_tracker.update((frame.get("human_arm") or {}).get("world_points"), captured)
        if self.torso_compensation and raw is not None and raw["base"] is not None:
            raw["base"] = (None if self.torso is None else
                           wrap(raw["base"] - self.torso_compensation * self.torso))
        # After the torso correction: holding the camera-frame heading while the torso keeps
        # turning would look like an arm move.
        if self.state == "LIVE":
            raw, self.source = self.continuity(raw, self.source, captured)
        else:
            self.continuity.reset()  # WAIT/STOPPED: calibration and resume use fresh readings
        # To start, the D455 must see the operator at a working distance. While live, a
        # missing depth reading is fine (the skeleton carries on); only a measured
        # distance outside the range stops the motion.
        if distance is not None:
            self.near_t = captured if in_range else -math.inf
        # Dark clothes give no depth in every other frame: at 21:23 on 2026-12-24 that started the steady
        # window over and over, and three V signs in a row led to nothing.
        self.operator = (distance is None or in_range) if self.state == "LIVE" else (
            in_range or (distance is None and fresh and captured - self.near_t <= DISTANCE_KEEP_S))

        # Long loss of every joint is decided before this frame can count as tracking.
        if self.state == "LIVE" and captured - self.last_good > HOLD_TO_WAIT:
            self._set("WAIT", "tracking lost > 1 s")
            self.steady = []
            self._hold_here()

        if fresh and not self.operator:
            self.view_issue = "Move into the 0.7-2.5 m tracking zone"
        elif fresh and raw is None:
            self.view_issue = "Bring your right arm into view"
        elif fresh and any(raw.get(n) is None for n in self.used):
            points = (frame.get("human_arm") or {}).get("points") or {}
            if self.follow is None and overlapped(points).intersection(self.used):
                self.view_issue = "Separate shoulder, elbow and wrist in view"
            elif (points.get("Right_Elbow") or {}).get("image_issue") == "low_presence":
                self.view_issue = "Elbow uncertain. Move it away from your torso"
            elif (points.get("Right_Elbow") or {}).get("image_issue") == "low_visibility":
                self.view_issue = "Bring your right elbow into view"
            elif "base" in self.used and raw.get("base") is None and self.torso_compensation and self.torso is None and skeleton.get("base") is not None:
                self.view_issue = "Keep shoulders and hips facing the camera"
            elif "base" in self.used and raw.get("base") is None and raw.get("shoulder") is not None:
                self.view_issue = "Lift your upper arm away from your side"
            else:
                self.view_issue = "Keep your full right arm in view"
        seen = {n: raw is not None and self.operator and raw[n] is not None for n in NAMES}
        verdicts, fresh_joints = {}, set()
        if self.state == "LIVE":
            # Each joint follows on its own: a hidden wrist (bench 2026-12-12: ~960 of 5181
            # frames) holds base, elbow and wrist but no longer stops the shoulder too.
            for n in NAMES:
                if not seen[n]:
                    if self.soft_return:
                        self.interrupted.setdefault(n, captured)
                    self.filters[n].update(None)
                    self.joining.pop(n, None)
                    continue
                if self.zero.get(n) is None:
                    # First reading of a joint that was not seen at the start (e.g. the base
                    # while the upper arm hung down). Its zero is set once, from a steady
                    # window, so one stray frame cannot offset it for the rest of the run.
                    value = self._join(n, raw[n], captured)
                    if value is None:
                        continue  # still settling: the joint holds
                    self.interrupted.pop(n, None)
                    self.zero[n] = value
                    self.filters[n].reset(value)
                    if n == "base":
                        self.base = value
                    self.joint_good[n] = captured
                    fresh_joints.add(n)
                    continue
                verdict = self.filters[n].check(raw[n], dt)
                if n in self.used:
                    verdicts[n] = verdict
                if verdict != "ok":
                    self.filters[n].update(raw[n], dt)  # remembered as a suspect; joint holds
                    continue
                lost = self.interrupted.pop(n, None)
                elapsed = captured - self.joint_good.get(n, captured)
                if elapsed > HOLD_TO_WAIT:
                    # Back after a long gap: start this joint's filter from here (keeping the
                    # mapping) and let it catch up slowly.
                    value = raw[n]
                    if n == "base" and self.zero.get(n) is not None:
                        value = self.zero[n] + wrap(value - self.zero[n])
                    self.filters[n].reset(value)
                    if n == "base":
                        self.base = value
                    self.catching_up.add(n)
                else:
                    if lost is not None and captured - lost >= 0.1:
                        # AngleFilter already confirms large jumps. Ramp only the
                        # returning joint, without discarding valid tracking frames.
                        self.returned_at[n] = captured
                    previous = self.filters[n].value
                    self.filters[n].update(raw[n], dt, SMOOTHING if self.follow is None else FOLLOW_MIX)
                    if self.depth_guard and n == "elbow" and self.source.get(n) == "fused":
                        self.filters[n].value = damp_elbow(
                            previous, self.filters[n].value, elapsed, self.depth_status)
                self.joint_good[n] = captured
                fresh_joints.add(n)
            if "base" in fresh_joints:
                self._update_base(captured)
            if self.follow is not None:
                verdicts["wrist"] = "ok" if verdicts.get("elbow") == verdicts.get("shoulder") == "ok" else "missing"
        tracked_all = all(seen[n] for n in self.required)
        tracked = bool(fresh_joints & set(self.used)) if self.state == "LIVE" else tracked_all
        if self.follow is not None and self.state == "LIVE":
            tracked = {"shoulder", "elbow"} <= fresh_joints     # else the hand's place is not known
        if self.audit_overlap and self.state == "LIVE" and 3 in self.joints:
            if "elbow" in fresh_joints:
                self.recovery.observe(captured, self.filters["elbow"].value, points)
            elif (self.operator and "shoulder" in fresh_joints and self.zero.get("elbow") is not None
                  and "elbow" not in self.catching_up and self.robot_zero is None):
                self.recovered = self.recovery.estimate(
                    captured, self.shadow_elbow if extension is None else extension, reach, mapped_overlap)
            else:
                self.recovery.pending = None
        if tracked:
            self.last_good = captured

        if self.not_before is None:
            self.not_before = captured + self.start_delay
        target = sent = None
        if self.state == "WAIT":
            first = self.zero is None
            usable = tracked_all if first else any(seen[n] for n in self.used)
            if self.go and self.clock() > self.go_until:
                self.go = False                    # not steady in time: ask again
            if captured < self.not_before or (self.ask_go and not self.go):
                self.steady = []
            elif usable:
                self.steady.append((captured, raw))
                self._try_engage(captured)
            elif self.follow is None or not self.steady or captured - self.steady[-1][0] > STEADY_GAP_S:
                self.steady = []
            if self.state == "WAIT":
                self._watch_waiting(self.clock())
                if self.fault is not None:
                    self.tracking = "STOPPED"
                    self._status(raw, False, captured)
                    self._record(captured, raw, verdicts, None, None, skeleton, depth, distance)
                    return
        elif self.state in ("LIVE", "HOME") and self.clock() - self.last_send >= INTERVAL:
            self.present = self._positions()
            self.stall_check_t = self.clock()
            try:
                self._check_stall(self.stall_check_t)
            finally:
                # Preserve the triggering sample even if the hold write or
                # readback fails. Let bus errors propagate to the exit handler.
                if self.fault is not None:
                    self.tracking = "STOPPED"
                    self._status(raw, False, captured)
                    self._record(captured, raw, verdicts, None, None, skeleton, depth, distance)
            if self.fault is not None:
                return
            lag = max(abs(self.present[m] - self.goal[m]) for m in self.goal)
            if lag > LAG_COUNTS + 2 * self.max_step:  # goals may lead the motor by 2 steps
                from xm430_arm_demo import DemoError
                raise DemoError(f"Position tracking failed: a motor lags its goal by {lag} counts")
            if self._supply_low(self.stall_check_t):
                self._hold_light(self.stall_check_t)
                tracked, verdicts = False, {}
                self.view_issue = f"Low supply voltage {self.volts or 0:.1f} V: check the battery"
            elif self.state == "HOME" and (target := self._home_target()) is None:
                pass                         # there
            elif self.state == "LIVE" and (not tracked or self.clock() - captured > MAX_GAP):
                self._hold_here()
                if tracked:
                    self.view_issue = "Camera frame delayed"
                    verdicts = {}
            else:
                recovery = self.recovered if self.recover_elbow else None
                if self.state == "LIVE":
                    target = self._target(fresh_joints if recovery is None else fresh_joints | {"elbow"}, recovery)
                if recovery is not None:
                    verdicts["elbow"] = "overlap_estimate"
                # Speed limit from the real time since the last write (frames are irregular),
                # and never more than two steps ahead of where each motor actually is, so lost
                # writes cannot pile up into a jump. The profile velocity caps the rest.
                dt = min(STEP_DT_MAX, self.clock() - self.last_send)
                power = self._supply_scale()
                step, most = {}, {}
                for m in self.goal:
                    name = NAMES[m - 1]
                    slow = name in self.catching_up or (self.follow and self.catching_up) or (name == "elbow" and recovery is not None)
                    speed = min(self.speed_counts, RESYNC_SPEED_DEG * COUNTS_PER_DEG) if slow else self.speed_counts
                    if self.state == "HOME":
                        speed = min(self.speed_counts, HOME_SPEED_DEG * COUNTS_PER_DEG)
                    age = captured - self.returned_at.get(name, -math.inf)
                    if age < 0.08:
                        initial = min(speed, RESYNC_SPEED_DEG * COUNTS_PER_DEG)
                        speed = initial + (speed - initial) * max(0.0, age) / 0.08
                    most[m] = max(1, int(speed * power * dt))
                share = 1.0
                if self.follow is not None:     # all joints arrive together: the palm goes straight there
                    share = min([per_frame(FOLLOW_SHARE, dt)] + [most[m] / abs(target[m] - self.goal[m]) for m in self.goal
                                         if target[m] != self.goal[m]])
                for m in self.goal:
                    limit = most[m]
                    s = self.goal[m] + max(-limit, min(limit, round((target[m] - self.goal[m]) * share)))
                    lead = max(STALL_LIGHT_COUNTS, int(2 * self.max_step * power))
                    # The shoulder lifts the whole arm: its push is limited while moving too.
                    up = min(lead, max(STALL_LIGHT_COUNTS, self.stall_counts)) if m == 2 else lead
                    if m == 2 and self.follow is not None:
                        up = max(up, LIFT_LEAD)
                    step[m] = max(self.present[m] - lead, min(self.present[m] + up, s))
                if self.follow is not None and target[2] > self.goal[2]:
                    # The shoulder lifts slowly under its load. Elbow and wrist that run ahead bring the
                    # hand near the table, which then held the whole arm down (17:55 run: 2 s to rise).
                    part = max(0.0, (step[2] - self.goal[2]) / (target[2] - self.goal[2]))
                    for m in (3, 4):
                        step[m] = self.goal[m] + round((step[m] - self.goal[m]) * min(1.0, part / max(share, 1e-6)))
                # Never let the motor-lead clamp pull a normal tracking command
                # below the configured floor. A stop holds the measured pose.
                if self.configured_floor is not None and step[2] < self.configured_floor:
                    self.tracking = "STOPPED"
                    self._set("STOPPED", "shoulder below configured floor")
                    self._hold_here()
                    self._status(raw, False, captured)
                    self._record(captured, raw, verdicts, target, None, skeleton, depth, distance)
                    return
                if self.lift is not None:
                    if not self.tired and "shoulder" in fresh_joints and target[2] <= self.lift["at"]:
                        self.lift = None  # the operator came down: follow freely again
                    else:
                        step[2] = min(step[2], self.lift["cap"])
                # The motor-lead clamp follows a motor that sagged or was pushed: never let it
                # carry a goal below the board line or past a found obstacle.
                step = {m: max(self.floor[m], min(self.ceiling[m], v)) for m, v in step.items()}
                # Last word: the motor and cable limits, whatever the motor's reading.
                step = {m: max(self.limits[m][0], min(self.limits[m][1], v)) for m, v in step.items()}
                step = self._land(self._inside(step), dt)
                if self.landing:             # a part of an allowed step can leave the limits by a few mm
                    step = self._inside(step)
                step = self._on_the_way(step)
                if self.follow is not None and not self.edge and self.state == "LIVE":
                    self.edge = list(self.follow.limited)
                if step != self.goal:
                    if step[2] > self.goal[2]:
                        self.raised_at = self.clock()
                    self.bus.send_pose(step)
                    self.goal = sent = step
                for m in self.joints:
                    n = NAMES[m - 1]
                    # Only a joint measured this frame can be "caught up": a held joint's
                    # target is its own goal and would otherwise look finished.
                    if (n in self.catching_up and n in fresh_joints
                            and abs(target[m] - self.goal[m]) <= RESYNC_DONE_DEG * COUNTS_PER_DEG):
                        self.catching_up.discard(n)
                if self.slow_start and self.state == "LIVE":       # until the hand has moved and all joints, the wrist too, are there
                    if self.follow.waiting or any(abs(target[m] - self.goal[m]) > RESYNC_DONE_DEG * COUNTS_PER_DEG
                                                  for m in self.goal):
                        self.catching_up = set(self.used)
                    else:
                        self.slow_start = False
                self.resync = bool(self.catching_up)
            self.last_send = self.clock()
        if self.state != "LIVE":
            self.tracking = self.state
        elif tracked and self.clock() - captured <= MAX_GAP and fresh_joints.intersection(self.used):
            self.tracking = "LIVE" if all(n in fresh_joints for n in self.used) else "PARTIAL"
        self._status(raw, tracked, captured)
        self._record(captured, raw, verdicts, target, sent, skeleton, depth, distance)

    def _status(self, raw, tracked, captured):
        if self.state == "LIVE":
            parts = []
            for n in self.used:
                v = self.filters[n].value
                parts.append(f"{n[0].upper()}{v - self.zero[n]:+.0f}"
                             if v is not None and self.zero.get(n) is not None else f"{n[0].upper()}--")
            src = "fused" if "fused" in self.source.values() else "world"
            hold = (" (matching your pose)" if self.resync and self.reason == "engaged"
                    else " (catching up)" if self.resync else ("" if tracked else " (holding)"))
            blocked = "".join(f" ID{m:03} blocked" for m in sorted(self.blocked))
            blocked += f" LIMIT {','.join(self.edge)}" if self.edge else ""
            blocked += " ID002 tired" if self.tired else " ID002 heavy" if self.lift else ""
            if self.recover_elbow and self.recovered is not None:
                src = f"elbow estimate {self.recovered:.0f}"
            self.status = f"{self.tracking} {' '.join(parts)} deg [{src}]{hold}{blocked} | S stop, Q exit"
        elif self.state == "WAIT":
            if captured < self.not_before:
                self.status = f"WAIT | starting in {self.not_before - captured:.0f} s: walk into place"
            elif raw is None:
                self.status = "WAIT | right arm not seen: step back, whole right arm in view"
            elif not self.operator:
                self.status = "WAIT | D455 must measure your right shoulder 0.7-2.5 m away"
            elif not tracked:
                missing = [n for n in self.required if raw[n] is None]
                self.status = f"WAIT | {','.join(missing)} not measurable in this pose"
            else:
                self.status = "WAIT | hold your right arm still to start..."
        else:
            self.status = self.note or "STOPPED | press G to resume, Q to exit"
