"""Find the right hand in a zoomed crop around the pose model's right wrist.

At 1.2-1.5 m the hand is only ~40 px wide in a 640x480 frame and MediaPipe's palm
detector (which shrinks the whole frame) misses it or places fingers poorly. The pose
model already knows where the right wrist is, so we cut a square around the hand,
scale it up and run the usual hand model on that. Results are mapped back to
full-frame coordinates, so every consumer (depth, drawing, UnifiedController) is unchanged.

Fallback: while the crop finds no right hand (or the pose has no wrist), the whole
frame is scanned every `lost_every` frames; while tracking, one full scan every
`check_every` frames catches a crop stuck on the wrong hand. Crop and full frame use
separate detectors because VIDEO mode tracks in each image's own coordinates.

While a hand is tracked, the crop follows the hand of the previous frame, not the pose. So
start() can run the crop detection in a second thread while the pose model works on the same
frame; find() then uses the pose to judge the result. The results are the same as one after
the other. Without a tracked hand the pose must come first, and start() does nothing.
"""
import math
import time
from types import SimpleNamespace

import numpy as np

R_WRIST, R_PINKY, R_INDEX, R_ELBOW = 16, 18, 20, 14
CROP_PX = 256


def _visible(p, threshold=0.3):
    v = getattr(p, "visibility", 1.0)
    return (v is None or v >= threshold) and all(
        isinstance(getattr(p, k, None), (int, float)) and math.isfinite(getattr(p, k)) for k in ("x", "y"))


def roi_from_pose(pose, width, height, min_side=72):
    """Square (x0, y0, side) in pixels around the subject's right hand, or None."""
    if pose is None or len(pose) != 33 or not _visible(pose[R_WRIST]):
        return None
    px = lambda p: np.array([p.x * width, p.y * height], dtype=float)
    wrist = px(pose[R_WRIST])
    tips = [px(pose[i]) for i in (R_INDEX, R_PINKY) if _visible(pose[i], .1)]
    if tips:
        knuckles = np.mean(tips, axis=0)
        reach = np.linalg.norm(knuckles - wrist)
        center = wrist + 1.1 * (knuckles - wrist)  # the hand extends past the pose's finger points
    else:
        knuckles, reach, center = None, 0.0, wrist
    forearm = (np.linalg.norm(wrist - px(pose[R_ELBOW])) if _visible(pose[R_ELBOW]) else 0.0)
    side = max(4.0 * reach, 0.9 * forearm, min_side)
    side = min(side, min(width, height))
    return (int(round(center[0] - side / 2)), int(round(center[1] - side / 2)), int(round(side)))


def crop(image, roi, out=CROP_PX):
    """The roi as an out x out image; parts outside the frame are black."""
    import cv2
    x0, y0, side = roi
    h, w = image.shape[:2]
    patch = np.zeros((side, side, 3), dtype=image.dtype)
    sx0, sy0, sx1, sy1 = max(0, x0), max(0, y0), min(w, x0 + side), min(h, y0 + side)
    if sx1 > sx0 and sy1 > sy0:
        patch[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = image[sy0:sy1, sx0:sx1]
    return cv2.resize(patch, (out, out), interpolation=cv2.INTER_LINEAR)


def to_frame(result, roi, width, height):
    """Copy of a crop result with hand_landmarks in full-frame normalized coordinates.

    World landmarks (metres, hand-centred) and handedness do not depend on the crop.
    """
    x0, y0, side = roi

    def point(p):
        return SimpleNamespace(x=(x0 + p.x * side) / width, y=(y0 + p.y * side) / height,
                               z=p.z * side / width,
                               visibility=getattr(p, "visibility", None), presence=getattr(p, "presence", None))
    return SimpleNamespace(hand_landmarks=[[point(p) for p in hand] for hand in result.hand_landmarks],
                           handedness=result.handedness, hand_world_landmarks=result.hand_world_landmarks)


def roi_from_hand(points, width, height, min_side=72):
    """Square around the previous frame's 21 hand points (full-frame normalized), 2x their size."""
    xs = [p.x * width for p in points]
    ys = [p.y * height for p in points]
    cx, cy = (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2
    side = min(max(2.0 * max(max(xs) - min(xs), max(ys) - min(ys)), min_side), min(width, height))
    return (int(round(cx - side / 2)), int(round(cy - side / 2)), int(round(side)))


def nearest_to_wrist(result, wrist_px, roi, width, height):
    """The crop's hand closest to the pose's right wrist, relabelled Right; or EMPTY.

    Zoomed in, the hand model sometimes calls a right hand "Left". Inside a box built
    around the right wrist (or the right hand of the last frame), nearness is the better test.
    """
    if not result.hand_landmarks:
        return EMPTY
    ref = wrist_px if wrist_px is not None else (roi[0] + roi[2] / 2, roi[1] + roi[2] / 2)
    dist = [math.hypot(h[0].x * width - ref[0], h[0].y * height - ref[1]) for h in result.hand_landmarks]
    i = min(range(len(dist)), key=dist.__getitem__)
    if dist[i] > 0.6 * roi[2]:
        return EMPTY
    score = max(c.score for c in result.handedness[i]) if result.handedness[i] else 0.0
    return SimpleNamespace(hand_landmarks=[result.hand_landmarks[i]],
                           handedness=[[SimpleNamespace(category_name="Right", score=score,
                                                        index=0, display_name="")]],
                           hand_world_landmarks=[result.hand_world_landmarks[i]])


EMPTY = SimpleNamespace(hand_landmarks=[], handedness=[], hand_world_landmarks=[])


class HandFinder:
    """Crop-first right-hand detection with periodic full-frame scans."""

    def __init__(self, crop_detector, full_detector, select, lost_every=5, check_every=30, executor=None):
        self.executor = executor    # one worker: the crop detector is never used twice at once
        self.pending = None         # (timestamp, roi, future) started by start()
        self.crop_ms = None         # time of the last crop detection itself, wherever it ran
        self.parallel = False       # this frame's crop ran beside the pose model
        self.crop_detector, self.full_detector, self.select = crop_detector, full_detector, select
        self.lost_every, self.check_every = lost_every, check_every
        # Start with a full scan on the first frame.
        self.since_full = max(lost_every, check_every)
        self.last_full_ts = self.last_crop_ts = -1
        self.stats = dict(frames=0, crop=0, full=0, full_scans=0, missed=0)
        self.roi = self.source = None
        self.last_hand = None  # full-frame points of the right hand found in the previous frame

    def _detect(self, detector, image, timestamp_ms, attr, mp_image=None):
        ts = max(timestamp_ms, getattr(self, attr) + 1)  # each detector needs its own increasing clock
        setattr(self, attr, ts)
        if mp_image is None:
            import cv2
            import mediapipe as mp
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        return detector.detect_for_video(mp_image, ts)

    def _crop_detect(self, image, roi, timestamp_ms):
        begin = time.perf_counter()
        raw = self._detect(self.crop_detector, crop(image, roi), timestamp_ms, "last_crop_ts")
        self.crop_ms = (time.perf_counter() - begin) * 1000
        return raw

    def start(self, image, timestamp_ms):
        """Begin this frame's crop detection before the pose is known, if the crop does not need it."""
        self.pending = None
        if self.executor is not None and self.last_hand is not None:
            roi = roi_from_hand(self.last_hand, image.shape[1], image.shape[0])
            self.pending = (timestamp_ms, roi, self.executor.submit(self._crop_detect, image, roi, timestamp_ms))

    def find(self, image, pose, timestamp_ms, mp_full=None):
        """Detection result in full-frame coordinates (possibly empty)."""
        h, w = image.shape[:2]
        self.since_full += 1
        self.stats["frames"] += 1
        wrist = None
        if pose is not None and len(pose) == 33 and _visible(pose[R_WRIST]):
            wrist = (pose[R_WRIST].x * w, pose[R_WRIST].y * h)
        # Follow last frame's hand when there is one (like MediaPipe's own tracking); else the pose.
        self.roi = (roi_from_hand(self.last_hand, w, h) if self.last_hand is not None
                    else roi_from_pose(pose, w, h))
        result = EMPTY
        pending, self.pending = self.pending, None
        if pending is None:
            self.crop_ms = None
        self.parallel = pending is not None
        if self.roi is not None:
            if pending is not None:
                if pending[:2] != (timestamp_ms, self.roi):
                    raise RuntimeError("Hand detection was started for another frame")
                raw = pending[2].result()
            else:
                raw = self._crop_detect(image, self.roi, timestamp_ms)
            result = nearest_to_wrist(to_frame(raw, self.roi, w, h), wrist, self.roi, w, h)
        index = self.select(result)
        found = index is not None
        source = "crop" if found else None
        if self.since_full >= (self.check_every if found else self.lost_every):
            self.since_full = 0
            self.stats["full_scans"] += 1
            full = self._detect(self.full_detector, image, timestamp_ms, "last_full_ts", mp_full)
            other = self.select(full)
            if other is not None:
                # Only displace a working crop when Pose independently favours
                # the full-frame right wrist by a clear margin.
                prefer_full = not found
                if found and wrist is not None:
                    def distance(p):
                        return math.hypot(p.x * w - wrist[0], p.y * h - wrist[1])
                    candidate = distance(full.hand_landmarks[other][0])
                    current = distance(result.hand_landmarks[index][0])
                    prefer_full = (current > 0.5 * self.roi[2] and candidate < 0.3 * self.roi[2]
                                   and current - candidate > 0.15 * self.roi[2])
                if prefer_full:
                    result, source, index = full, "full", other
        self.source = source
        self.stats[source or "missed"] += 1
        # An unanchored full-frame hit must not seed a crop on a bystander.
        if source == "full" and wrist is None:
            self.last_hand = None
        else:
            self.last_hand = result.hand_landmarks[index] if index is not None else None
        return result
