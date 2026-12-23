"""Keep following the person who started mirroring, not whoever looks largest in the picture.

select_pose() takes the largest person of every single frame. On the 2026-12-23 15:32 run that
switched dozens of times between the operator and people walking by, so the robot could follow a
bystander's arm. Once mirroring has started, a person is accepted only near the place where the
operator was last seen (or sat at the start) and with about the same size. Otherwise nobody is
returned and the arm holds. R (new operator) or a new run ends the lock.
"""
import math

STEP = 0.12          # how far the shoulders may move between two frames (picture heights) ...
STEP_PER_S = 0.4     # ... plus this per second without a sighting, up to
STEP_MAX = 0.25
SIZE = 1.6           # and how much larger or smaller they may look than usual
SIZE_SECONDS = 5.0   # the usual size follows slowly: leaning in is fine, another person is not


def body(points, aspect=4 / 3):
    """(x, y, size) of the shoulders in picture heights, or None."""
    if len(points) != 33:
        return None
    xy = [(points[i].x * aspect, points[i].y) for i in (11, 12, 23, 24)]
    if not all(math.isfinite(v) for p in xy for v in p):
        return None
    (ax, ay), (bx, by), (cx, cy), (dx, dy) = xy
    x, y = (ax + bx) / 2, (ay + by) / 2
    # Shoulder width shrinks when turning sideways, the trunk when leaning: take the larger.
    size = max(math.dist(xy[0], xy[1]), 0.7 * math.hypot((cx + dx) / 2 - x, (cy + dy) / 2 - y))
    return (x, y, size) if size > 0.02 else None


class OperatorLock:
    def __init__(self, select):
        self.select = select
        self.home = self.last = self.seen = self.size = None
        self.state = "open"

    def choose(self, result, t, engaged):
        """Index of the operator's pose, or None. t in seconds; engaged: mirroring has its operator."""
        first = self.select(result)
        if not engaged:
            self.home = self.last = None
            if first is not None:
                self._remember(body(result.pose_landmarks[first]), t, fresh=True)
            self.state = "open"
            return first
        if self.last is None:                       # nobody was seen before the lock: take this one
            if first is not None:
                self._remember(body(result.pose_landmarks[first]), t, fresh=True)
            return first
        if self.home is None:
            self.home = self.last
        reach = min(STEP_MAX, STEP + STEP_PER_S * max(0.0, t - self.seen - 0.1))
        best = None
        for i, points in enumerate(result.pose_landmarks):
            b = body(points)
            if b is None or not 1 / SIZE <= b[2] / self.size <= SIZE:
                continue
            away = math.dist(b[:2], self.last[:2])
            if t - self.seen > 1.0:                 # back in the chair after leaving the picture
                away = min(away, math.dist(b[:2], self.home[:2]))
            if away <= reach and (best is None or away < best[0]):
                best = away, i, b
        if best is None:
            self.state = "other person" if result.pose_landmarks else "not seen"
            return None
        self._remember(best[2], t)
        self.state = "locked"
        return best[1]

    def _remember(self, b, t, fresh=False):
        if b is None:
            return
        if fresh or self.size is None:
            self.size = b[2]
        else:
            self.size += (b[2] - self.size) * (1 - math.exp(-min(0.5, max(0.0, t - self.seen)) / SIZE_SECONDS))
        self.last, self.seen = b, t
