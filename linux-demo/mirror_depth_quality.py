"""Causal depth checks for the right arm. No motor or serial dependencies."""

from collections import deque
import math
from statistics import median


class BoneQuality:
    """Estimate surface-to-surface lengths per session, not anatomical lengths."""

    def __init__(self):
        self.history = deque(maxlen=90)

    def inspect(self, points, learn):
        chain = []
        for joint in ("Shoulder", "Elbow", "Wrist"):
            p = points.get("Right_" + joint) or {}
            if not p.get("visible"):
                return "invisible"
            if not p.get("valid"):
                return "no_depth"
            xyz = tuple(p.get(k) for k in ("X_m", "Y_m", "Z_m"))
            if (
                not all(isinstance(x, (int, float)) and math.isfinite(x) for x in xyz)
                or xyz[2] <= 0
            ):
                return "invalid_xyz"
            fraction, spread = p.get("valid_fraction", 1), p.get("spread_m", 0)
            if not (
                isinstance(fraction, (int, float))
                and 0.6 <= fraction <= 1
                and isinstance(spread, (int, float))
                and 0 <= spread <= 0.05
            ):
                return "depth_edge"
            chain.append(xyz)
        lengths = tuple(math.dist(a, b) for a, b in zip(chain, chain[1:]))
        if not (0.15 <= lengths[0] <= 0.47 and 0.13 <= lengths[1] <= 0.42):
            return "implausible"
        ready = len(self.history) >= 20
        if ready:
            ref = tuple(map(median, zip(*self.history)))
            mismatch = any(
                abs(x - y) > max(0.055, 0.25 * y) for x, y in zip(lengths, ref)
            )
        if learn:
            # Median of recent visible observations can adapt after a change of pose.
            self.history.append(lengths)
        if not ready:
            return "warming"
        return "length" if mismatch else "ok"


def damp_elbow(previous, current, elapsed, status):
    """Reduce only the update of an already accepted, suspect depth observation."""
    if (
        previous is None
        or not 0 < elapsed <= 0.12
        or status not in ("length", "implausible", "depth_edge")
    ):
        return current
    # Retain 75% of a normal update at 20 Hz, less damping at low rates.
    weight = 1 - 0.25 ** (elapsed / 0.05)
    return previous + weight * (current - previous)
