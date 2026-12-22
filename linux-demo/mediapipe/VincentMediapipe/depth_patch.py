"""Right-arm raw Z16 diagnostics. Never substitute a patch into live tracking."""

import base64
import math
import numpy as np

NAMES = ("Right_Shoulder", "Right_Elbow", "Right_Wrist")
RADIUS = 8


def patches(raw, points):
    h, w = raw.shape
    for key in NAMES:
        p = points.get(key) or {}
        u, v = p.get("image_x"), p.get("image_y")
        if not p.get("visible") or not all(
            isinstance(x, (float, int)) and 0 <= x < 1 for x in (u, v)
        ):
            continue
        x, y = int(u * w), int(v * h)
        if min(x, y, w - 1 - x, h - 1 - y) < RADIUS:
            continue
        yield key, raw[y - RADIUS : y + RADIUS + 1, x - RADIUS : x + RADIUS + 1]


def encode(raw, scale, points):
    return dict(
        meters_per_unit=scale,
        z16le={
            k: base64.b64encode(a.astype("<u2", copy=False).tobytes()).decode("ascii")
            for k, a in patches(raw, points)
        },
    )


def decode(record):
    for k, v in record["z16le"].items():
        yield k, np.frombuffer(base64.b64decode(v, validate=True), dtype="<u2").reshape(
            (17, 17)
        )


Y, X = np.mgrid[-8:9, -8:9]
R = np.maximum(abs(X), abs(Y))


def center_depth(patch, scale, hole=1):
    """Fit a local surface around a missing square. Return (plane, median) in meters."""
    if patch.shape != R.shape or not math.isfinite(scale) or scale <= 0:
        raise ValueError("Invalid depth patch")
    z = patch.astype(float) * scale
    for radius in (hole + 2, hole + 4, 8):
        ring = (R > hole) & (R <= radius)
        valid = ring & np.isfinite(z) & (z > 0)
        if valid.sum() < 0.50 * ring.sum():
            continue
        a = z[valid]
        median = float(np.median(a))
        if np.ptp(a) > max(0.04, 0.06 * median):
            return None
        x, y = X[valid], Y[valid]
        if any((d > hole).sum() < 3 for d in (x, -x, y, -y)):
            continue
        design = np.column_stack((x, y, np.ones(len(a))))
        coef, _, rank, _ = np.linalg.lstsq(design, a, rcond=None)
        if rank != 3 or np.percentile(abs(design @ coef - a), 90) > 0.008:
            return None
        return float(coef[2]), median
    return None
