"""The live picture of the arm in the operator window: the same arm as in the tutorial's film, from the motor readings.

Few flat faces, drawn with numpy and OpenCV, seen from behind at the film's angle: what goes left goes left here too.
The parts are in assets/arm_parts.npz, made from the film's model and stretched to the lab's measured lengths. If
anything is wrong with them picture() gives None and the window shows the plain one (arm_view3d.py).
"""
import functools
import math
from pathlib import Path

import cv2
import numpy as np

PARTS = Path(__file__).with_name("assets") / "arm_parts.npz"
TURN = 2 * math.pi / 4096
BEHIND = 28.0                                   # deg: the eye stands this far to the right of straight behind
EYE_OUT, EYE_UP, LOOK, SPAN = 1.15, .86, np.array((.115, -.030, .10)), .60      # m; what the picture's width shows at LOOK
SUN = np.array((-.45, .30, .84)) / np.linalg.norm((-.45, .30, .84))
TABLE, SHADE, ARC = (228, 233, 236), (196, 201, 205), (205, 190, 170)       # BGR
OPEN, FIST = (12, 10, 8), (72, 66, 40)          # bend of a finger's three joints in degrees


@functools.lru_cache(maxsize=1)
def _parts():
    with np.load(PARTS) as f:
        return {k: f[k] for k in f.files}


@functools.lru_cache(maxsize=1)
def _eye():
    a = math.radians(BEHIND)
    eye = LOOK + np.array((-EYE_OUT * math.cos(a), -EYE_OUT * math.sin(a), EYE_UP))
    f = (LOOK - eye) / np.linalg.norm(LOOK - eye)
    r = np.cross(f, (0, 0, 1.0))
    r /= np.linalg.norm(r)
    return eye, np.array((r, np.cross(r, f), f)), np.linalg.norm(LOOK - eye)


def _project(points, w, h):
    eye, axes, away = _eye()
    q = (np.asarray(points, float) - eye) @ axes.T
    k = w / SPAN * away / q[..., 2]
    return np.stack((w * .5 + k * q[..., 0], h * .52 - k * q[..., 1]), -1), q[..., 2]


def _m(at=(0, 0, 0), y=0.0, z=0.0, x=0.0):
    """Turned about x, then up (y, + is up), then to the left (z), then moved."""
    cx, sx, cy, sy, cz, sz = (f(v) for v in (x, y, z) for f in (math.cos, math.sin))
    r = np.array(((cz, -sz, 0), (sz, cz, 0), (0, 0, 1))) @ np.array(((cy, 0, -sy), (0, 1, 0), (sy, 0, cy))) @ np.array(
        ((1, 0, 0), (0, cx, -sx), (0, sx, cx)))
    out = np.eye(4)
    out[:3, :3], out[:3, 3] = r, at
    return out


def bodies(model, pose, home):
    """[(part, 4 x 4 place)] for these motor readings."""
    d, p = _parts(), model.points(pose)
    s, e, w, t = np.array((0.0, model.shoulder)), np.array(p["elbow"]), np.array(p["wrist"]), np.array(p["tips"])
    a, b, c = (math.atan2(*(v - u)[::-1]) for u, v in ((s, e), (e, w), (w, t)))
    base = _m(z=(pose[1] - home[1]) * TURN)
    hand = base @ _m((w[0], 0, w[1]), y=c, x=math.radians(model.wrist_turn or 0))
    out = [("base", base), ("upper", base @ _m((0, 0, s[1]), y=a)), ("fore", base @ _m((e[0], 0, e[1]), y=b)), ("hand", hand)]
    shut = [1 - max(0.0, min(180.0, v)) / 180 for v in (model.fingers or (180,) * 5)]
    first, *lengths = d["joints"]
    for (y, z), k in zip(d["knuckles"], shut[1:]):
        at = hand @ _m((first, y, z))
        for i, length in enumerate(lengths):
            at = at @ _m(y=-math.radians(OPEN[i] + (FIST[i] - OPEN[i]) * k))
            out.append((f"finger{i}", at))
            at = at @ _m((length, 0, 0))
    k = shut[0]
    at = hand @ _m(d["thumb_at"]) @ _m(z=.55 - .85 * k) @ _m(y=-(.70 + .25 * k)) @ _m(x=-.7)
    for i, length in enumerate(d["thumb_l"]):
        if i:
            at = at @ _m(z=-(.12 + .40 * k))
        out.append((f"thumb{i}", at))
        at = at @ _m((length, 0, 0))
    return out


def _faces(name, place, w, h):
    """Corners in the picture, distance and colour of the faces that look at the eye."""
    d = _parts()
    v = d[name + "_v"] @ place[:3, :3].T + place[:3, 3]
    f = d[name + "_f"]
    a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    n = np.cross(b - a, c - a)
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    mid = (a + b + c) / 3
    sight = _eye()[0] - mid
    seen = np.einsum("ij,ij->i", n, sight) > 0
    n, sight = n[seen], sight[seen]
    flat, away = _project(v, w, h)
    half = sight / np.linalg.norm(sight, axis=1, keepdims=True) + SUN
    half /= np.linalg.norm(half, axis=1, keepdims=True)
    light = .50 + .22 * np.maximum(n[:, 2], 0) + .42 * np.maximum(n @ SUN, 0)
    shine = 38 * np.maximum(np.einsum("ij,ij->i", n, half), 0) ** 18
    colour = np.minimum(d[name + "_c"][seen][:, ::-1] * 255 * light[:, None] + shine[:, None] + 5, 255)
    return flat[f[seen]], away[f[seen]].mean(1), colour


def _paint(img, faces, shift):
    corners, away, colour = (np.concatenate(v) for v in zip(*faces))
    order = np.argsort(-away)
    corners = np.round(corners * (1 << shift)).astype(np.int32)[order]
    for p, c in zip(corners, colour[order].tolist()):
        cv2.fillConvexPoly(img, p, c, cv2.LINE_8, shift)


@functools.lru_cache(maxsize=4)
def _ground(w, h, low, high):
    """What does not move: the table, how far the arm reaches, the board with its electronics."""
    img = np.empty((h, w, 3), np.uint8)
    img[:] = TABLE
    t = np.linspace(low, high, 60)
    arc = _project(np.stack((.36 * np.cos(t), .36 * np.sin(t), 0 * t), -1), w, h)[0]
    cv2.polylines(img, [np.round(arc * 8).astype(np.int32)], False, ARC, max(2, w // 180), cv2.LINE_AA, 3)
    _paint(img, [_faces("board", np.eye(4), w, h)], 3)
    return img


def draw(live, size):
    """The arm as BGR picture of this size (width, height)."""
    w, h = 2 * size[0], 2 * size[1]                 # drawn at twice the size: smooth edges without slow lines
    pose, home = live.present or live.goal, live.home
    ends = [round(max(-2.2, min(2.2, (v - home[1]) * TURN)), 2) for v in live.limits[1]]
    img = _ground(w, h, *ends).copy()
    places = bodies(live.model, pose, home)
    shadow = np.zeros((h, w), np.uint8)
    d = _parts()
    for name, m in places:
        v = d[name + "_v"] @ m[:3, :3].T + m[:3, 3]
        v = np.stack((v[:, 0] + .10 * v[:, 2], v[:, 1] - .06 * v[:, 2], 0 * v[:, 2]), -1)
        cv2.fillConvexPoly(shadow, cv2.convexHull(np.round(_project(v, w, h)[0]).astype(np.int32)), 255)
    bare = shadow.astype(bool) & (img == TABLE).all(2)
    img[bare] = SHADE
    _paint(img, [_faces(name, m, w, h) for name, m in places], 3)
    return cv2.resize(img, size, interpolation=cv2.INTER_AREA)


def picture(live, size):
    """As draw(), or None if it cannot be drawn: never a reason to stop the arm."""
    try:
        return draw(live, size)
    except Exception:  # noqa: BLE001
        return None
