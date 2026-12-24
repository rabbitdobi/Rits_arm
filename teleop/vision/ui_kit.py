"""Text in a rounded font and coloured emoji for OpenCV pictures.

The files are in vision/assets. Without them, or with an OpenCV older than 5 that cannot read fonts, text comes
in OpenCV's own font and emoji are left out: a missing picture must never stop the window, which stops the arm.
"""
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

ASSETS = Path(__file__).resolve().parent / "assets"
SMALLEST = 11                       # text is not made smaller than this many pixels to fit


@lru_cache(maxsize=1)
def _font():
    try:
        return cv2.FontFace(str(ASSETS / "Nunito.ttf"))
    except (AttributeError, cv2.error):
        return None


def _clean(s):
    return "".join(c if 32 <= ord(c) < 127 else " " for c in str(s))


@lru_cache(maxsize=2048)
def _width(s, size, weight):
    font = _font()
    if font is None:
        return cv2.getTextSize(s, cv2.FONT_HERSHEY_DUPLEX, size / 32, 1)[0][0]
    # The box leaves out blanks at the ends, so they count through a letter on each side.
    box = lambda t: cv2.getTextSize((8, 8), t, (0, 0), font, size, weight)[2]
    return box("|" + s + "|") - box("||")


def text(img, s, x, y, size, color, weight=600, align="left", width=None):
    """Write s with its baseline at y; smaller if it is wider than `width`. Returns the width it took."""
    s, size, weight = _clean(s), int(round(size)), int(weight)
    if not s.strip():
        return 0
    w = _width(s, size, weight)
    while width and w > width and size > SMALLEST:
        size = max(SMALLEST, min(size - 1, int(size * width / w)))
        w = _width(s, size, weight)
    left = int(round(x - (w if align == "right" else w / 2 if align == "center" else 0)))
    font = _font()
    if font is None:
        cv2.putText(img, s, (left, int(round(y))), cv2.FONT_HERSHEY_DUPLEX, size / 32, color, 1, cv2.LINE_AA)
    else:
        cv2.putText(img, s, (left, int(round(y))), color, font, size, weight)
    return w


@lru_cache(maxsize=32)
def _picture(name):
    path = ASSETS / "emoji" / f"{name}.png"
    img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED) if path.is_file() else None
    if img is None or img.ndim != 3 or img.shape[2] != 4:
        return None
    alpha = img[..., 3:].astype(np.float32) / 255
    return np.dstack([img[..., :3] * alpha, alpha * 255]).astype(np.uint8)         # colour times alpha


@lru_cache(maxsize=256)
def _stamp(name, size, angle):
    img = _picture(name)
    if img is None:
        return None
    h, w = img.shape[:2]
    k = size / max(h, w)
    turn = cv2.getRotationMatrix2D((w / 2, h / 2), angle, k)
    side = int(np.ceil(size * (abs(np.cos(np.radians(angle))) + abs(np.sin(np.radians(angle)))))) + 2
    turn[:, 2] += side / 2 - w / 2, side / 2 - h / 2
    if k < .5:                      # shrink first, or small ones flicker
        img = cv2.resize(img, None, fx=2 * k, fy=2 * k, interpolation=cv2.INTER_AREA)
        turn[:, :2] /= 2 * k
    out = cv2.warpAffine(img, turn, (side, side), flags=cv2.INTER_LINEAR)
    return out[..., :3].astype(np.uint16), 255 - out[..., 3:].astype(np.uint16)


def emoji(img, name, cx, cy, size, angle=0):
    """Put an emoji with its middle at (cx, cy); parts outside the picture are cut off."""
    size = int(round(size / 2) * 2)                 # few sizes and angles, so they come from the cache
    if size < 4:
        return
    found = _stamp(str(name), size, int(round(angle / 2) * 2) % 360)
    if found is None:
        return
    colour, rest = found
    side = colour.shape[0]
    x, y = int(round(cx - side / 2)), int(round(cy - side / 2))
    x0, y0, x1, y1 = max(x, 0), max(y, 0), min(x + side, img.shape[1]), min(y + side, img.shape[0])
    if x0 >= x1 or y0 >= y1:
        return
    part = np.s_[y0 - y:y1 - y, x0 - x:x1 - x]
    under = img[y0:y1, x0:x1]
    under[:] = colour[part] + under * rest[part] // 255
