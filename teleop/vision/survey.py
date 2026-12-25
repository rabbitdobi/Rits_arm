"""The questionnaire at the end: a QR code beside the "Thank you!" card, for a participant's own phone.

The link is the first line of assets/questionnaire.txt. "P01" in it stands for the participant's number and is
replaced by the present one, so that the form is already filled in there. Only a number like P07 goes into the link,
never a typed name. Without the file, or with an OpenCV that cannot make QR codes, the arm's picture stays there.
"""
import math
import re
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

LINK = Path(__file__).resolve().parent / "assets" / "questionnaire.txt"
X, Y, W, H = 1284, 20, 320, 480                 # the place of the arm's picture (play_view)
SIDE = 292                                      # of the code at most


def number(name):
    """"P07" for "p7", "P 07" and so on; None for anything else."""
    found = re.fullmatch(r"\s*[pP]\s*0*([1-9]\d?)\s*", str(name or ""))
    return f"P{int(found[1]):02d}" if found else None


@lru_cache(maxsize=1)
def _link():
    try:
        line = LINK.read_text(encoding="utf-8").split()[0]
    except (OSError, IndexError, UnicodeError):
        return None
    return line if line.startswith("https://") else None


def link(name):
    """The address for this participant, or None."""
    base = _link()
    if base is None:
        return None
    if number(name):
        return re.sub(r"=P01\b", "=" + number(name), base)
    return re.sub(r"[?&]entry\.\d+=P01\b", "", base)            # they choose it themselves


@lru_cache(maxsize=8)
def code(address):
    """The QR code as a picture without its white border, or None."""
    try:
        params = cv2.QRCodeEncoder_Params()
        params.correction_level = cv2.QRCODE_ENCODER_CORRECT_LEVEL_L
        qr = cv2.QRCodeEncoder.create(params).encode(address)
        ys, xs = np.nonzero(qr < 128)
        qr = qr[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
        k = SIDE // (len(qr) + 4)               # the card around it is white too
        if k < 3:                               # too fine for a phone
            return None
        return cv2.cvtColor(cv2.resize(qr, None, fx=k, fy=k, interpolation=cv2.INTER_NEAREST), cv2.COLOR_GRAY2BGR)
    except (AttributeError, cv2.error, ValueError):
        return None


def draw_survey(out, g, ui, t):
    """Draw it; False if there is nothing to show."""
    if getattr(g, "guest", False) is not True:
        return False
    name = getattr(g, "name", None)
    address = link(name)
    qr = None if address is None else code(address)
    if qr is None:
        return False
    from play_rounds import (AMBER_BORDER, BG_CARD, INK_PRIMARY, INK_SECONDARY, LEMON_SOFT, MINT_BORDER, MINT_DARK,
                             MINT_SOFT, _draw_card)
    cx = X + W // 2
    _draw_card(out, X, Y, W, H, 24, LEMON_SOFT, AMBER_BORDER, 2)
    ui.text(out, "One last thing!", cx, Y + 38, 30, INK_PRIMARY, weight=900, align="center", width=W - 40)
    # The robot looks over the edge of its card, and ducks now and then.
    duck = max(0.0, math.sin(t * 1.1) - .8) * 5
    ui.emoji(out, "robot", cx + 3 * math.sin(t * 2.2), Y + 88 + 30 * duck, 74, angle=5 * math.sin(t * 2.2))
    ui.emoji(out, "sparkles", cx - 104, Y + 82 + 4 * math.sin(t * 2.6), 34, angle=9 * math.sin(t * 2.1))
    ui.emoji(out, "star", cx + 104, Y + 82 - 4 * math.sin(t * 2.6), 34, angle=9 * math.sin(t * 2.4))
    top = Y + 108
    _draw_card(out, cx - 150, top, 300, 300, 22, BG_CARD, AMBER_BORDER, 2)
    side = qr.shape[0]
    x, y = cx - side // 2, top + 150 - side // 2
    out[y:y + side, x:x + side] = qr
    _draw_card(out, X + 22, Y + 418, W - 44, 50, 25, MINT_SOFT, MINT_BORDER, 2)
    ui.text(out, "Scan me with your phone", cx, Y + 440, 20, MINT_DARK, weight=800, align="center", width=W - 70)
    who = number(name)
    ui.text(out, f"You are {who}  -  2 minutes" if who else "8 questions, 2 minutes", cx, Y + 460, 15, INK_SECONDARY,
            weight=700, align="center", width=W - 70)
    return True
