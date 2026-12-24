"""The middle card of the main window during the rounds that count; play_view.py calls it.

Designed and written by Gemini (Antigravity), reviewed and adjusted by Claude, 2026-12-24.
"""
import math

import cv2
import numpy as np

# ---------------------------------------------------------------------------
# Card Geometry & Palette (BGR tuples, matching play_view.py)
# ---------------------------------------------------------------------------
CARD_X, CARD_Y, CARD_W, CARD_H = 680, 20, 584, 480
CARD_CX = CARD_X + CARD_W // 2  # 972
CARD_R = 24

BG_CARD = (255, 255, 255)       # #FFFFFF
BG_SUBTLE = (249, 245, 241)     # #F1F5F9
BORDER_CARD = (240, 232, 226)   # #E2E8F0
BORDER_MUTED = (225, 213, 203)  # #CBD5E1
NEUTRAL_EDGE = (196, 182, 170)  # #AAB6C4

INK_PRIMARY = (59, 41, 30)      # #1E293B
INK_SECONDARY = (105, 85, 71)   # #475569
INK_MUTED = (139, 116, 100)     # #64748B
WHITE = (255, 255, 255)

MINT = (129, 185, 16)           # #10B981
MINT_SOFT = (231, 252, 220)     # #DCFCE7
MINT_BORDER = (206, 227, 167)   # #A7E3CE
MINT_EDGE = (86, 146, 12)       # #0C9256
MINT_DARK = (61, 128, 21)       # #15803D

BTN_MAIN_FILL = (67, 126, 15)   # #0F7E43
BTN_MAIN_EDGE = (48, 92, 10)    # #0A5C30

SKY = (233, 165, 14)            # #0EA5E9
SKY_SOFT = (254, 242, 224)      # #E0F2FE
SKY_BORDER = (251, 217, 182)    # #B6D9FB
SKY_EDGE = (188, 126, 8)        # #087EBC
SKY_DARK = (161, 105, 3)        # #0369A1

PEACH = (22, 115, 249)          # #F97316
PEACH_SOFT = (213, 237, 255)    # #FFEDD5
PEACH_DARK = (12, 65, 194)      # #C2410C

AMBER = (6, 119, 217)           # #D97706
AMBER_SOFT = (199, 243, 254)    # #FEF3C7
AMBER_BORDER = (77, 211, 252)   # #FCD34D
AMBER_EDGE = (12, 96, 180)      # #B4600C
AMBER_DARK = (15, 53, 120)      # #78350F

CORAL = (32, 45, 217)           # #D92D20
CORAL_SOFT = (226, 226, 254)    # #FEE2E2
CORAL_LIGHT = (165, 165, 252)   # #FCA5A5
CORAL_DARK = (27, 27, 153)      # #991B1B

LEMON_SOFT = (195, 249, 254)    # #FEF9C3
LAVENDER = (246, 139, 139)      # #8B8BF6

# Emoji-yellow palette for the vector rock sign (BGR)
HAND_YELLOW = (62, 212, 255)    # #FFD43E
HAND_LIGHT = (132, 234, 255)    # #FFEA84
HAND_SHADE = (34, 178, 245)     # #F5B222
HAND_OUTLINE = (18, 118, 198)   # #C67612

# Button hit rectangles in WINDOW pixels (strictly inside CARD_X..CARD_X+CARD_W-1, CARD_Y..CARD_Y+CARD_H-1)
_FINAL_BUTTONS = {
    "r": (712, 404, 264, 66),
    "c": (992, 404, 240, 66),
}

BUTTONS = {
    "go": {
        "e": (842, 412, 260, 52),
    },
    "judge": {
        "2": (712, 180, 520, 86),
        "1": (712, 282, 520, 86),
        "0": (712, 384, 520, 86),
    },
    "reset": {
        "p": (742, 278, 460, 68),
        "c": (812, 362, 320, 50),
    },
    "next": {},
    "home": {},
    "result": {},
    "final": dict(_FINAL_BUTTONS),
    "cheer": dict(_FINAL_BUTTONS),
}

# Result visual metadata: (emoji, soft_bg, border, dark_ink, short_label)
OUTCOME_META = {
    2: ("star", LEMON_SOFT, AMBER_BORDER, AMBER_DARK, "Bowl"),
    1: ("muscle", MINT_SOFT, MINT_BORDER, MINT_DARK, "Lift"),
    0: ("wave", SKY_SOFT, SKY_BORDER, SKY_DARK, "Try"),
}

# Deterministic confetti seeds: (x_frac, phase, speed, color, shape)
CONFETTI_SPECS = (
    (0.05, 0.12, 0.28, MINT, 0),
    (0.09, 0.67, 0.34, SKY, 1),
    (0.13, 0.31, 0.24, PEACH, 0),
    (0.18, 0.85, 0.31, AMBER, 1),
    (0.22, 0.44, 0.27, LAVENDER, 0),
    (0.27, 0.05, 0.36, MINT, 1),
    (0.32, 0.72, 0.25, PEACH, 0),
    (0.37, 0.19, 0.33, SKY, 1),
    (0.42, 0.58, 0.29, AMBER, 0),
    (0.47, 0.91, 0.26, MINT, 1),
    (0.53, 0.37, 0.35, PEACH, 0),
    (0.58, 0.14, 0.28, SKY, 1),
    (0.63, 0.63, 0.32, LAVENDER, 0),
    (0.68, 0.24, 0.27, MINT, 1),
    (0.73, 0.79, 0.30, PEACH, 0),
    (0.78, 0.51, 0.22, SKY, 0),
    (0.83, 0.88, 0.23, LAVENDER, 1),
    (0.88, 0.47, 0.25, AMBER, 0),
    (0.93, 0.09, 0.33, MINT, 1),
    (0.96, 0.61, 0.29, CORAL, 0),
    (0.07, 0.40, 0.22, AMBER, 1),
    (0.15, 0.93, 0.27, CORAL, 0),
    (0.24, 0.17, 0.31, SKY, 1),
    (0.34, 0.55, 0.24, LAVENDER, 0),
    (0.45, 0.08, 0.29, CORAL, 1),
    (0.55, 0.77, 0.26, AMBER, 0),
    (0.66, 0.42, 0.34, CORAL, 1),
    (0.76, 0.03, 0.28, MINT, 0),
    (0.85, 0.29, 0.35, PEACH, 1),
    (0.91, 0.74, 0.24, SKY, 0),
)


# ---------------------------------------------------------------------------
# Safe Data Accessors & UI Wrappers
# ---------------------------------------------------------------------------
def _get(obj, name, default=None):
    if obj is None:
        return default
    try:
        val = getattr(obj, name, default)
        return default if val is None else val
    except Exception:
        return default


def _safe_float(val, default=0.0):
    if val is None or isinstance(val, bool):
        return default
    try:
        f = float(val)
        return f if math.isfinite(f) else default
    except Exception:
        return default


def _safe_int(val, default=0):
    f = _safe_float(val, None)
    if f is None:
        return default
    return int(round(f))


def _is_valid_image(img):
    return (
        isinstance(img, np.ndarray)
        and img.ndim == 3
        and img.dtype == np.uint8
        and img.shape[2] == 3
    )


def _is_valid_canvas(img):
    return (
        _is_valid_image(img)
        and img.shape[0] >= CARD_Y + CARD_H
        and img.shape[1] >= CARD_X + CARD_W
    )


def _round_facts(g):
    rounds = max(1, min(8, _safe_int(_get(g, "rounds", 3), 3)))
    raw = _get(g, "results", None)
    results = []
    if isinstance(raw, (list, tuple)):
        for item in raw[:64]:
            if isinstance(item, bool):
                continue
            if isinstance(item, int) and item in OUTCOME_META:
                results.append(item)
            elif isinstance(item, float) and math.isfinite(item):
                iv = int(item)
                if item == iv and iv in OUTCOME_META:
                    results.append(iv)
            if len(results) >= rounds:
                break
    return results, rounds


def _ui_text(ui, img, s, x, y, size, color, weight=600, align="center", width=None):
    ui.text(img, str(s), int(round(x)), int(round(y)), max(20, int(round(size))), color,
            weight=int(weight), align=align, width=None if width is None else int(round(width)))


def _ui_emoji(ui, img, name, cx, cy, size, angle=0.0):
    ui.emoji(img, name, int(round(cx)), int(round(cy)), max(4, min(256, int(round(size)))), angle=float(angle))


# ---------------------------------------------------------------------------
# Fast Vector Primitives (all coordinates Python ints)
# ---------------------------------------------------------------------------
def _fill_rounded_rect(img, x, y, w, h, r, color):
    x, y, w, h = int(round(x)), int(round(y)), int(round(w)), int(round(h))
    if w <= 0 or h <= 0:
        return
    r = max(0, min(int(round(r)), w // 2, h // 2))
    x2 = x + w - 1
    y2 = y + h - 1
    if r == 0:
        cv2.rectangle(img, (x, y), (x2, y2), color, -1)
        return
    cv2.rectangle(img, (x + r, y), (x2 - r, y2), color, -1)
    cv2.rectangle(img, (x, y + r), (x2, y2 - r), color, -1)
    cv2.circle(img, (x + r, y + r), r, color, -1, cv2.LINE_AA)
    cv2.circle(img, (x2 - r, y + r), r, color, -1, cv2.LINE_AA)
    cv2.circle(img, (x + r, y2 - r), r, color, -1, cv2.LINE_AA)
    cv2.circle(img, (x2 - r, y2 - r), r, color, -1, cv2.LINE_AA)


def _stroke_rounded_rect(img, x, y, w, h, r, color, thickness=1):
    x, y, w, h = int(round(x)), int(round(y)), int(round(w)), int(round(h))
    thickness = int(round(thickness))
    if w <= 0 or h <= 0 or thickness <= 0:
        return
    r = max(0, min(int(round(r)), w // 2, h // 2))
    x2 = x + w - 1
    y2 = y + h - 1
    if r == 0:
        cv2.rectangle(img, (x, y), (x2, y2), color, thickness, cv2.LINE_AA)
        return
    cv2.line(img, (x + r, y), (x2 - r, y), color, thickness, cv2.LINE_AA)
    cv2.line(img, (x + r, y2), (x2 - r, y2), color, thickness, cv2.LINE_AA)
    cv2.line(img, (x, y + r), (x, y2 - r), color, thickness, cv2.LINE_AA)
    cv2.line(img, (x2, y + r), (x2, y2 - r), color, thickness, cv2.LINE_AA)
    cv2.ellipse(img, (x + r, y + r), (r, r), 180, 0, 90, color, thickness, cv2.LINE_AA)
    cv2.ellipse(img, (x2 - r, y + r), (r, r), 270, 0, 90, color, thickness, cv2.LINE_AA)
    cv2.ellipse(img, (x2 - r, y2 - r), (r, r), 0, 0, 90, color, thickness, cv2.LINE_AA)
    cv2.ellipse(img, (x + r, y2 - r), (r, r), 90, 0, 90, color, thickness, cv2.LINE_AA)


def _draw_card(img, x, y, w, h, r, fill, border=BORDER_CARD, border_w=1):
    _fill_rounded_rect(img, x, y, w, h, r, fill)
    if border is not None and border_w > 0:
        inset = border_w // 2
        _stroke_rounded_rect(img, x + inset, y + inset, w - 2 * inset, h - 2 * inset,
                             max(0, r - inset), border, border_w)


def _draw_pill(out, ui, text, cx, cy, fill, border, ink, size=20, min_w=176):
    ph = 36
    pw = max(min_w, min(CARD_W - 48, len(text) * 13 + 38))
    px = int(round(cx - pw // 2))
    py = int(round(cy - ph // 2))
    _draw_card(out, px, py, pw, ph, ph // 2, fill, border, 1)
    _ui_text(ui, out, text, cx, py + 25, size, ink, weight=800, align="center", width=pw - 24)


def _draw_capsule(out, p1, p2, r, color):
    r = max(1, int(round(r)))
    x1, y1 = int(round(p1[0])), int(round(p1[1]))
    x2, y2 = int(round(p2[0])), int(round(p2[1]))
    cv2.circle(out, (x1, y1), r, color, -1, cv2.LINE_AA)
    cv2.circle(out, (x2, y2), r, color, -1, cv2.LINE_AA)
    dx, dy = x2 - x1, y2 - y1
    dist = math.hypot(dx, dy)
    if dist > 0.5:
        nx = -dy / dist * r
        ny = dx / dist * r
        pts = np.array(
            [
                [int(round(x1 + nx)), int(round(y1 + ny))],
                [int(round(x2 + nx)), int(round(y2 + ny))],
                [int(round(x2 - nx)), int(round(y2 - ny))],
                [int(round(x1 - nx)), int(round(y1 - ny))],
            ],
            dtype=np.int32,
        )
        cv2.fillConvexPoly(out, pts, color, cv2.LINE_AA)


# ---------------------------------------------------------------------------
# Pressable Button with Key Cap (used here and imported by other screens)
# ---------------------------------------------------------------------------
def _button_palette(style, key_str, emoji_name):
    """Return (face, edge, border, text_ink, cap_face, cap_edge, cap_border, cap_ink)."""
    if style == "quiet":
        return (
            WHITE, NEUTRAL_EDGE, BORDER_MUTED, INK_PRIMARY,
            BG_SUBTLE, NEUTRAL_EDGE, BORDER_MUTED, INK_PRIMARY,
        )
    if style == "choice":
        if emoji_name == "star" or key_str == "2":
            return (
                LEMON_SOFT, AMBER_EDGE, AMBER, AMBER_DARK,
                WHITE, AMBER_EDGE, AMBER, AMBER_DARK,
            )
        if emoji_name == "muscle" or key_str == "1":
            return (
                MINT_SOFT, MINT_EDGE, MINT, MINT_DARK,
                WHITE, MINT_EDGE, MINT, MINT_DARK,
            )
        if emoji_name == "wave" or key_str == "0":
            return (
                BG_SUBTLE, NEUTRAL_EDGE, BORDER_MUTED, INK_PRIMARY,
                WHITE, NEUTRAL_EDGE, BORDER_MUTED, INK_PRIMARY,
            )
        return (
            SKY_SOFT, SKY_EDGE, SKY, SKY_DARK,
            WHITE, SKY_EDGE, SKY, SKY_DARK,
        )
    return (
        BTN_MAIN_FILL, BTN_MAIN_EDGE, None, WHITE,
        MINT_SOFT, BTN_MAIN_EDGE, BTN_MAIN_EDGE, BTN_MAIN_EDGE,
    )


def _draw_key_cap(out, ui, kx, ky, kw, kh, key_str, cap_face, cap_edge, cap_border, cap_ink):
    cr = min(10, max(6, kh // 4))
    clip = 2
    _fill_rounded_rect(out, kx, ky, kw, kh, cr, cap_edge)
    _fill_rounded_rect(out, kx, ky, kw, kh - clip, cr, cap_face)
    if cap_border is not None:
        _stroke_rounded_rect(out, kx, ky, kw, kh - clip, cr, cap_border, 1)
    kfs = 20 if kh < 40 else 22
    kcy = ky + (kh - clip) // 2
    _ui_text(ui, out, key_str, kx + kw // 2, kcy + int(round(kfs * 0.34)), kfs,
             cap_ink, weight=900, align="center", width=kw - 6)


def draw_button(out, ui, rect, label, key, style="main", emoji=None):
    """Draw a pressable rounded button with a flat darker bottom edge and keyboard key cap."""
    if not _is_valid_image(out) or ui is None:
        return
    if not isinstance(rect, (list, tuple)) or len(rect) != 4:
        return
    fx = _safe_float(rect[0], None)
    fy = _safe_float(rect[1], None)
    fw = _safe_float(rect[2], None)
    fh_raw = _safe_float(rect[3], None)
    if fx is None or fy is None or fw is None or fh_raw is None:
        return
    x, y = int(round(fx)), int(round(fy))
    w, h = int(round(fw)), int(round(fh_raw))
    if w <= 0 or h <= 0:
        return

    style_key = style if style in ("main", "quiet", "choice") else "main"
    label_str = "" if label is None else str(label)
    key_str = "" if key is None else str(key).strip().upper()
    emoji_name = emoji if isinstance(emoji, str) and emoji else None

    face, edge, border, ink, cap_face, cap_edge, cap_border, cap_ink = _button_palette(
        style_key, key_str, emoji_name
    )

    lip = 4 if h < 60 else 6
    fh = max(1, h - lip)
    r = min(18, max(10, h // 4))
    face_r = min(r, fh // 2)

    # Pressable body: darker bottom lip + crisp upper face inside exact rect
    _fill_rounded_rect(out, x, y, w, h, r, edge)
    _fill_rounded_rect(out, x, y, w, fh, face_r, face)
    if border is not None:
        _stroke_rounded_rect(out, x + 1, y + 1, w - 2, fh - 2, max(0, face_r - 1), border, 2)

    # Tall vertical card layout (if a caller passes a tall button)
    if h >= 140 and h > w:
        cx = x + w // 2
        if emoji_name is not None:
            esz = min(84, max(36, int(round(w * 0.46))))
            _ui_emoji(ui, out, emoji_name, cx, y + int(round(fh * 0.30)), esz)
        lbl_y = y + int(round(fh * (0.63 if emoji_name else 0.46)))
        tw = max(40, w - 20)
        fit_fs = int(tw / max(1.0, len(label_str) * 0.62)) if label_str else 24
        fs = max(20, min(26, fit_fs))
        if label_str:
            _ui_text(ui, out, label_str, cx, lbl_y, fs, ink, weight=800, align="center", width=tw)
        if key_str:
            kh = 36
            kw = max(38, len(key_str) * 14 + 18)
            _draw_key_cap(out, ui, cx - kw // 2, y + fh - kh - 14, kw, kh,
                          key_str, cap_face, cap_edge, cap_border, cap_ink)
        return

    # Standard horizontal button layout (works cleanly for 200x52 and larger)
    fcy = y + fh // 2
    pad_x = min(20, max(12, h // 4))

    # Right-side keyboard key cap
    right_bound = x + w - pad_x
    if key_str:
        kh = min(44, max(30, fh - 16))
        kw = max(kh, len(key_str) * 14 + 18)
        kx = x + w - pad_x - kw
        ky = fcy - kh // 2
        _draw_key_cap(out, ui, kx, ky, kw, kh, key_str, cap_face, cap_edge, cap_border, cap_ink)
        right_bound = kx - 10

    # Optional left-side emoji
    left_bound = x + pad_x
    if emoji_name is not None:
        esz = min(56, max(28, int(round(fh * 0.68))))
        ecx = x + pad_x + esz // 2 + 4
        _ui_emoji(ui, out, emoji_name, ecx, fcy, esz)
        left_bound = ecx + esz // 2 + 16

    # Label text (always >= 20 px, fits cleanly in remaining width)
    if label_str:
        tw = max(40, right_bound - left_bound)
        base_fs = min(30, max(20, int(round(fh * 0.38))))
        if style_key == "quiet":
            base_fs = min(base_fs, 22)
        fit_fs = int(tw / max(1.0, len(label_str) * 0.62))
        fs = max(20, min(base_fs, fit_fs))
        ty = fcy + int(round(fs * 0.34))
        weight = 800 if style_key != "quiet" else 700
        if emoji_name is not None:
            _ui_text(ui, out, label_str, left_bound, ty, fs, ink,
                     weight=weight, align="left", width=tw)
        else:
            tcx = (left_bound + right_bound) // 2
            _ui_text(ui, out, label_str, tcx, ty, fs, ink,
                     weight=weight, align="center", width=tw)


# ---------------------------------------------------------------------------
# Custom Cute Emoji-Style Rock Sign (Index + Pinky Up, Thumb Across)
# ---------------------------------------------------------------------------
def draw_rock_sign(out, cx, cy, h, angle=0.0):
    """Draw a cute, clean emoji-yellow rock hand centered at (cx, cy) with height h."""
    if not _is_valid_image(out):
        return
    cx = _safe_float(cx, None)
    cy = _safe_float(cy, None)
    h = _safe_float(h, None)
    angle = _safe_float(angle, 0.0)
    if cx is None or cy is None or h is None or h < 14.0:
        return

    rad = -math.radians(angle)
    cos_a = math.cos(rad)
    sin_a = math.sin(rad)

    def pt(lx, ly):
        rx = lx * cos_a - ly * sin_a
        ry = lx * sin_a + ly * cos_a
        return (int(round(cx + rx)), int(round(cy + ry)))

    ow = max(2, int(round(h * 0.030)))

    # Key finger & palm coordinates (normalized to h, total height ~0.96*h)
    idx_base = pt(-0.20 * h, 0.03 * h)
    idx_tip = pt(-0.25 * h, -0.39 * h)
    idx_r = max(2, int(round(0.088 * h)))

    pnk_base = pt(0.20 * h, 0.06 * h)
    pnk_tip = pt(0.26 * h, -0.31 * h)
    pnk_r = max(2, int(round(0.080 * h)))

    palm_c = pt(0.0, 0.21 * h)
    palm_rx = max(3, int(round(0.29 * h)))
    palm_ry = max(3, int(round(0.24 * h)))

    # 1. Unified outer silhouette (outline pass) so index, pinky, and palm merge cleanly
    _draw_capsule(out, idx_base, idx_tip, idx_r + ow, HAND_OUTLINE)
    _draw_capsule(out, pnk_base, pnk_tip, pnk_r + ow, HAND_OUTLINE)
    cv2.ellipse(out, palm_c, (palm_rx + ow, palm_ry + ow), float(-angle), 0, 360,
                HAND_OUTLINE, -1, cv2.LINE_AA)

    # 2. Unified yellow fill pass
    _draw_capsule(out, idx_base, idx_tip, idx_r, HAND_YELLOW)
    _draw_capsule(out, pnk_base, pnk_tip, pnk_r, HAND_YELLOW)
    cv2.ellipse(out, palm_c, (palm_rx, palm_ry), float(-angle), 0, 360,
                HAND_YELLOW, -1, cv2.LINE_AA)

    # 3. Soft highlights for 3D emoji warmth
    hl_c = pt(0.05 * h, 0.28 * h)
    cv2.ellipse(out, hl_c, (max(2, int(round(0.14 * h))), max(2, int(round(0.09 * h)))),
                float(-angle), 0, 360, HAND_LIGHT, -1, cv2.LINE_AA)
    tip_hl_r = max(1, int(round(0.030 * h)))
    cv2.circle(out, pt(-0.25 * h, -0.37 * h), tip_hl_r, HAND_LIGHT, -1, cv2.LINE_AA)
    cv2.circle(out, pt(0.25 * h, -0.29 * h), tip_hl_r, HAND_LIGHT, -1, cv2.LINE_AA)

    # 4. Folded middle and ring fingers (warmer shaded yellow + crisp outline)
    mid_top = pt(-0.07 * h, -0.05 * h)
    mid_bot = pt(-0.06 * h, 0.09 * h)
    mid_r = max(2, int(round(0.082 * h)))
    _draw_capsule(out, mid_top, mid_bot, mid_r + ow, HAND_OUTLINE)
    _draw_capsule(out, mid_top, mid_bot, mid_r, HAND_SHADE)

    rng_top = pt(0.08 * h, -0.03 * h)
    rng_bot = pt(0.08 * h, 0.10 * h)
    rng_r = max(2, int(round(0.079 * h)))
    _draw_capsule(out, rng_top, rng_bot, rng_r + ow, HAND_OUTLINE)
    _draw_capsule(out, rng_top, rng_bot, rng_r, HAND_SHADE)

    # 5. Thumb folded across the middle & ring fingers
    th_base = pt(-0.25 * h, 0.17 * h)
    th_tip = pt(0.07 * h, 0.09 * h)
    th_r = max(2, int(round(0.082 * h)))
    _draw_capsule(out, th_base, th_tip, th_r + ow, HAND_OUTLINE)
    _draw_capsule(out, th_base, th_tip, th_r, HAND_YELLOW)
    cv2.circle(out, pt(-0.08 * h, 0.11 * h), max(1, int(round(0.028 * h))),
               HAND_LIGHT, -1, cv2.LINE_AA)


# ---------------------------------------------------------------------------
# Shared Decorative & Scoreboard Helpers
# ---------------------------------------------------------------------------
def _draw_confetti(out, t, dense=False, clear_box=None):
    specs = CONFETTI_SPECS if dense else CONFETTI_SPECS[:18]
    x_min = CARD_X + 20
    x_max = CARD_X + CARD_W - 20
    y_min = CARD_Y + 20
    y_max = CARD_Y + CARD_H - 20
    for x_frac, phase, speed, color, shape in specs:
        cy_frac = (phase + t * speed) % 1.0
        cx = x_min + int(x_frac * (x_max - x_min))
        cx += int(round(10.0 * math.sin(t * 2.5 + phase * 12.0)))
        cx = max(x_min + 6, min(x_max - 6, cx))
        cy = y_min + int(cy_frac * (y_max - y_min))
        if clear_box is not None:
            bx0, by0, bx1, by1 = clear_box
            if bx0 < cx < bx1 and by0 < cy < by1:
                continue
        if shape == 0:
            cv2.circle(out, (cx, cy), 5 if dense else 4, color, -1, cv2.LINE_AA)
        else:
            ang = t * 3.2 + phase * 10.0
            dx = int(round(7.0 * math.cos(ang)))
            dy = int(round(7.0 * math.sin(ang)))
            cv2.line(out, (cx - dx, cy - dy), (cx + dx, cy + dy), color, 4, cv2.LINE_AA)


def _draw_burst_rays(out, cx, cy, r_in, r_out, color, t):
    for i in range(8):
        ang = i * (math.pi / 4.0) + 0.15 * math.sin(t * 2.0)
        x0 = int(round(cx + r_in * math.cos(ang)))
        y0 = int(round(cy + r_in * math.sin(ang)))
        x1 = int(round(cx + r_out * math.cos(ang)))
        y1 = int(round(cy + r_out * math.sin(ang)))
        cv2.line(out, (x0, y0), (x1, y1), color, 3, cv2.LINE_AA)


def _pop_scale(age):
    if age < 0.32:
        u = max(0.0, age) / 0.32
        return 0.68 + 0.44 * u
    if age < 0.50:
        u = (age - 0.32) / 0.18
        return 1.12 - 0.12 * u
    return 1.0


def _draw_score_strip(out, ui, results, rounds, cy, active_idx=None,
                      active_style="mint", pop_idx=None, pop_s=1.0, compact=False):
    max_span = CARD_W - 64
    if rounds <= 3:
        r_base = 23 if compact else 26
        gap = 82 if compact else 88
    elif rounds <= 5:
        r_base = 21 if compact else 24
        gap = 68 if compact else 72
    else:
        gap = max(46, max_span // rounds)
        r_base = min(21 if compact else 22, max(16, gap // 2 - 4))
    start_x = CARD_CX - (rounds - 1) * gap // 2

    for i in range(rounds):
        x = int(round(start_x + i * gap))
        y = int(round(cy))
        s = pop_s if (pop_idx is not None and i == pop_idx) else 1.0
        r = max(14, int(round(r_base * s)))
        if i < len(results):
            emo, bg, bdr, _, _ = OUTCOME_META[results[i]]
            cv2.circle(out, (x, y), r, bg, -1, cv2.LINE_AA)
            bw = 3 if (pop_idx is not None and i == pop_idx) else 2
            cv2.circle(out, (x, y), r, bdr, bw, cv2.LINE_AA)
            _ui_emoji(ui, out, emo, x, y, int(round(r * 1.38)))
        else:
            is_active = active_idx is not None and i == active_idx
            if is_active:
                fill = SKY_SOFT if active_style == "sky" else MINT_SOFT
                ring = SKY if active_style == "sky" else MINT
                ink = SKY_DARK if active_style == "sky" else MINT_DARK
            else:
                fill, ring, ink = BG_SUBTLE, BORDER_MUTED, INK_MUTED
            cv2.circle(out, (x, y), r, fill, -1, cv2.LINE_AA)
            cv2.circle(out, (x, y), r, ring, 2, cv2.LINE_AA)
            num_sz = max(20, int(round(r * 0.85)))
            _ui_text(ui, out, str(i + 1), x, y + num_sz // 3, num_sz, ink,
                     weight=800, align="center", width=r * 2 - 4)


def _score_sentence(results, rounds, with_thanks=False):
    bowl = sum(1 for r in results if r == 2)
    lifted = sum(1 for r in results if r >= 1)
    if bowl == rounds and rounds > 0:
        msg = "All {} in the bowl!".format(rounds)
    elif bowl > 0:
        msg = "{} of {} in the bowl!".format(bowl, rounds)
    elif lifted > 0:
        msg = "{} of {} lifted!".format(lifted, rounds)
    else:
        msg = "All {} rounds played!".format(rounds)
    return (msg + " Thank you!") if with_thanks else msg


# ---------------------------------------------------------------------------
# Screen 1: "next" - Waiting for the V sign (V is the hero)
# ---------------------------------------------------------------------------
def _draw_next(out, g, ui, t):
    results, rounds = _round_facts(g)
    progress = max(0.0, min(1.0, _safe_float(_get(g, "progress", 0.0), 0.0)))
    cur_round = min(rounds, len(results) + 1)
    holding = progress > 0.01

    _draw_card(out, CARD_X, CARD_Y, CARD_W, CARD_H, CARD_R, BG_CARD,
               MINT_BORDER if holding else BORDER_CARD, 2 if holding else 1)

    _draw_pill(out, ui, "Round {} of {}".format(cur_round, rounds),
               CARD_CX, CARD_Y + 38,
               MINT_SOFT if holding else SKY_SOFT,
               MINT_BORDER if holding else SKY_BORDER,
               MINT_DARK if holding else SKY_DARK)

    # Hero V-sign medallion with radial hold ring
    hero_cx = CARD_CX
    hero_cy = CARD_Y + 184
    ring_r = 94
    ring_w = 12
    inner_r = 84

    cv2.circle(out, (hero_cx, hero_cy), inner_r, MINT_SOFT if holding else SKY_SOFT, -1, cv2.LINE_AA)
    cv2.circle(out, (hero_cx, hero_cy), ring_r, BORDER_CARD, ring_w, cv2.LINE_AA)

    if holding:
        sweep = 360.0 * progress
        cv2.ellipse(out, (hero_cx, hero_cy), (ring_r, ring_r), -90.0, 0.0, sweep,
                    MINT, ring_w, cv2.LINE_AA)
        cap_r = ring_w // 2
        cv2.circle(out, (hero_cx, hero_cy - ring_r), cap_r, MINT, -1, cv2.LINE_AA)
        end_rad = math.radians(sweep)
        ex = int(round(hero_cx + ring_r * math.sin(end_rad)))
        ey = int(round(hero_cy - ring_r * math.cos(end_rad)))
        cv2.circle(out, (ex, ey), cap_r, MINT, -1, cv2.LINE_AA)
        emo_sz = int(round(146 + 12 * progress))
        _ui_emoji(ui, out, "victory", hero_cx, hero_cy, emo_sz, angle=0.0)
    else:
        dy = int(round(5.0 * math.sin(t * 2.4)))
        ang = 5.0 * math.sin(t * 1.8)
        _ui_emoji(ui, out, "victory", hero_cx, hero_cy + dy, 144, angle=ang)

    # Clear single prompt
    if holding:
        pct = int(round(progress * 100))
        title = "Almost there!" if pct >= 70 else "Hold steady!"
        _ui_text(ui, out, title, CARD_CX, CARD_Y + 338, 44, MINT_DARK,
                 weight=800, align="center", width=CARD_W - 48)
        _ui_text(ui, out, "Yes, that is a V!", CARD_CX, CARD_Y + 372, 22,
                 MINT_DARK, weight=700, align="center", width=CARD_W - 48)
    else:
        _ui_text(ui, out, "Show a V to start", CARD_CX, CARD_Y + 338, 44, INK_PRIMARY,
                 weight=800, align="center", width=CARD_W - 48)
        _ui_text(ui, out, "Hold two fingers up", CARD_CX, CARD_Y + 372, 22, INK_SECONDARY,
                 weight=600, align="center", width=CARD_W - 48)

    _draw_score_strip(out, ui, results, rounds, CARD_Y + 432,
                      active_idx=len(results) if len(results) < rounds else None,
                      active_style="mint")


# ---------------------------------------------------------------------------
# Screen 2: "go" - Calm glanceable timer + sponge -> bowl + quiet End round
# ---------------------------------------------------------------------------
def _draw_goal_visual(out, ui, cx, cy, t, arrow_color):
    bw, bh = 312, 80
    bx = int(round(cx - bw // 2))
    by = int(round(cy - bh // 2))
    _draw_card(out, bx, by, bw, bh, 22, BG_SUBTLE, BORDER_CARD, 1)

    dy = int(round(2.0 * math.sin(t * 1.5)))
    _ui_emoji(ui, out, "sponge", cx - 86, cy + dy, 56)
    _ui_emoji(ui, out, "bowl", cx + 86, cy, 60)

    # Clean vector arrow pointing from sponge to bowl
    dx = int(round(2.0 * math.sin(t * 1.5)))
    ax0 = int(round(cx - 26 + dx))
    ax1 = int(round(cx + 26 + dx))
    ay = int(round(cy))
    cv2.line(out, (ax0, ay), (ax1, ay), arrow_color, 5, cv2.LINE_AA)
    cv2.line(out, (ax1 - 12, ay - 10), (ax1, ay), arrow_color, 5, cv2.LINE_AA)
    cv2.line(out, (ax1 - 12, ay + 10), (ax1, ay), arrow_color, 5, cv2.LINE_AA)


def _draw_go(out, g, ui, t):
    results, rounds = _round_facts(g)
    cur_round = min(rounds, len(results) + 1)
    age = max(0.0, _safe_float(_get(g, "age", 99.0), 99.0))
    left = max(0.0, min(3599.0, _safe_float(_get(g, "left", 0.0), 0.0)))
    whole = max(1.0, _safe_float(_get(g, "time", 60.0), 60.0))

    if age < 1.2:
        _draw_card(out, CARD_X, CARD_Y, CARD_W, CARD_H, CARD_R, BG_CARD, MINT_BORDER, 2)
        _draw_pill(out, ui, "Round {} of {}".format(cur_round, rounds),
                   CARD_CX, CARD_Y + 34, MINT_SOFT, MINT_BORDER, MINT_DARK)
        s = _pop_scale(age)
        r = min(104, int(round(94 * s)))
        cv2.circle(out, (CARD_CX, CARD_Y + 166), r, MINT_SOFT, -1, cv2.LINE_AA)
        cv2.circle(out, (CARD_CX, CARD_Y + 166), r, MINT_BORDER, 2, cv2.LINE_AA)
        _ui_text(ui, out, "Go!", CARD_CX, CARD_Y + 200, int(round(98 * min(1.06, s))),
                 MINT_DARK, weight=900, align="center", width=CARD_W - 80)
        _draw_goal_visual(out, ui, CARD_CX, CARD_Y + 322, t, MINT)
        draw_button(out, ui, BUTTONS["go"]["e"], "End round", "E", style="quiet")
        return

    if left <= 10.0:
        accent, soft, bdr, ink = CORAL, CORAL_SOFT, CORAL_LIGHT, CORAL_DARK
    elif left <= 20.0:
        accent, soft, bdr, ink = PEACH, PEACH_SOFT, AMBER_BORDER, PEACH_DARK
    else:
        accent, soft, bdr, ink = MINT, MINT_SOFT, MINT_BORDER, INK_PRIMARY

    _draw_card(out, CARD_X, CARD_Y, CARD_W, CARD_H, CARD_R, BG_CARD, BORDER_CARD, 1)
    _draw_pill(out, ui, "Round {} of {}".format(cur_round, rounds),
               CARD_CX, CARD_Y + 34, BG_SUBTLE, BORDER_CARD, INK_SECONDARY)

    # Huge calm countdown timer card
    tw, th = 468, 200
    tx = CARD_CX - tw // 2
    ty = CARD_Y + 64
    _draw_card(out, tx, ty, tw, th, 26, soft, bdr, 2)

    secs = int(math.ceil(left))
    clock_str = "{}:{:02d}".format(secs // 60, secs % 60)
    _ui_text(ui, out, clock_str, CARD_CX, ty + 122, 120, ink,
             weight=900, align="center", width=tw - 40)

    # Smooth remaining-time bar
    bar_w, bar_h = 388, 18
    bar_x = CARD_CX - bar_w // 2
    bar_y = ty + 156
    x0, x1, y = bar_x + bar_h // 2, bar_x + bar_w - bar_h // 2, bar_y + bar_h // 2
    cv2.line(out, (x0, y), (x1, y), WHITE, bar_h, cv2.LINE_AA)
    if left > 0:
        cv2.line(out, (x0, y), (x0 + int(round((x1 - x0) * min(1.0, left / whole))), y),
                 accent, bar_h, cv2.LINE_AA)

    _draw_goal_visual(out, ui, CARD_CX, CARD_Y + 322, t, accent)
    draw_button(out, ui, BUTTONS["go"]["e"], "End round", "E", style="quiet")


# ---------------------------------------------------------------------------
# Screen 3: "judge" - Three big obvious choices for staff
# ---------------------------------------------------------------------------
def _draw_judge(out, g, ui, t):
    results, rounds = _round_facts(g)
    # Asked again (C), it is about the round that already has a result.
    cur_round = max(1, min(rounds, len(results) + (_get(g, "asking", False) is not True)))
    raw_left = _get(g, "left", None)
    time_up = raw_left is not None and _safe_float(raw_left, 1.0) <= 0.0

    _draw_card(out, CARD_X, CARD_Y, CARD_W, CARD_H, CARD_R, BG_CARD, BORDER_CARD, 1)
    _draw_pill(out, ui, "Round {} of {}".format(cur_round, rounds),
               CARD_CX, CARD_Y + 34, SKY_SOFT, SKY_BORDER, SKY_DARK)

    _ui_text(ui, out, "How did it go?", CARD_CX, CARD_Y + 108, 38, INK_PRIMARY,
             weight=900, align="center", width=CARD_W - 48)
    if _get(g, "moving", False) is True:
        _ui_text(ui, out, "Hands away, the robot is moving", CARD_CX, CARD_Y + 138, 22, PEACH_DARK,
                 weight=700, align="center", width=CARD_W - 48)
    elif time_up:
        _ui_text(ui, out, "Time is up", CARD_CX, CARD_Y + 138, 22, PEACH_DARK,
                 weight=700, align="center", width=CARD_W - 48)

    btns = BUTTONS["judge"]
    draw_button(out, ui, btns["2"], "In the bowl", "2", style="choice", emoji="star")
    draw_button(out, ui, btns["1"], "Only lifted", "1", style="choice", emoji="muscle")
    draw_button(out, ui, btns["0"], "Missed", "0", style="choice", emoji="wave")


# ---------------------------------------------------------------------------
# Screen 4: "reset" - Put the sponge back + Sponge is ready / Change result
# ---------------------------------------------------------------------------
def _draw_reset(out, g, ui, t):
    results, rounds = _round_facts(g)
    cur_round = min(rounds, len(results) + 1)
    practising = _get(g, "practising", False) is True

    _draw_card(out, CARD_X, CARD_Y, CARD_W, CARD_H, CARD_R, BG_CARD, BORDER_CARD, 1)
    if not practising:
        _draw_pill(out, ui, "Round {} of {}".format(cur_round, rounds),
                   CARD_CX, CARD_Y + 34, SKY_SOFT, SKY_BORDER, SKY_DARK)

    # Compact friendly sponge emblem
    emo_cy = CARD_Y + 106
    cv2.circle(out, (CARD_CX, emo_cy), 40, SKY_SOFT, -1, cv2.LINE_AA)
    cv2.circle(out, (CARD_CX, emo_cy), 40, SKY_BORDER, 1, cv2.LINE_AA)
    dy = int(round(2.0 * math.sin(t * 2.0)))
    _ui_emoji(ui, out, "sponge", CARD_CX, emo_cy + dy, 56)

    _ui_text(ui, out, "Put the sponge back", CARD_CX, CARD_Y + 204, 36, INK_PRIMARY,
             weight=800, align="center", width=CARD_W - 48)
    _ui_text(ui, out, "Then take your hands out", CARD_CX, CARD_Y + 236, 22, INK_SECONDARY,
             weight=600, align="center", width=CARD_W - 48)

    btns = BUTTONS["reset"]
    draw_button(out, ui, btns["p"], "Sponge is ready", "P", style="main")
    if results:
        draw_button(out, ui, btns["c"], "Change result", "C", style="quiet")

    if not practising:
        _draw_score_strip(out, ui, results, rounds, CARD_Y + 436,
                          active_idx=len(results) if len(results) < rounds else None,
                          active_style="sky", compact=True)


# ---------------------------------------------------------------------------
# Screen 5: "home" - Robot moving back to start (no buttons)
# ---------------------------------------------------------------------------
def _draw_calm(out, g, ui, t, hero, badge, title, words):
    """Nothing to do for the user now: one friendly picture and what is going on."""
    results, rounds = _round_facts(g)
    cur_round = min(rounds, len(results) + 1)

    _draw_card(out, CARD_X, CARD_Y, CARD_W, CARD_H, CARD_R, BG_CARD, BORDER_CARD, 1)
    practising = _get(g, "practising", False) is True
    if not practising:
        _draw_pill(out, ui, "Round {} of {}".format(cur_round, rounds),
                   CARD_CX, CARD_Y + 38, SKY_SOFT, SKY_BORDER, SKY_DARK)

    hero_cx, hero_cy = CARD_CX, CARD_Y + 174
    cv2.circle(out, (hero_cx, hero_cy), 84, SKY_SOFT, -1, cv2.LINE_AA)
    cv2.circle(out, (hero_cx, hero_cy), 84, SKY_BORDER, 1, cv2.LINE_AA)

    dy = int(round(3.0 * math.sin(t * 2.0)))
    ang = 4.0 * math.sin(t * 1.6)
    _ui_emoji(ui, out, hero, hero_cx, hero_cy + dy, 128, angle=ang)

    # Side badge
    sx, sy = hero_cx + 68, hero_cy + 50
    cv2.circle(out, (sx, sy), 28, WHITE, -1, cv2.LINE_AA)
    cv2.circle(out, (sx, sy), 28, BORDER_CARD, 1, cv2.LINE_AA)
    _ui_emoji(ui, out, badge, sx, sy, 36)

    _ui_text(ui, out, title, CARD_CX, CARD_Y + 318, 46, INK_PRIMARY,
             weight=800, align="center", width=CARD_W - 48)
    _ui_text(ui, out, words, CARD_CX, CARD_Y + 354, 22, INK_SECONDARY,
             weight=600, align="center", width=CARD_W - 48)

    # Gentle animated dots
    dot_colors = (SKY, MINT, PEACH)
    for i, col in enumerate(dot_colors):
        dx = (i - 1) * 24
        ddy = int(round(4.0 * math.sin(t * 3.0 - i * 0.9)))
        cv2.circle(out, (CARD_CX + dx, CARD_Y + 386 + ddy), 5, col, -1, cv2.LINE_AA)

    if not practising:
        _draw_score_strip(out, ui, results, rounds, CARD_Y + 436,
                          active_idx=len(results) if len(results) < rounds else None,
                          active_style="sky")


def _draw_home(out, g, ui, t):
    _draw_calm(out, g, ui, t, "robot", "stop", "Back to start", "Hands away, the robot is moving")


# ---------------------------------------------------------------------------
# Screen 6: "result" - Three distinct moods (2 joy, 1 proud, 0 kind)
# ---------------------------------------------------------------------------
def _draw_result(out, g, ui, t):
    results, rounds = _round_facts(g)
    age = max(0.0, _safe_float(_get(g, "age", 99.0), 99.0))
    outcome = results[-1] if results else 0
    done_round = max(1, min(rounds, len(results))) if results else 1
    pop_s = _pop_scale(age)

    if outcome == 2:
        card_bdr = AMBER_BORDER
        pill_bg, pill_bdr, pill_ink = LEMON_SOFT, AMBER_BORDER, AMBER_DARK
        title, sub = "In the bowl!", "Amazing job!"
        title_ink = AMBER_DARK
        hero_bg, hero_bdr, hero_emo, sub_emo = LEMON_SOFT, AMBER_BORDER, "star", "party"
    elif outcome == 1:
        card_bdr = MINT_BORDER
        pill_bg, pill_bdr, pill_ink = MINT_SOFT, MINT_BORDER, MINT_DARK
        title, sub = "Nice lift!", "You had it in the air"
        title_ink = MINT_DARK
        hero_bg, hero_bdr, hero_emo, sub_emo = MINT_SOFT, MINT, "muscle", "sparkles"
    else:
        card_bdr = SKY_BORDER
        pill_bg, pill_bdr, pill_ink = SKY_SOFT, SKY_BORDER, SKY_DARK
        title = "So close!"
        sub = "Great effort out there!" if len(results) >= rounds else "Great try, keep going!"
        title_ink = SKY_DARK
        hero_bg, hero_bdr, hero_emo, sub_emo = SKY_SOFT, SKY_BORDER, "wave", None

    _draw_card(out, CARD_X, CARD_Y, CARD_W, CARD_H, CARD_R, BG_CARD, card_bdr, 2)

    if outcome == 2:
        _draw_confetti(out, t, dense=False,
                       clear_box=(CARD_X + 115, CARD_Y + 65, CARD_X + CARD_W - 115, CARD_Y + 390))

    _draw_pill(out, ui, "Round {} of {}".format(done_round, rounds),
               CARD_CX, CARD_Y + 38, pill_bg, pill_bdr, pill_ink)

    hero_cx, hero_cy = CARD_CX, CARD_Y + 174
    base_r = 82 if outcome == 2 else 80
    r = int(round(base_r * pop_s))
    if outcome == 2:
        _draw_burst_rays(out, hero_cx, hero_cy, r + 5, r + 14, AMBER_BORDER, t)

    cv2.circle(out, (hero_cx, hero_cy), r, hero_bg, -1, cv2.LINE_AA)
    cv2.circle(out, (hero_cx, hero_cy), r, hero_bdr, 2, cv2.LINE_AA)

    if outcome == 2:
        dy = int(round(6.0 * math.sin(t * 4.0)))
        ang = 8.0 * math.sin(t * 3.0)
    elif outcome == 1:
        dy = int(round(4.0 * math.sin(t * 2.8)))
        ang = 5.0 * math.sin(t * 2.2)
    else:
        dy = int(round(3.0 * math.sin(t * 2.4)))
        ang = 10.0 * math.sin(t * 3.0)

    _ui_emoji(ui, out, hero_emo, hero_cx, hero_cy + dy, int(round(138 * pop_s)), angle=ang)

    if sub_emo is not None:
        sx, sy = hero_cx + 72, hero_cy + 50
        cv2.circle(out, (sx, sy), 28, WHITE, -1, cv2.LINE_AA)
        cv2.circle(out, (sx, sy), 28, BORDER_CARD, 1, cv2.LINE_AA)
        _ui_emoji(ui, out, sub_emo, sx, sy, 38)

    _ui_text(ui, out, title, CARD_CX, CARD_Y + 326, 48, title_ink,
             weight=900, align="center", width=CARD_W - 48)
    _ui_text(ui, out, sub, CARD_CX, CARD_Y + 364, 24, INK_SECONDARY,
             weight=600, align="center", width=CARD_W - 48)

    pop_idx = (len(results) - 1) if results else None
    _draw_score_strip(out, ui, results, rounds, CARD_Y + 432,
                      pop_idx=pop_idx, pop_s=pop_s)


# ---------------------------------------------------------------------------
# Screen 7: "final" - Thank you, score strip, rock invite, Next person / Change result
# ---------------------------------------------------------------------------
def _draw_final(out, g, ui, t):
    results, rounds = _round_facts(g)

    _draw_card(out, CARD_X, CARD_Y, CARD_W, CARD_H, CARD_R, BG_CARD, BORDER_CARD, 1)

    _ui_text(ui, out, "Thank you!", CARD_CX, CARD_Y + 52, 42, INK_PRIMARY,
             weight=900, align="center", width=CARD_W - 48)
    _ui_text(ui, out, _score_sentence(results, rounds, with_thanks=False),
             CARD_CX, CARD_Y + 84, 22, INK_SECONDARY,
             weight=600, align="center", width=CARD_W - 48)

    _draw_score_strip(out, ui, results, rounds, CARD_Y + 144)

    # Compact invitation card with vector rock sign
    inv_w, inv_h = 520, 134
    inv_x = CARD_CX - inv_w // 2
    inv_y = CARD_Y + 206
    _draw_card(out, inv_x, inv_y, inv_w, inv_h, 20, LEMON_SOFT, AMBER_BORDER, 2)

    hand_cx = inv_x + 76
    hand_cy = inv_y + inv_h // 2
    rock_ang = 7.0 * math.sin(t * 2.6)
    draw_rock_sign(out, hand_cx, hand_cy, 92, angle=rock_ang)

    text_x = inv_x + 146
    text_w = inv_w - 164
    _ui_text(ui, out, "Want to celebrate?", text_x, inv_y + 46, 28, INK_PRIMARY,
             weight=800, align="left", width=text_w)
    _ui_text(ui, out, "Raise index + little finger", text_x, inv_y + 80, 21, AMBER_DARK,
             weight=700, align="left", width=text_w)
    _ui_text(ui, out, "Show the rock sign!", text_x, inv_y + 112, 20, INK_SECONDARY,
             weight=600, align="left", width=text_w)

    btns = BUTTONS["final"]
    draw_button(out, ui, btns["r"], "Next person", "R", style="main")
    draw_button(out, ui, btns["c"], "Change result", "C", style="quiet")


# ---------------------------------------------------------------------------
# Screen 8: "cheer" - Party! Rock sign hero + confetti + score + two buttons
# ---------------------------------------------------------------------------
def _draw_cheer(out, g, ui, t):
    results, rounds = _round_facts(g)

    _draw_card(out, CARD_X, CARD_Y, CARD_W, CARD_H, CARD_R, BG_CARD, AMBER_BORDER, 2)

    _draw_confetti(out, t, dense=True,
                   clear_box=(CARD_X + 115, CARD_Y + 50, CARD_X + CARD_W - 115, CARD_Y + 465))

    # Hero rock sign medallion
    hero_cx, hero_cy = CARD_CX, CARD_Y + 112
    _draw_burst_rays(out, hero_cx, hero_cy, 76, 86, AMBER_BORDER, t)
    cv2.circle(out, (hero_cx, hero_cy), 70, LEMON_SOFT, -1, cv2.LINE_AA)
    cv2.circle(out, (hero_cx, hero_cy), 70, AMBER_BORDER, 2, cv2.LINE_AA)

    dy = int(round(5.0 * math.sin(t * 4.4)))
    ang = 11.0 * math.sin(t * 3.6)
    draw_rock_sign(out, hero_cx, hero_cy + dy, 102, angle=ang)

    # Festive flanking emojis
    _ui_emoji(ui, out, "party", CARD_CX - 126, CARD_Y + 94, 44,
              angle=-12.0 + 8.0 * math.sin(t * 3.4))
    _ui_emoji(ui, out, "sparkles", CARD_CX + 126, CARD_Y + 90, 42,
              angle=10.0 * math.sin(t * 3.1))

    _ui_text(ui, out, "You rock!", CARD_CX, CARD_Y + 252, 50, INK_PRIMARY,
             weight=900, align="center", width=CARD_W - 48)
    _ui_text(ui, out, _score_sentence(results, rounds, with_thanks=True),
             CARD_CX, CARD_Y + 286, 22, AMBER_DARK,
             weight=700, align="center", width=CARD_W - 48)

    _draw_score_strip(out, ui, results, rounds, CARD_Y + 338, compact=True)

    btns = BUTTONS["cheer"]
    draw_button(out, ui, btns["r"], "Next person", "R", style="main")
    draw_button(out, ui, btns["c"], "Change result", "C", style="quiet")


# ---------------------------------------------------------------------------
# Public Entry Point
# ---------------------------------------------------------------------------
_RENDERERS = {
    "next": _draw_next,
    "go": _draw_go,
    "judge": _draw_judge,
    "reset": _draw_reset,
    "home": _draw_home,
    "result": _draw_result,
    "final": _draw_final,
    "cheer": _draw_cheer,
}


def draw_round_card(out, g, ui, step, t):
    """Draw the middle round card (x 680..1263, y 20..499) in place."""
    if not _is_valid_canvas(out) or ui is None:
        return
    t_safe = _safe_float(t, 0.0)
    key = step if isinstance(step, str) else ""
    renderer = _RENDERERS.get(key, _draw_next)
    renderer(out, g, ui, t_safe)
