"""Draws the main window for operators; play_window.py calls it, guide.py knows the step.

Designed and written by Gemini (Antigravity), reviewed and adjusted by Claude, 2026-12-24.
"""
import math
import cv2
import numpy as np

from play_feel import draw_feel_camera
from play_film import AGAIN, STEPS as FILMED, draw_practice
from play_rounds import BUTTONS, draw_button, draw_round_card
from survey import draw_survey

# ---------------------------------------------------------------------------
# Immutable Layout & Palette Constants (BGR tuples)
# ---------------------------------------------------------------------------
WIN_W = 1624
WIN_H = 608

CAM_X, CAM_Y, CAM_W, CAM_H = 20, 20, 640, 480
GUIDE_X, GUIDE_Y, GUIDE_W, GUIDE_H = 680, 20, 584, 480
GUIDE_CX = GUIDE_X + GUIDE_W // 2  # 972

ROB_X, ROB_Y, ROB_W, ROB_H = 1284, 20, 320, 480
ROB_HDR_H = 40
ROB_IMG_Y = ROB_Y + ROB_HDR_H  # 60
ROB_IMG_H = 440

BAR_X, BAR_Y, BAR_W, BAR_H = 20, 518, 1584, 72

# Buttons for the mouse: the key each one stands for, and its place
BAR_BUTTONS = {"s": (34, 528, 180, 52), "g": (230, 528, 158, 52), "r": (402, 528, 194, 52), "q": (610, 528, 116, 52),
               "h": (740, 528, 172, 52)}
SKIP = (926, 528, 200, 52)                 # key T, during the practice
TRACKING = (ROB_X + 16, 424, ROB_W - 32, 60)        # key A, while the arm waits at its start
RESUME = (GUIDE_CX - 200, GUIDE_Y + 396, 400, 68)      # key G, after a stop

# Core surfaces & text (BGR)
BG_WIN = (251, 248, 246)        # #F6F8FB soft cool white canvas
BG_CARD = (255, 255, 255)       # #FFFFFF pure white card
BG_SUBTLE = (249, 245, 241)     # #F1F5F9 soft slate surface
BORDER_CARD = (240, 232, 226)   # #E2E8F0 subtle card border
BORDER_MUTED = (225, 213, 203)  # #CBD5E1 muted border

INK_PRIMARY = (59, 41, 30)      # #1E293B deep slate (>14:1 on white)
INK_SECONDARY = (105, 85, 71)   # #475569 medium slate (7.6:1 on white)
INK_MUTED = (139, 116, 100)     # #64748B subtle tech info (4.76:1 on white)
INK_DISABLED = (184, 163, 148)  # #94A3B8 grayed out when fault=True
WHITE = (255, 255, 255)         # #FFFFFF

# Pastel accents (BGR)
MINT = (129, 185, 16)           # #10B981
MINT_SOFT = (231, 252, 220)     # #DCFCE7
MINT_BORDER = (206, 227, 167)   # #A7E3CE
MINT_DARK = (61, 128, 21)       # #15803D

SKY = (233, 165, 14)            # #0EA5E9
SKY_SOFT = (254, 242, 224)      # #E0F2FE
SKY_BORDER = (251, 217, 182)    # #B6D9FB
SKY_DARK = (161, 105, 3)        # #0369A1

PEACH = (22, 115, 249)          # #F97316
PEACH_SOFT = (213, 237, 255)    # #FFEDD5
PEACH_DARK = (12, 65, 194)      # #C2410C

AMBER = (6, 119, 217)           # #D97706
AMBER_SOFT = (199, 243, 254)    # #FEF3C7
AMBER_BORDER = (77, 211, 252)   # #FCD34D
AMBER_DARK = (15, 53, 120)      # #78350F

CORAL = (32, 45, 217)           # #D92D20 (5.3:1 with white text)
CORAL_BORDER = (24, 35, 180)    # #B42318
CORAL_SOFT = (226, 226, 254)    # #FEE2E2
CORAL_LIGHT = (165, 165, 252)   # #FCA5A5
CORAL_DARK = (27, 27, 153)      # #991B1B

LEMON_SOFT = (195, 249, 254)    # #FEF9C3
LAVENDER = (246, 139, 139)      # #8B8BF6 (confetti accent)
REC_RED = (68, 68, 239)         # #EF4444

# Ordered journey steps for progress dots (8 steps; 'done' completes all 8)
JOURNEY_STEPS = (
    "seat",
    "pose",
    "sign",
    "ready",
    "lower",
    "fist",
    "lift",
    "open",
)

# Step configuration:
# (title, subtitle, hero_emoji, accent_emoji, badge_bg, accent_color, anim_mode, dot_idx)
STEP_CONFIG = {
    "seat": (
        "Move forward",
        "Slide your chair toward the robot",
        "chair",
        "right",
        SKY_SOFT,
        SKY,
        "slide_right",
        0,
    ),
    "pose": (
        "Hand up, please!",
        "Open hand, in front of your shoulder",
        "open_hand",
        "muscle",
        SKY_SOFT,
        SKY,
        "tilt",
        1,
    ),
    "sign": (
        "Show me a V!",
        "Hold two fingers up to wake the robot",
        "victory",
        "sparkles",
        MINT_SOFT,
        MINT,
        "bob",
        2,
    ),
    "ready": (
        "Hold still",
        "The robot is about to follow you",
        "robot",
        "sparkles",
        MINT_SOFT,
        MINT,
        "pulse",
        3,
    ),
    "lower": (
        "Go down slowly",
        "Lower your hand to the sponge",
        "down",
        "sponge",
        PEACH_SOFT,
        PEACH,
        "bob_down",
        4,
    ),
    "fist": (
        "Make a fist",
        "Close your hand to grab the sponge",
        "fist",
        "sponge",
        PEACH_SOFT,
        PEACH,
        "pulse",
        5,
    ),
    "lift": (
        "Lift and hold",
        "Keep it tight",
        "fist",
        "up",
        MINT_SOFT,
        MINT,
        "bob_up",
        6,
    ),
    "open": (
        "Let it go",
        "Move over the bowl and open your hand",
        "open_hand",
        "bowl",
        SKY_SOFT,
        SKY,
        "tilt",
        7,
    ),
    "done": (
        "Yay, you did it!",
        "Practice is over. Now for real!",
        "party",
        "star",
        LEMON_SOFT,
        MINT,
        "celebrate",
        8,
    ),
    "lost": (
        "I can't see you",
        "It goes on as soon as I see your arm",
        "eyes",
        "pause",
        AMBER_SOFT,
        AMBER,
        "tilt",
        -1,
    ),
    "stopped": (
        "Robot stopped",
        "It goes on when you press Resume",
        "stop",
        "robot",
        CORAL_SOFT,
        CORAL,
        "none",
        -1,
    ),
}

DEFAULT_STEP_CFG = (
    "Ready to play!",
    "Sit comfortably and wave at the camera",
    "wave",
    "sparkles",
    SKY_SOFT,
    SKY,
    "tilt",
    -1,
)

# Deterministic confetti seeds: (x_frac, phase, speed, color, shape)
CONFETTI_SPECS = (
    (0.06, 0.12, 0.28, MINT, 0),
    (0.11, 0.67, 0.34, SKY, 1),
    (0.16, 0.31, 0.24, PEACH, 0),
    (0.22, 0.85, 0.31, AMBER, 1),
    (0.28, 0.44, 0.27, LAVENDER, 0),
    (0.35, 0.05, 0.36, MINT, 1),
    (0.42, 0.72, 0.25, PEACH, 0),
    (0.49, 0.19, 0.33, SKY, 1),
    (0.56, 0.58, 0.29, AMBER, 0),
    (0.63, 0.91, 0.26, MINT, 1),
    (0.70, 0.37, 0.35, PEACH, 0),
    (0.76, 0.14, 0.28, SKY, 1),
    (0.82, 0.63, 0.32, LAVENDER, 0),
    (0.88, 0.24, 0.27, MINT, 1),
    (0.93, 0.79, 0.30, PEACH, 0),
    (0.19, 0.51, 0.22, SKY, 0),
    (0.53, 0.88, 0.23, LAVENDER, 1),
    (0.85, 0.47, 0.25, AMBER, 0),
)


# ---------------------------------------------------------------------------
# Safe Data Accessors
# ---------------------------------------------------------------------------
def _get(obj, name, default=None):
    if obj is None:
        return default
    try:
        val = getattr(obj, name, default)
        return default if val is None else val
    except Exception:
        return default


def _ascii(val, default=""):
    if val is None:
        return default
    try:
        s = str(val)
    except Exception:
        return default
    cleaned = s.encode("ascii", "ignore").decode("ascii").strip()
    return cleaned if cleaned else default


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


def _safe_bool(val, default=False):
    if val is None:
        return default
    try:
        return bool(val)
    except Exception:
        return default


def _safe_point(val):
    if val is None:
        return None
    try:
        x = float(val[0])
        y = float(val[1])
        if math.isfinite(x) and math.isfinite(y):
            return (int(round(x)), int(round(y)))
    except Exception:
        pass
    return None


def _is_valid_bgr(img, h, w):
    return (
        isinstance(img, np.ndarray)
        and img.ndim == 3
        and img.shape == (h, w, 3)
        and img.dtype == np.uint8
    )


def _safe_stats(raw):
    tries = 0
    successes = 0
    best_hold = 0.0
    if isinstance(raw, dict):
        tries = max(0, _safe_int(raw.get("tries"), 0))
        successes = max(0, _safe_int(raw.get("successes"), 0))
        best_hold = max(0.0, _safe_float(raw.get("best_hold"), 0.0))
    return tries, successes, best_hold


# ---------------------------------------------------------------------------
# Fast Vector Drawing Primitives (No Per-Pixel Loops)
# ---------------------------------------------------------------------------
def _fill_rounded_rect(img, x, y, w, h, r, color):
    if w <= 0 or h <= 0:
        return
    r = max(0, min(r, w // 2, h // 2))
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
    if w <= 0 or h <= 0 or thickness <= 0:
        return
    r = max(0, min(r, w // 2, h // 2))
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
        _stroke_rounded_rect(img, x, y, w, h, r, border, border_w)


# ---------------------------------------------------------------------------
# Section Renderers
# ---------------------------------------------------------------------------
def _draw_camera_panel(out, g, ui, step, progress, seconds, t, message):
    cam = _get(g, "camera", None)
    if _is_valid_bgr(cam, CAM_H, CAM_W):
        out[CAM_Y : CAM_Y + CAM_H, CAM_X : CAM_X + CAM_W] = cam
    else:
        _fill_rounded_rect(out, CAM_X, CAM_Y, CAM_W, CAM_H, 16, BG_SUBTLE)
        ui.emoji(out, "eyes", CAM_X + CAM_W // 2, CAM_Y + CAM_H // 2 - 24, 64)
        ui.text(
            out,
            "Waiting for camera...",
            CAM_X + CAM_W // 2,
            CAM_Y + CAM_H // 2 + 44,
            22,
            INK_SECONDARY,
            weight=600,
            align="center",
            width=CAM_W - 60,
        )

    hand = _safe_point(_get(g, "hand", None))
    target = _safe_point(_get(g, "target", None))

    # Clamp hand/target to camera bounds if present
    hand_px = None
    if hand is not None and 0 <= hand[0] < CAM_W and 0 <= hand[1] < CAM_H:
        hand_px = (CAM_X + hand[0], CAM_Y + hand[1])

    target_px = None
    if target is not None and 0 <= target[0] < CAM_W and 0 <= target[1] < CAM_H:
        target_px = (CAM_X + target[0], CAM_Y + target[1])

    # Seat hint: gentle rightward chevrons along bottom-left edge (away from hand)
    if step == "seat":
        base_x = CAM_X + 76 + int(round(8.0 * math.sin(t * 3.2)))
        base_y = CAM_Y + CAM_H - 42
        for i in range(3):
            cx = base_x + i * 24
            pts = np.array(
                [[cx - 7, base_y - 11], [cx + 5, base_y], [cx - 7, base_y + 11]],
                dtype=np.int32,
            )
            cv2.polylines(out, [pts], False, WHITE, 6, cv2.LINE_AA)
            cv2.polylines(out, [pts], False, SKY, 3, cv2.LINE_AA)

    if step in FEEL_STEPS:
        draw_feel_camera(out, g, ui, step, progress, t)

    # Lower step: draw animated target ring (and subtle guide line from hand edge)
    if step == "lower" and target_px is not None:
        tx, ty = target_px
        pulse_r = 34 + int(round(5.0 * math.sin(t * 4.5)))
        cv2.circle(out, (tx, ty), pulse_r, WHITE, 4, cv2.LINE_AA)
        cv2.circle(out, (tx, ty), pulse_r, PEACH, 2, cv2.LINE_AA)
        cv2.circle(out, (tx, ty), 22, WHITE, 5, cv2.LINE_AA)
        cv2.circle(out, (tx, ty), 22, PEACH, 3, cv2.LINE_AA)
        cv2.circle(out, (tx, ty), 5, PEACH, -1, cv2.LINE_AA)

        # Dotted guide line from hand perimeter to target perimeter (never over hand)
        if hand_px is not None:
            hx, hy = hand_px
            dx = tx - hx
            dy = ty - hy
            dist = math.hypot(dx, dy)
            if dist > 86.0:
                ux, uy = dx / dist, dy / dist
                start_d = 46.0
                end_d = dist - 34.0
                steps_n = max(2, min(8, int((end_d - start_d) / 14.0)))
                for k in range(steps_n + 1):
                    frac = k / float(steps_n)
                    d = start_d + frac * (end_d - start_d)
                    px = int(round(hx + ux * d))
                    py = int(round(hy + uy * d))
                    cv2.circle(out, (px, py), 4, WHITE, -1, cv2.LINE_AA)
                    cv2.circle(out, (px, py), 2, PEACH, -1, cv2.LINE_AA)

    # Hold-class progress ring around g.hand (open center so hand is never blocked)
    if (step in ("sign", "lift", "ready") or (step == "next" and progress > 0)) and hand_px is not None:
        hx, hy = hand_px
        ring_r = 56
        ring_color = SKY if step == "ready" else MINT
        # Subtle white outer halo + soft track
        cv2.circle(out, (hx, hy), ring_r, WHITE, 10, cv2.LINE_AA)
        cv2.circle(out, (hx, hy), ring_r, BORDER_CARD, 6, cv2.LINE_AA)

        sweep = max(0.0, min(360.0, progress * 360.0))
        if sweep > 1.0:
            cv2.ellipse(
                out,
                (hx, hy),
                (ring_r, ring_r),
                -90.0,
                0.0,
                sweep,
                ring_color,
                7,
                cv2.LINE_AA,
            )

        # Seconds badge above the ring on lift (clamped inside camera bounds)
        if step == "lift":
            badge_w, badge_h = 84, 30
            bx = max(CAM_X + 8, min(CAM_X + CAM_W - badge_w - 8, hx - badge_w // 2))
            by = hy - ring_r - badge_h - 10
            if by < CAM_Y + 8:
                by = min(CAM_Y + CAM_H - badge_h - 8, hy + ring_r + 10)
            _draw_card(out, bx, by, badge_w, badge_h, 15, WHITE, MINT, 2)
            ui.text(
                out,
                "{:.1f}s".format(max(0.0, seconds)),
                bx + badge_w // 2,
                by + 22,
                18,
                MINT_DARK,
                weight=800,
                align="center",
                width=badge_w - 12,
            )

    # Soft milky veil + unmistakable status badge when lost or stopped
    if step in ("lost", "stopped"):
        roi = out[CAM_Y : CAM_Y + CAM_H, CAM_X : CAM_X + CAM_W]
        cv2.convertScaleAbs(roi, dst=roi, alpha=0.76, beta=60)
        is_stopped = step == "stopped"
        pill_bg = CORAL_SOFT if is_stopped else AMBER_SOFT
        pill_bd = CORAL if is_stopped else AMBER
        pill_ink = CORAL_DARK if is_stopped else AMBER_DARK
        pill_txt = "ROBOT STOPPED" if is_stopped else "ROBOT PAUSED"
        pill_emo = "stop" if is_stopped else "pause"
        pw, ph = 248, 44
        px = CAM_X + (CAM_W - pw) // 2
        py = CAM_Y + 18
        _draw_card(out, px, py, pw, ph, 22, pill_bg, pill_bd, 2)
        ui.emoji(out, pill_emo, px + 28, py + ph // 2, 24)
        ui.text(
            out,
            pill_txt,
            px + 48,
            py + 29,
            19,
            pill_ink,
            weight=800,
            align="left",
            width=pw - 60,
        )

    # If step == "done" and g.message is set, show reminder pill at top of camera
    elif step == "done" and message:
        pw, ph = 460, 40
        px = CAM_X + (CAM_W - pw) // 2
        py = CAM_Y + 14
        _draw_card(out, px, py, pw, ph, 20, WHITE, SKY_BORDER, 2)
        ui.text(
            out,
            message,
            px + pw // 2,
            py + 27,
            19,
            INK_PRIMARY,
            weight=700,
            align="center",
            width=pw - 32,
        )

    # Crisp outer frame outside the exact 640x480 image so zero camera pixels are covered
    frame_color = (
        CORAL if step == "stopped"
        else AMBER if step == "lost"
        else BORDER_CARD
    )
    frame_w = 3 if step in ("lost", "stopped") else 2
    _stroke_rounded_rect(
        out,
        CAM_X - 2,
        CAM_Y - 2,
        CAM_W + 4,
        CAM_H + 4,
        12,
        frame_color,
        frame_w,
    )


def _draw_step_dots(out, active_idx, accent_color):
    n = len(JOURNEY_STEPS)
    y = GUIDE_Y + 30
    pill_w = 28
    dot_gap = 22
    extra = 10 if 0 <= active_idx < n else 0
    total_w = (n - 1) * dot_gap + extra
    cur_x = GUIDE_CX - total_w // 2

    for i in range(n):
        if i == active_idx:
            _fill_rounded_rect(out, cur_x - 6, y - 5, pill_w, 10, 5, accent_color)
            cur_x += dot_gap + 10
        elif active_idx > i:
            cv2.circle(out, (cur_x, y), 5, MINT, -1, cv2.LINE_AA)
            cur_x += dot_gap
        else:
            cv2.circle(out, (cur_x, y), 5, BORDER_MUTED, -1, cv2.LINE_AA)
            cur_x += dot_gap


def _draw_confetti(out, t):
    for x_frac, phase, speed, color, shape in CONFETTI_SPECS:
        cy_frac = (phase + t * speed) % 1.0
        cx = GUIDE_X + 24 + int(x_frac * (GUIDE_W - 48))
        cx += int(round(10.0 * math.sin(t * 2.4 + phase * 12.0)))
        cy = GUIDE_Y + 14 + int(cy_frac * (GUIDE_H - 28))
        # Keep center title/emoji clear by keeping confetti softly around outer margins
        if GUIDE_X + 115 < cx < GUIDE_X + GUIDE_W - 115 and GUIDE_Y + 75 < cy < GUIDE_Y + 395:
            continue
        if shape == 0:
            cv2.circle(out, (cx, cy), 5, color, -1, cv2.LINE_AA)
        else:
            ang = t * 3.0 + phase * 10.0
            dx = int(round(7.0 * math.cos(ang)))
            dy = int(round(7.0 * math.sin(ang)))
            cv2.line(out, (cx - dx, cy - dy), (cx + dx, cy + dy), color, 4, cv2.LINE_AA)


FEEL_STEPS = ("feel_up", "feel_left", "feel_out", "feel_right")
ROUND_STEPS = ("home", "reset", "next", "go", "judge", "result", "final", "cheer")


def _draw_guide_panel(out, g, ui, step, progress, seconds, t, message):
    if step in FILMED:
        draw_practice(out, g, ui, step, progress, seconds, message)
        return
    if step in ROUND_STEPS:
        draw_round_card(out, g, ui, step, t)
        return
    cfg = STEP_CONFIG.get(step, DEFAULT_STEP_CFG)
    title, subtitle, hero_emo, sub_emo, badge_bg, accent, anim, dot_idx = cfg

    card_border = (
        CORAL_LIGHT if step == "stopped"
        else AMBER_BORDER if step == "lost"
        else BORDER_CARD
    )
    card_bw = 2 if step in ("lost", "stopped") else 1
    _draw_card(out, GUIDE_X, GUIDE_Y, GUIDE_W, GUIDE_H, 24, BG_CARD, card_border, card_bw)

    # Celebratory confetti on done (behind foreground elements, around margins)
    if step == "done":
        _draw_confetti(out, t)

    # 1. Top journey progress dots
    _draw_step_dots(out, dot_idx, accent)

    # 2. Hero emoji area (>= 150 px, gentle animation from g.t)
    hero_cx = GUIDE_CX
    hero_cy = GUIDE_Y + 148  # 168
    badge_r = 90
    if anim == "pulse":
        badge_r += int(round(4.0 * math.sin(t * 3.0)))
    cv2.circle(out, (hero_cx, hero_cy), badge_r, badge_bg, -1, cv2.LINE_AA)

    dx, dy, angle = 0, 0, 0.0
    if anim == "bob":
        dy = int(round(6.0 * math.sin(t * 2.8)))
        angle = 4.0 * math.sin(t * 2.0)
    elif anim == "bob_down":
        dy = int(round(7.0 * math.sin(t * 3.4)))
    elif anim == "bob_up":
        dy = int(round(-7.0 * math.sin(t * 3.2)))
    elif anim == "tilt":
        angle = 7.0 * math.sin(t * 2.4)
        dy = int(round(3.0 * math.sin(t * 2.4)))
    elif anim == "slide_right":
        dx = int(round(7.0 * math.sin(t * 2.8)))
    elif anim == "pulse":
        dy = int(round(3.0 * math.sin(t * 2.6)))
    elif anim == "celebrate":
        dy = int(round(6.0 * math.sin(t * 3.6)))
        angle = 8.0 * math.sin(t * 3.0)

    ui.emoji(out, hero_emo, hero_cx + dx, hero_cy + dy, 158, angle=angle)

    if sub_emo:
        sx = hero_cx + 80
        sy = hero_cy + 50
        if anim == "slide_right":
            sx += int(round(5.0 * math.sin(t * 3.4)))
        elif anim == "bob_up":
            sy += int(round(-4.0 * math.sin(t * 3.2)))
        cv2.circle(out, (sx, sy), 30, WHITE, -1, cv2.LINE_AA)
        cv2.circle(out, (sx, sy), 30, BORDER_CARD, 1, cv2.LINE_AA)
        ui.emoji(out, sub_emo, sx, sy, 42)

    # 3. Main title (>= 52 px height, readable from 1.5 m)
    ui.text(
        out,
        title,
        GUIDE_CX,
        GUIDE_Y + 310,  # baseline 330
        56,
        INK_PRIMARY,
        weight=800,
        align="center",
        width=GUIDE_W - 48,
    )

    # 4. Friendly subtitle (contrast > 7:1)
    ui.text(
        out,
        subtitle,
        GUIDE_CX,
        GUIDE_Y + 358,  # baseline 378
        24,
        INK_SECONDARY,
        weight=600,
        align="center",
        width=GUIDE_W - 52,
    )

    # 5. Bottom contextual zone (y = 406 .. 482)
    if step == "done":
        tries, successes, best_hold = _safe_stats(_get(g, "stats", None))
        stat_items = (
            ("Tries", str(tries), SKY_SOFT),
            ("Lifts", str(successes), MINT_SOFT),
            ("Best hold", "{:.1f}s".format(best_hold), PEACH_SOFT),
        )
        sw, sh, sgap = 164, 72, 14
        sx0 = GUIDE_CX - (3 * sw + 2 * sgap) // 2
        sy0 = GUIDE_Y + 388  # 408
        for idx, (lbl, val, bg) in enumerate(stat_items):
            bx = sx0 + idx * (sw + sgap)
            _draw_card(out, bx, sy0, sw, sh, 16, bg, None, 0)
            ui.text(
                out,
                lbl,
                bx + sw // 2,
                sy0 + 24,
                15,
                INK_SECONDARY,
                weight=600,
                align="center",
                width=sw - 16,
            )
            ui.text(
                out,
                val,
                bx + sw // 2,
                sy0 + 58,
                27,
                INK_PRIMARY,
                weight=800,
                align="center",
                width=sw - 16,
            )
    elif message:
        if step in ("sign", "lift"):
            bar_w, bar_h = 400, 10
            bx = GUIDE_CX - bar_w // 2
            by = GUIDE_Y + 384
            _fill_rounded_rect(out, bx, by, bar_w, bar_h, 5, BORDER_CARD)
            fw = int(round(bar_w * progress))
            if fw >= 10:
                _fill_rounded_rect(out, bx, by, fw, bar_h, 5, MINT)
            py = GUIDE_Y + 404
        else:
            py = GUIDE_Y + 398
        pw, ph = 516, 52
        px = GUIDE_CX - pw // 2
        _draw_card(out, px, py, pw, ph, 16, SKY_SOFT, SKY_BORDER, 1)
        ui.text(
            out,
            message,
            GUIDE_CX,
            py + 34,
            21,
            INK_PRIMARY,
            weight=700,
            align="center",
            width=pw - 32,
        )
    elif step in ("sign", "lift"):
        bar_w, bar_h = 400, 18
        bx = GUIDE_CX - bar_w // 2
        by = GUIDE_Y + 418
        label = (
            "Hold V: {}%".format(int(round(progress * 100)))
            if step == "sign"
            else "Keep holding"
        )
        ui.text(
            out,
            label,
            GUIDE_CX,
            by - 12,
            19,
            MINT_DARK,
            weight=700,
            align="center",
            width=bar_w,
        )
        _fill_rounded_rect(out, bx, by, bar_w, bar_h, 9, BG_SUBTLE)
        _stroke_rounded_rect(out, bx, by, bar_w, bar_h, 9, BORDER_CARD, 1)
        fw = int(round(bar_w * progress))
        if fw >= 14:
            _fill_rounded_rect(out, bx, by, fw, bar_h, 9, MINT)
    elif step in ("lost", "stopped"):
        pw, ph = 420, 48
        px = GUIDE_CX - pw // 2
        py = GUIDE_Y + 402
        if step == "stopped":
            draw_button(out, ui, RESUME, "Resume", "G", style="main")
        else:
            _draw_card(out, px, py, pw, ph, 16, AMBER_SOFT, AMBER_BORDER, 1)
            ui.text(
                out,
                "The robot is holding still",
                GUIDE_CX,
                py + 31,
                20,
                AMBER_DARK,
                weight=700,
                align="center",
                width=pw - 28,
            )


def _draw_robot_panel(out, g, ui, step):
    card_border = (
        CORAL_LIGHT if step == "stopped"
        else AMBER_BORDER if step == "lost"
        else BORDER_CARD
    )
    card_bw = 2 if step in ("lost", "stopped") else 1
    _draw_card(out, ROB_X, ROB_Y, ROB_W, ROB_H, 20, BG_CARD, card_border, card_bw)

    # Paste exact 320x440 robot image inside the lower area (y = 60..500)
    robot = _get(g, "robot", None)
    if _is_valid_bgr(robot, ROB_IMG_H, ROB_W):
        out[ROB_IMG_Y : ROB_IMG_Y + ROB_IMG_H, ROB_X : ROB_X + ROB_W] = robot
        if step in ("lost", "stopped"):
            roi = out[ROB_IMG_Y : ROB_IMG_Y + ROB_IMG_H, ROB_X : ROB_X + ROB_W]
            cv2.convertScaleAbs(roi, dst=roi, alpha=0.82, beta=46)
    else:
        ui.emoji(out, "robot", ROB_X + ROB_W // 2, ROB_IMG_Y + ROB_IMG_H // 2 - 20, 76)
        ui.text(
            out,
            "3D arm preview",
            ROB_X + ROB_W // 2,
            ROB_IMG_Y + ROB_IMG_H // 2 + 46,
            18,
            INK_MUTED,
            weight=600,
            align="center",
            width=ROB_W - 40,
        )

    # Redraw crisp card border on top of pasted image edges
    _stroke_rounded_rect(out, ROB_X, ROB_Y, ROB_W, ROB_H, 20, card_border, card_bw)

    # Header strip (y = 20..60)
    ui.emoji(out, "robot", ROB_X + 26, ROB_Y + 21, 22)
    ui.text(
        out,
        "Robot Arm",
        ROB_X + 44,
        ROB_Y + 27,
        16,
        INK_SECONDARY,
        weight=700,
        align="left",
        width=130,
    )

    if step == "stopped":
        st_txt, st_bg, st_ink = "Stopped", CORAL_SOFT, CORAL_DARK
    elif step == "lost":
        st_txt, st_bg, st_ink = "Paused", AMBER_SOFT, AMBER_DARK
    elif _get(g, "moving", False) is True:
        st_txt, st_bg, st_ink = "Moving", AMBER_SOFT, AMBER_DARK
    elif step in ("seat", "pose", "sign", "reset", "next", "judge", "result", "final", "cheer"):
        st_txt, st_bg, st_ink = "Waiting", SKY_SOFT, SKY_DARK
    elif step in ("ready", "lower", "fist", "lift", "open", "done", "go", "home") or step in FEEL_STEPS:
        st_txt, st_bg, st_ink = "Active", MINT_SOFT, MINT_DARK
    else:
        st_txt, st_bg, st_ink = "Standby", BG_SUBTLE, INK_SECONDARY

    pw, ph = 94, 26
    px = ROB_X + ROB_W - pw - 14
    py = ROB_Y + 8
    _fill_rounded_rect(out, px, py, pw, ph, 13, st_bg)
    ui.text(
        out,
        st_txt,
        px + pw // 2,
        py + 19,
        14,
        st_ink,
        weight=700,
        align="center",
        width=pw - 12,
    )


def _draw_tracking(out, g, ui):
    """Which version of following the arm uses (guide.VERSIONS): a button while it can be changed, else only told."""
    tracking = _get(g, "tracking", None)
    if not isinstance(tracking, (list, tuple)) or len(tracking) != 2:
        return
    name, about = (_ascii(v) for v in tracking)
    x, y, w, h = TRACKING
    ui.text(out, about, x + w // 2, y - 9, 15, INK_SECONDARY, weight=600, align="center", width=w)
    if _get(g, "may_change", False) is True:
        draw_button(out, ui, TRACKING, name, "A", style="quiet" if name.startswith("V1") else "main")
    else:
        ui.text(out, name, x + w // 2, y + 34, 19, INK_SECONDARY, weight=700, align="center", width=w - 20)


def _skips(g):
    return _get(g, "practising", False) is True and _ascii(_get(g, "step", "")).lower() not in ("stopped", "home", "")


def buttons(g):
    """{key: (x, y, w, h)} of everything that can be pressed now; hand_link.py asks for it on a click."""
    step = _ascii(_get(g, "step", "")).lower()
    now = {**BAR_BUTTONS, **({"t": SKIP} if _skips(g) else {}), **BUTTONS.get(step, {})}
    if _get(g, "may_change", False) is True:
        now["a"] = TRACKING
    if step == "done":
        now["n"] = AGAIN
    if step == "stopped":
        now["G"] = RESUME                     # beside the small one in the bar
    return now


def _draw_bottom_bar(out, g, ui, fault):
    _draw_card(out, BAR_X, BAR_Y, BAR_W, BAR_H, 20, BG_CARD, BORDER_CARD, 1)

    # Fixed key-hint buttons (positions never shift)
    # 1. Red "S  STOP" — most prominent control
    _draw_card(out, 34, 528, 180, 52, 16, CORAL, CORAL_BORDER, 2)
    ui.text(out, "S  STOP", 124, 563, 24, WHITE, weight=800, align="center", width=160)

    # 2. "G Resume" — grayed out when fault is True
    if fault:
        g_bg, g_bd, g_ink = BG_SUBTLE, BORDER_MUTED, INK_DISABLED
    else:
        g_bg, g_bd, g_ink = MINT_SOFT, MINT_BORDER, INK_PRIMARY
    _draw_card(out, 230, 532, 158, 44, 14, g_bg, g_bd, 1)
    ui.text(out, "G  Resume", 309, 561, 19, g_ink, weight=700, align="center", width=140)

    # 3. "R New person" — grayed out when fault is True
    if fault:
        r_bg, r_bd, r_ink = BG_SUBTLE, BORDER_MUTED, INK_DISABLED
    else:
        r_bg, r_bd, r_ink = SKY_SOFT, SKY_BORDER, INK_PRIMARY
    _draw_card(out, 402, 532, 194, 44, 14, r_bg, r_bd, 1)
    ui.text(out, "R  New person", 499, 561, 19, r_ink, weight=700, align="center", width=176)

    # 4. "Q Exit" — always enabled
    _draw_card(out, 610, 532, 116, 44, 14, BG_SUBTLE, BORDER_MUTED, 1)
    ui.text(out, "Q  Exit", 668, 561, 19, INK_SECONDARY, weight=700, align="center", width=100)

    # What the staff must know (g.warn)
    warn = _ascii(_get(g, "warn", None))
    draw_button(out, ui, BAR_BUTTONS["h"], "Free arm", "H", style="main" if warn and "Press H" in warn else "quiet")
    x, w = 926, 490
    if _skips(g):
        draw_button(out, ui, SKIP, "Skip practice", "T", style="quiet")
        x, w = SKIP[0] + SKIP[2] + 14, w - SKIP[2] - 14
    if warn:
        _draw_card(out, x, 530, w, 48, 14, AMBER_SOFT, AMBER, 2)
        ui.emoji(out, "eyes", x + 24, 554, 20)
        ui.text(out, warn, x + 44, 560, 18, AMBER_DARK, weight=700, width=w - 60)

    # Small, subtle technical info on far right (recording, clock, fps)
    recording = _safe_bool(_get(g, "recording", False), False)
    clock_str = _ascii(_get(g, "clock", None))
    fps_val = _safe_float(_get(g, "fps", None), -1.0)

    parts = []
    if recording:
        parts.append("REC")
    if clock_str:
        parts.append(clock_str)
    if fps_val >= 0.0:
        parts.append("{} fps".format(int(round(fps_val))))

    if parts:
        tech_str = "   ".join(parts)
        right_x = BAR_X + BAR_W - 18
        tw = ui.text(
            out,
            tech_str,
            right_x,
            BAR_Y + 42,
            15,
            INK_MUTED,
            weight=500,
            align="right",
            width=236,
        )
        if recording and isinstance(tw, (int, float)):
            dot_x = int(round(right_x - tw - 12))
            if dot_x > 1330:
                cv2.circle(out, (dot_x, BAR_Y + 36), 4, REC_RED, -1, cv2.LINE_AA)


# ---------------------------------------------------------------------------
# Public Entry Point
# ---------------------------------------------------------------------------
def draw_play(out, g, ui):
    """Redraw the 1624x608 BGR main window buffer in place. Returns None."""
    if out is None or not isinstance(out, np.ndarray) or out.ndim != 3:
        return None
    if out.shape[0] < WIN_H or out.shape[1] < WIN_W or out.shape[2] < 3:
        return None

    # Full background clear
    out[:] = BG_WIN

    step = _ascii(_get(g, "step", "")).lower()
    progress = max(0.0, min(1.0, _safe_float(_get(g, "progress", 0.0), 0.0)))
    seconds = max(0.0, _safe_float(_get(g, "seconds", 0.0), 0.0))
    t = _safe_float(_get(g, "t", 0.0), 0.0)
    message = _ascii(_get(g, "message", None))
    fault = _safe_bool(_get(g, "fault", False), False)

    _draw_camera_panel(out, g, ui, step, progress, seconds, t, message)
    _draw_guide_panel(out, g, ui, step, progress, seconds, t, message)
    if step not in FILMED:                      # the practice card reaches to the right edge, with the live arm in it
        # After the last round the arm is done, and its place is for the questionnaire.
        if step not in ("final", "cheer") or not draw_survey(out, g, ui, t):
            _draw_robot_panel(out, g, ui, step)
            _draw_tracking(out, g, ui)
    _draw_bottom_bar(out, g, ui, fault)

    return None
