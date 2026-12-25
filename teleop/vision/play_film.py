"""The practice and watch-first tutorial pages: emoji-led motion with live robot arm.

Designed in the same visual language as play_view.py, play_rounds.py, and play_feel.py.
The films are JPEG sequences in assets/film.npz at 12 FPS (used by draw_watch).
draw_watch: full-window overview film before practice.
draw_practice: wide practice card (x 680..1603, y 20..499) with hero emoji on the left
and a large live robot arm view on the right.
"""
import functools
import math
from pathlib import Path

import cv2
import numpy as np

from play_rounds import (
    AMBER,
    AMBER_DARK,
    AMBER_SOFT,
    BG_CARD,
    BG_SUBTLE,
    BORDER_CARD,
    BORDER_MUTED,
    CARD_H,
    CARD_R,
    CARD_X,
    CARD_Y,
    INK_MUTED,
    INK_PRIMARY,
    INK_SECONDARY,
    LEMON_SOFT,
    MINT,
    MINT_BORDER,
    MINT_DARK,
    MINT_SOFT,
    PEACH,
    PEACH_DARK,
    PEACH_SOFT,
    SKY,
    SKY_BORDER,
    SKY_DARK,
    SKY_SOFT,
    WHITE,
    _draw_burst_rays,
    _draw_capsule,
    _draw_card,
    _draw_confetti,
    _draw_pill,
    _fill_rounded_rect,
    _is_valid_image,
    _pop_scale,
    _safe_float,
    _stroke_rounded_rect,
    draw_button,
)

# ---------------------------------------------------------------------------
# Public Constants & Layout Geometry
# ---------------------------------------------------------------------------
FILM = Path(__file__).with_name("assets") / "film.npz"
FPS = 12

X, Y, W, H = CARD_X, CARD_Y, 924, CARD_H             # 680, 20, 924, 480 (x 680..1603, y 20..499)
WIN_W, WIN_H = 1624, 608

BG_WIN = (251, 248, 246)                             # soft cool-white canvas (matches play_view.py)

LIVE = (1120, 40, 464, 424)                          # live robot arm on right side of practice card
LEFT_X = X + 22                                      # 702
LEFT_W = LIVE[0] - LEFT_X - 22                       # 396
LEFT_CX = LEFT_X + LEFT_W // 2                       # 900

WATCH = (44, 94, 928, 464)                           # exact 2:1 inside left card (28, 78, 960, 508)
WATCH_BUTTONS = {
    "next": (1036, 490, 532, 74),
    "back": (1456, 20, 140, 48),
}
AGAIN = (LEFT_CX - 170, Y + 402, 340, 56)            # key N, inside left task zone, clear of LIVE

# step: (film, title, below, big_emoji, small_emoji, way, tint_bg)
STEPS = {
    "feel_up": ("up", "Hand up", "The robot hand goes up", "open_hand", "up", (0, -1), SKY_SOFT),
    "feel_left": ("left", "Hand left, close to your face", "The robot turns left, to the bowl", "open_hand", "bowl", (-1, 0), SKY_SOFT),
    "feel_out": ("out", "Hand to the camera", "The robot only gets longer", "open_hand", "robot", None, PEACH_SOFT),
    "feel_right": ("right", "Hand right", "The robot turns right, to the sponge", "open_hand", "sponge", (1, 0), SKY_SOFT),
    "lower": ("lower", "Hand down, over the sponge", "Look at the robot. Keep your hand open", "open_hand", "sponge", (0, 1), PEACH_SOFT),
    "fist": ("fist", "Make a fist", "The robot grabs the sponge", "fist", "sponge", (0, 0), PEACH_SOFT),
    "lift": ("lift", "Lift it and hold", "Keep your fist closed for 3 seconds", "fist", "up", (0, -1), MINT_SOFT),
    "open": ("open", "Left to the bowl, then open", "Stay high until you are over the bowl", "open_hand", "bowl", (-1, 0), SKY_SOFT),
    "done": ("done", "Practice is over!", "Missed the sponge? Try once more", "star", "sparkles", (0, -1), LEMON_SOFT),
}

COUNTED = ("feel_up", "feel_left", "feel_out", "feel_right", "lower", "fist", "lift", "open")

# Whole-film story: (end_sec, hand_action, robot_action, emoji)
STORY = (
    (1.3, "You are the robot", "Your shoulder is its base. Start with your elbow bent", "robot"),
    (3.7, "Hand up", "It goes up", "up"),
    (7.8, "Hand left, close to your face", "It turns left, to the bowl", "bowl"),
    (11.2, "Hand to the camera", "It only gets longer. It does not turn", "open_hand"),
    (13.3, "Hand right", "It turns right, to the sponge", "sponge"),
    (14.7, "Hand down", "It goes down to the sponge", "down"),
    (15.7, "Make a fist", "It grabs", "fist"),
    (17.1, "Hand up", "The sponge comes along", "up"),
    (19.2, "Hand left again", "Stay high, over the bowl", "bowl"),
    (99.0, "Open your hand", "The sponge drops into the bowl", "open_hand"),
)

# Per-story-segment choreography: (big_emoji, badge_emoji, way, tint_bg, accent, border)
_STORY_VISUALS = (
    ("robot", None, "nod", SKY_SOFT, SKY, SKY_BORDER),
    ("open_hand", "up", (0, -1), SKY_SOFT, SKY, SKY_BORDER),
    ("open_hand", "bowl", (-1, 0), SKY_SOFT, SKY, SKY_BORDER),
    ("open_hand", "robot", None, PEACH_SOFT, PEACH, AMBER),
    ("open_hand", "sponge", (1, 0), SKY_SOFT, SKY, SKY_BORDER),
    ("open_hand", "sponge", (0, 1), PEACH_SOFT, PEACH, AMBER),
    ("fist", "sponge", (0, 0), PEACH_SOFT, PEACH, AMBER),
    ("fist", "up", (0, -1), MINT_SOFT, MINT, MINT_BORDER),
    ("fist", "bowl", (-1, 0), SKY_SOFT, SKY, SKY_BORDER),
    ("open_hand", "bowl", "open", MINT_SOFT, MINT, MINT_BORDER),
)

_STEP_ACCENT = {
    "feel_up": (SKY, SKY_BORDER),
    "feel_left": (SKY, SKY_BORDER),
    "feel_out": (PEACH, AMBER),
    "feel_right": (SKY, SKY_BORDER),
    "lower": (PEACH, AMBER),
    "fist": (PEACH, AMBER),
    "lift": (MINT, MINT_BORDER),
    "open": (SKY, SKY_BORDER),
    "done": (MINT, MINT_BORDER),
}


# ---------------------------------------------------------------------------
# Film Loading (kept verbatim)
# ---------------------------------------------------------------------------
@functools.lru_cache(maxsize=1)
def _films():
    """{name: [JPEG bytes]}; empty if the file is missing: the words alone must do, the window never stops for it."""
    try:
        with np.load(FILM) as f:
            data = {k: f[k] for k in f.files}
        out = {}
        for k in data:
            if "at_" + k in data:                   # each picture once, and in which order they are shown
                at = data["at_" + k]
                once = [data[k][a:b] for a, b in zip(at, at[1:])]
                out[k] = [once[i] for i in data["seq_" + k]]
        return out
    except Exception as exc:  # noqa: BLE001
        print(f"Tutorial film not loaded: {exc}", flush=True)
        return {}


@functools.lru_cache(maxsize=4)
def _picture(name, i, size):
    try:
        img = cv2.imdecode(_films()[name][i], cv2.IMREAD_COLOR)
        return img if (img.shape[1], img.shape[0]) == size else cv2.resize(img, size, interpolation=cv2.INTER_AREA)
    except Exception:  # noqa: BLE001
        return None


def film_seconds(name):
    return len(_films().get(name, ())) / FPS


# ---------------------------------------------------------------------------
# Fast Helpers & Rounded-Corner Blitting
# ---------------------------------------------------------------------------
def _clean_text(val):
    if val is None:
        return ""
    try:
        s = str(val)
    except Exception:
        return ""
    return "".join(c if 32 <= ord(c) < 127 else " " for c in s).strip()


def _clamp01(val):
    return max(0.0, min(1.0, _safe_float(val, 0.0)))


def _blend(c0, c1, frac):
    f = max(0.0, min(1.0, float(frac)))
    return (
        int(round(c0[0] + (c1[0] - c0[0]) * f)),
        int(round(c0[1] + (c1[1] - c0[1]) * f)),
        int(round(c0[2] + (c1[2] - c0[2]) * f)),
    )


def _split_title(title):
    if len(title) <= 20:
        return (title,)
    if ", " in title:
        a, b = title.split(", ", 1)
        return (a + ",", b)
    words = title.split()
    if len(words) < 2:
        return (title,)
    best_i, best_diff = 1, len(title)
    for i in range(1, len(words)):
        diff = abs(len(" ".join(words[:i])) - len(" ".join(words[i:])))
        if diff < best_diff:
            best_diff = diff
            best_i = i
    return (" ".join(words[:best_i]), " ".join(words[best_i:]))


@functools.lru_cache(maxsize=8)
def _corner_masks(r):
    """Precompute the 4 tiny (r x r) boolean outside-corner masks for fast rounded blitting."""
    d = 2 * r
    full = np.zeros((d, d), np.uint8)
    cv2.circle(full, (r, r), r, 255, -1, cv2.LINE_AA)
    return (
        full[:r, :r] < 128,      # top-left
        full[:r, r:] < 128,      # top-right
        full[r:, :r] < 128,      # bottom-left
        full[r:, r:] < 128,      # bottom-right
    )


def _round_corners(out, rect, r, outside, border_color, border_w):
    x, y, w, h = rect
    r = max(1, min(int(r), w // 2, h // 2))
    tl, tr, bl, br = _corner_masks(r)
    out[y : y + r, x : x + r][tl] = outside
    out[y : y + r, x + w - r : x + w][tr] = outside
    out[y + h - r : y + h, x : x + r][bl] = outside
    out[y + h - r : y + h, x + w - r : x + w][br] = outside
    if border_color is not None and border_w > 0:
        _stroke_rounded_rect(out, x, y, w, h, r, border_color, border_w)


def _show_film(out, ui, name, seconds, rect, r, outside, border_color, border_w):
    x, y, w, h = rect
    frames = _films().get(name, ())
    n = len(frames)
    img = None
    if n > 0:
        sec = max(0.0, _safe_float(seconds, 0.0))
        idx = int(sec * FPS) % n
        img = _picture(name, idx, (w, h))
    if img is not None and img.shape[0] == h and img.shape[1] == w:
        out[y : y + h, x : x + w] = img
        _round_corners(out, rect, r, outside, border_color, border_w)
    else:
        _draw_card(out, x, y, w, h, r, BG_SUBTLE, border_color, border_w)
        if ui is not None:
            ui.emoji(out, "robot", x + w // 2, y + h // 2, min(72, h // 3))


def _draw_progress_bar(out, x, y, w, h, part, fill=MINT):
    r = max(2, h // 2)
    _fill_rounded_rect(out, x, y, w, h, r, BG_SUBTLE)
    _stroke_rounded_rect(out, x, y, w, h, r, BORDER_CARD, 1)
    p = _clamp01(part)
    fw = int(round(w * p))
    if fw >= h:
        _fill_rounded_rect(out, x, y, fw, h, r, fill)
    elif fw > 2:
        _fill_rounded_rect(out, x, y, h, h, r, fill)


def _draw_soft_chevron(out, cx, cy, dx, dy, size, color, radius=2):
    px, py = -dy, dx
    tip = (cx + dx * size * 0.42, cy + dy * size * 0.42)
    w1 = (cx - dx * size * 0.42 + px * size * 0.72, cy - dy * size * 0.42 + py * size * 0.72)
    w2 = (cx - dx * size * 0.42 - px * size * 0.72, cy - dy * size * 0.42 - py * size * 0.72)
    _draw_capsule(out, w1, tip, radius, color)
    _draw_capsule(out, w2, tip, radius, color)


# ---------------------------------------------------------------------------
# Expressive Emoji Choreography (Anticipate -> Glide -> Hold -> Rebound)
# ---------------------------------------------------------------------------
def _motion_cycle(t, period=2.35):
    """Return (u, vel) in [-0.18, 1.05]: anticipate, glide, hold steady, soft return."""
    p = (max(0.0, t) % period) / period
    if p < 0.14:
        # Anticipation: slight pullback before moving
        s = p / 0.14
        return -0.18 * math.sin(math.pi * s), -0.4 * math.cos(math.pi * s)
    if p < 0.56:
        # Smooth cubic ease-out glide with subtle settle overshoot
        s = (p - 0.14) / 0.42
        u = 1.0 - (1.0 - s) ** 3 + 0.05 * math.sin(math.pi * s)
        vel = 3.0 * (1.0 - s) ** 2
        return u, vel
    if p < 0.78:
        # Hold steady at target so the destination is unmistakable
        return 1.0, 0.0
    # Gentle cosine return
    s = (p - 0.78) / 0.22
    return 0.5 + 0.5 * math.cos(math.pi * s), -0.8 * math.sin(math.pi * s)


def _draw_animated_hero(out, ui, cx, cy, radius, big, small, way, tint, accent, border, t,
                        done=False, age=1.0, emoji_scale=1.66):
    """Draw the hero emoji medallion with choreographed motion, directional cues, and celebration."""
    pop = _pop_scale(max(0.0, age))
    bg = MINT_SOFT if done else tint
    ring_col = MINT if done else border
    cue_col = MINT if done else accent

    # Medallion circle
    cv2.circle(out, (cx, cy), radius, bg, -1, cv2.LINE_AA)
    cv2.circle(out, (cx, cy), radius, ring_col, 2, cv2.LINE_AA)

    base_sz = int(round(radius * emoji_scale))
    dx, dy, angle = 0.0, 0.0, 0.0
    size = float(base_sz)

    if done or big == "star":
        # Joyful celebration: burst rays + bouncy hop + tilt
        _draw_burst_rays(out, cx, cy, radius + 4, radius + 12, MINT, t)
        bounce = abs(math.sin(t * 4.4))
        dy = -6.0 * bounce
        angle = 8.0 * math.sin(t * 3.8)
        size = base_sz * (1.0 + 0.05 * bounce)
    elif way is None:
        # "Hand to the camera": pull back slightly, then grow boldly toward the viewer
        u, _ = _motion_cycle(t, period=2.2)
        u_pos = max(0.0, u)
        ring_r = int(round(radius * (0.48 + 0.44 * u_pos)))
        cv2.circle(out, (cx, cy), ring_r, _blend(bg, cue_col, 0.45), 2, cv2.LINE_AA)
        if u_pos > 0.45:
            for deg in (45, 135, 225, 315):
                rad = math.radians(deg)
                r0 = radius * (0.76 + 0.08 * u_pos)
                r1 = r0 + 7.0
                p0 = (cx + r0 * math.cos(rad), cy + r0 * math.sin(rad))
                p1 = (cx + r1 * math.cos(rad), cy + r1 * math.sin(rad))
                _draw_capsule(out, p0, p1, 2, cue_col)
        size = base_sz * (0.88 + 0.32 * u)
        angle = 2.0 * math.sin(t * 2.2)
    elif way == (0, 0):
        # "Make a fist": relaxed -> sharp squeeze inward + firm grip hold -> release
        u, _ = _motion_cycle(t, period=2.0)
        u_pos = max(0.0, u)
        size = base_sz * (1.06 - 0.20 * u_pos)
        if u_pos > 0.78:
            dx = 1.5 * math.sin(t * 24.0)
            for deg in (0, 90, 180, 270):
                rad = math.radians(deg)
                r_out = radius * 0.88
                r_in = r_out - 8.0
                p0 = (cx + r_out * math.cos(rad), cy + r_out * math.sin(rad))
                p1 = (cx + r_in * math.cos(rad), cy + r_in * math.sin(rad))
                _draw_capsule(out, p0, p1, 2, cue_col)
    elif way == "nod":
        # Friendly robot intro nod
        dy = 4.0 * math.sin(t * 2.8)
        angle = 5.0 * math.sin(t * 2.0)
    elif way == "open":
        # "Open your hand": bloom outward from slightly closed to wide open
        u, _ = _motion_cycle(t, period=2.1)
        u_pos = max(0.0, u)
        size = base_sz * (0.86 + 0.22 * u_pos)
        angle = 6.0 * math.sin(math.pi * u_pos)
        if u_pos > 0.6:
            _draw_burst_rays(out, cx, cy, radius - 6, radius + 2, cue_col, t)
    else:
        # Directional glide: anticipate -> glide -> hold -> soft return
        wx, wy = float(way[0]), float(way[1])
        u, vel = _motion_cycle(t, period=2.35)
        span_x = radius * 0.28
        span_y = radius * 0.24
        offset = u - 0.42
        dx = wx * span_x * offset
        dy = wy * span_y * offset
        if wx != 0.0:
            angle = -wx * (6.0 * vel + 3.0 * u)
        else:
            angle = 3.0 * math.sin(t * 2.4)

        # Two subtle directional chevrons inside the medallion pointing the target way
        for k in range(2):
            wave = 0.5 + 0.5 * math.sin(t * 4.5 - k * 1.1)
            ch_col = _blend(bg, cue_col, 0.35 + 0.55 * wave)
            dist = radius * (0.56 + 0.20 * k)
            _draw_soft_chevron(out, cx + wx * dist, cy + wy * dist, wx, wy, max(8, radius // 6), ch_col, radius=2)

    final_sz = max(16, int(round(size * pop)))
    ui.emoji(out, big, int(round(cx + dx)), int(round(cy + dy)), final_sz, angle=angle)

    # Secondary badge emoji (placed cleanly inside safe margin, never hugging card edges)
    badge_emo = "star" if done else small
    if badge_emo:
        badge_r = max(18, int(round(radius * 0.36)))
        side = -1 if way == (-1, 0) else 1
        bx = cx + side * int(round(radius * 0.78))
        by = cy + int(round(radius * 0.64))
        cv2.circle(out, (bx, by), badge_r, WHITE, -1, cv2.LINE_AA)
        cv2.circle(out, (bx, by), badge_r, MINT_BORDER if done else BORDER_CARD, 2, cv2.LINE_AA)
        ui.emoji(out, badge_emo, bx, by, int(round(badge_r * 1.42)))


# ---------------------------------------------------------------------------
# Page 1: Wide Practice Card (strictly x 680..1603, y 20..499)
# ---------------------------------------------------------------------------
def _draw_practice_header(out, ui, step, done):
    if step in COUNTED:
        idx = COUNTED.index(step)
        n = len(COUNTED)
        pill_bg = MINT_SOFT if done else SKY_SOFT
        pill_bdr = MINT_BORDER if done else SKY_BORDER
        pill_ink = MINT_DARK if done else SKY_DARK
        pw, ph = 166, 32
        px, py = LEFT_X, Y + 16
        _draw_card(out, px, py, pw, ph, ph // 2, pill_bg, pill_bdr, 1)
        ui.text(out, f"Practice {idx + 1} of {n}", px + pw // 2, py + 23, 18, pill_ink,
                weight=800, align="center", width=pw - 16)

        # 8-step capsule-and-dot strip aligned to right edge of left task zone
        dot_y = py + ph // 2
        dot_gap = 20
        cap_w = 24
        extra = cap_w - 10
        total_w = (n - 1) * dot_gap + extra
        cur_x = LEFT_X + LEFT_W - 6 - total_w
        accent = MINT if done else _STEP_ACCENT.get(step, (SKY, SKY_BORDER))[0]
        for k in range(n):
            if k == idx:
                _fill_rounded_rect(out, cur_x - 5, dot_y - 5, cap_w, 10, 5, accent)
                cur_x += dot_gap + extra
            elif k < idx:
                cv2.circle(out, (cur_x, dot_y), 5, MINT, -1, cv2.LINE_AA)
                cur_x += dot_gap
            else:
                cv2.circle(out, (cur_x, dot_y), 5, BORDER_MUTED, -1, cv2.LINE_AA)
                cur_x += dot_gap
    else:
        _draw_pill(out, ui, "All 8 steps done!", LEFT_CX, Y + 32,
                   MINT_SOFT, MINT_BORDER, MINT_DARK, size=19, min_w=210)


def _draw_live_robot(out, g, ui, done):
    lx, ly, lw, lh = LIVE
    bdr = MINT if done else BORDER_CARD
    bw = 3 if done else 1

    rb = getattr(g, "robot_big", None) if g is not None else None
    valid = (
        isinstance(rb, np.ndarray)
        and rb.ndim == 3
        and rb.dtype == np.uint8
        and rb.shape == (lh, lw, 3)
    )
    if valid:
        out[ly : ly + lh, lx : lx + lw] = rb
        _round_corners(out, LIVE, 18, BG_CARD, bdr, bw)
        # Subtle "Live" badge in top-right corner
        tw, th = 68, 26
        tx, ty = lx + lw - tw - 12, ly + 12
        _draw_card(out, tx, ty, tw, th, th // 2, WHITE, MINT_BORDER, 1)
        cv2.circle(out, (tx + 15, ty + th // 2), 4, MINT, -1, cv2.LINE_AA)
        ui.text(out, "Live", tx + 25, ty + 19, 15, MINT_DARK, weight=700, align="left", width=tw - 30)
    else:
        _draw_card(out, lx, ly, lw, lh, 18, BG_SUBTLE, bdr, bw)
        ui.emoji(out, "robot", lx + lw // 2, ly + lh // 2, 92)

    # Subtle tracking version name tucked below the live view
    tracking = getattr(g, "tracking", None) if g is not None else None
    if isinstance(tracking, (list, tuple)) and len(tracking) >= 1:
        name = _clean_text(tracking[0])
        if name:
            ui.text(out, name, lx + lw - 4, ly + lh + 23, 15, INK_MUTED,
                    weight=600, align="right", width=lw - 16)


def draw_practice(out, g, ui, step, progress, seconds, message):
    """Draw the wide practice card strictly inside x 680..1603, y 20..499."""
    if not _is_valid_image(out) or ui is None:
        return
    if out.shape[0] < Y + H or out.shape[1] < X + W:
        return

    step_key = step if step in STEPS else "feel_up"
    _, title, below, big_emo, small_emo, way, tint = STEPS[step_key]
    accent, bdr_tint = _STEP_ACCENT.get(step_key, (SKY, SKY_BORDER))

    done = bool(getattr(g, "got", False)) if g is not None else False
    t = max(0.0, _safe_float(getattr(g, "age", 0.0) if g is not None else 0.0, 0.0))
    prog = _clamp01(progress)
    secs = min(3.0, max(0.0, _safe_float(seconds, 0.0)))
    msg = _clean_text(message)

    # Outer white card spanning x 680..1603, y 20..499
    card_border = MINT if done else BORDER_CARD
    card_bw = 3 if done else 1
    _draw_card(out, X, Y, W, H, CARD_R, BG_CARD, card_border, card_bw)

    if step_key == "done":
        _draw_confetti(out, t, dense=False, clear_box=(LEFT_X + 48, Y + 52, LEFT_X + LEFT_W - 48, Y + 392))

    # Right side: large live robot arm view + subtle tracking name
    _draw_live_robot(out, g, ui, done)

    # Left side 1: step pill + 8-dot progress strip
    _draw_practice_header(out, ui, step_key, done)

    # Left side 2: large hero emoji medallion (diameter 172, emoji >= 154 px)
    _draw_animated_hero(
        out, ui, LEFT_CX, Y + 148, 86,
        big_emo, small_emo, way, tint, accent, bdr_tint,
        t, done=done, age=t, emoji_scale=1.80,
    )

    # Left side 3: title (1 or 2 lines in fixed vertical band) + fixed subtitle / "Got it!" slot
    title_col = MINT_DARK if done else INK_PRIMARY
    lines = _split_title(title)
    if len(lines) == 1:
        ui.text(out, lines[0], LEFT_CX, Y + 294, 42, title_col, weight=800, align="center", width=LEFT_W)
    else:
        ui.text(out, lines[0], LEFT_CX, Y + 276, 36, title_col, weight=800, align="center", width=LEFT_W)
        ui.text(out, lines[1], LEFT_CX, Y + 316, 36, title_col, weight=800, align="center", width=LEFT_W)

    if done:
        gw, gh = 148, 34
        gy = Y + 334
        _draw_card(out, LEFT_CX - gw // 2, gy, gw, gh, gh // 2, MINT_SOFT, MINT_BORDER, 1)
        ui.text(out, "Got it!", LEFT_CX, gy + 24, 22, MINT_DARK, weight=800, align="center", width=gw - 16)
    elif step_key in COUNTED[:4] and prog >= 1.0:
        ui.text(out, "Good. Stay there", LEFT_CX, Y + 358, 24, MINT_DARK, weight=800, align="center", width=LEFT_W)
    else:
        ui.text(out, below, LEFT_CX, Y + 358, 22, INK_SECONDARY, weight=600, align="center", width=LEFT_W)

    # Left side 4: fixed footer slots (never shift elements above)
    if step_key == "done":
        draw_button(out, ui, AGAIN, "Practise again", "N", style="quiet")
        return

    # Fixed slot for amber hint banner (y = 400..439)
    if msg and not done:
        _draw_card(out, LEFT_X, Y + 380, LEFT_W, 40, 12, AMBER_SOFT, AMBER, 2)
        ui.text(out, msg, LEFT_CX, Y + 407, 20, AMBER_DARK, weight=800, align="center", width=LEFT_W - 20)

    # Fixed slot for progress bar + lift seconds (y = 455..471)
    if step_key == "lift":
        _draw_progress_bar(out, LEFT_X, Y + 435, LEFT_W - 88, 16, prog)
        ui.text(out, f"{secs:.1f} s", LEFT_X + LEFT_W, Y + 450, 22, MINT_DARK,
                weight=800, align="right", width=80)
    elif step_key in COUNTED[:4]:
        _draw_progress_bar(out, LEFT_X, Y + 435, LEFT_W, 16, prog)


# ---------------------------------------------------------------------------
# Page 2: Full-Window Watch-First Page (1624 x 608)
# ---------------------------------------------------------------------------
def _draw_story_dots(out, idx, n, cx, y, accent):
    dot_gap = 22
    cap_w = 28
    extra = cap_w - 10
    total_w = (n - 1) * dot_gap + extra
    cur_x = cx - total_w // 2
    for k in range(n):
        if k == idx:
            _fill_rounded_rect(out, cur_x - 5, y - 5, cap_w, 10, 5, accent)
            cur_x += dot_gap + extra
        elif k < idx:
            cv2.circle(out, (cur_x, y), 5, MINT, -1, cv2.LINE_AA)
            cur_x += dot_gap
        else:
            cv2.circle(out, (cur_x, y), 5, BORDER_MUTED, -1, cv2.LINE_AA)
            cur_x += dot_gap


def draw_watch(out, g, ui):
    """Draw the watch-first overview page across the full 1624x608 window."""
    if not _is_valid_image(out) or ui is None:
        return
    if out.shape[0] < WIN_H or out.shape[1] < WIN_W:
        return

    out[:] = BG_WIN
    raw_t = max(0.0, _safe_float(getattr(g, "page_age", 0.0) if g is not None else 0.0, 0.0))
    whole = film_seconds("all") or (STORY[-2][0] + 2.0)
    t = raw_t % whole if whole > 0 else 0.0

    # Active story segment & local segment age for pop-in transition
    idx = next((k for k, s in enumerate(STORY) if t < s[0]), len(STORY) - 1)
    seg_start = STORY[idx - 1][0] if idx > 0 else 0.0
    seg_age = max(0.0, t - seg_start)
    _, hand_text, robot_text, fallback_emo = STORY[idx]
    warn = hand_text == "Hand to the camera"

    if idx < len(_STORY_VISUALS):
        big_emo, badge_emo, way, tint, accent, bdr_tint = _STORY_VISUALS[idx]
    else:
        big_emo, badge_emo, way, tint, accent, bdr_tint = (
            fallback_emo, None, "nod", SKY_SOFT, SKY, SKY_BORDER
        )

    # 1. Top title + Back button
    ui.text(out, "Watch this first", 32, 56, 36, INK_PRIMARY, weight=800, align="left", width=700)
    draw_button(out, ui, WATCH_BUTTONS["back"], "Back", "", style="quiet")

    # 2. Left card: 3D full film + timeline bar with chapter ticks
    _draw_card(out, 28, 78, 960, 508, CARD_R, BG_CARD, BORDER_CARD, 1)
    _show_film(out, ui, "all", t, WATCH, 16, BG_CARD, BORDER_CARD, 1)

    bar_x, bar_y, bar_w, bar_h = WATCH[0], WATCH[1] + WATCH[3] + 10, WATCH[2], 10
    _draw_progress_bar(out, bar_x, bar_y, bar_w, bar_h, t / whole if whole > 0 else 0.0,
                       fill=PEACH if warn else MINT)
    for seg in STORY[:-1]:
        if 0.0 < seg[0] < whole:
            tx = bar_x + int(round(bar_w * (seg[0] / whole)))
            cv2.line(out, (tx, bar_y + 1), (tx, bar_y + bar_h - 1), WHITE, 2)

    # 3. Right card: Hero animated emoji + Hand / Robot explanation + Next button
    rx, ry, rw, rh = 1008, 78, 588, 508
    rcx = rx + rw // 2
    _draw_card(out, rx, ry, rw, rh, CARD_R, BG_CARD, AMBER if warn else BORDER_CARD, 2 if warn else 1)

    # Story progress dots
    _draw_story_dots(out, idx, len(STORY), rcx, ry + 26, PEACH if warn else MINT)

    # Hero animated emoji medallion
    _draw_animated_hero(
        out, ui, rcx, ry + 118, 70,
        big_emo, badge_emo, way, tint, accent, bdr_tint,
        t, done=False, age=seg_age,
    )

    # "Your hand" / "Remember" + big action title
    top_lbl = "Your hand" if idx > 0 else "Remember"
    ui.text(out, top_lbl, rcx, ry + 220, 20, PEACH_DARK if warn else INK_MUTED,
            weight=700, align="center", width=rw - 56)
    ui.text(out, hand_text, rcx, ry + 260, 36, PEACH_DARK if warn else INK_PRIMARY,
            weight=800, align="center", width=rw - 48)

    # "The robot" explanation callout box
    bx, by, bw, bh = rx + 28, ry + 280, rw - 56, 114
    box_bg = PEACH_SOFT if warn else BG_SUBTLE
    box_bdr = AMBER if warn else BORDER_CARD
    _draw_card(out, bx, by, bw, bh, 18, box_bg, box_bdr, 1)

    # Robot icon badge on the left of the callout box
    icx, icy = bx + 42, by + bh // 2
    cv2.circle(out, (icx, icy), 24, WHITE, -1, cv2.LINE_AA)
    cv2.circle(out, (icx, icy), 24, box_bdr, 1, cv2.LINE_AA)
    ui.emoji(out, "robot", icx, icy, 34)

    # Split robot explanation into 1 or 2 crisp lines
    parts = robot_text.split(". ")
    lines = [parts[0] + ("." if len(parts) > 1 else ""), *parts[1:]]
    text_x = bx + 80
    text_w = bw - 98
    if idx > 0:
        ui.text(out, "The robot", text_x, by + 30, 19, PEACH_DARK if warn else INK_MUTED,
                weight=700, align="left", width=text_w)
        base_y = by + (68 if len(lines) == 1 else 62)
        for k, line in enumerate(lines[:2]):
            ui.text(out, line, text_x, base_y + 32 * k, 25, INK_PRIMARY,
                    weight=700, align="left", width=text_w)
    else:
        base_y = by + (66 if len(lines) == 1 else 48)
        for k, line in enumerate(lines[:2]):
            ui.text(out, line, text_x, base_y + 34 * k, 24, INK_PRIMARY,
                    weight=700, align="left", width=text_w)

    # Primary "I am ready" button
    draw_button(out, ui, WATCH_BUTTONS["next"], "I am ready", "Enter", style="main")
