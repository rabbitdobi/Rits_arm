"""The four feel-the-robot tutorial cards and camera overlays; play_view.py calls them.

Designed and written by Gemini (Antigravity), put in by Claude, 2026-12-24.
"""
import math

import cv2

from play_rounds import (
    AMBER,
    AMBER_DARK,
    AMBER_SOFT,
    BG_CARD,
    BG_SUBTLE,
    BORDER_CARD,
    BORDER_MUTED,
    CARD_CX,
    CARD_H,
    CARD_R,
    CARD_W,
    CARD_X,
    CARD_Y,
    INK_MUTED,
    INK_PRIMARY,
    INK_SECONDARY,
    MINT,
    MINT_BORDER,
    MINT_DARK,
    MINT_SOFT,
    SKY,
    SKY_BORDER,
    SKY_DARK,
    SKY_SOFT,
    WHITE,
    _draw_burst_rays,
    _draw_capsule,
    _draw_card,
    _draw_pill,
    _fill_rounded_rect,
    _get,
    _is_valid_canvas,
    _is_valid_image,
    _pop_scale,
    _safe_float,
    _safe_int,
    _stroke_rounded_rect,
    _ui_emoji,
    _ui_text,
)

# ---------------------------------------------------------------------------
# Camera Region & Tutorial Step Metadata
# ---------------------------------------------------------------------------
CAM_X, CAM_Y, CAM_W, CAM_H = 20, 20, 640, 480

FEEL_ORDER = ("feel_up", "feel_left", "feel_out", "feel_right")

# step -> (title <= 4 words, subtitle <= 8 words, calm_cue, camera_dir)
FEEL_META = {
    "feel_up": (
        "Raise your hand",
        "Lift slowly, the robot rises with you",
        "Move slowly",
        (0, -1),
    ),
    "feel_left": (
        "Move left",
        "Slide past your face to the bowl",
        "Slide across to the left",
        (-1, 0),
    ),
    "feel_out": (
        "Reach forward",
        "Push to the camera: arm gets longer",
        "Push straight toward the camera",
        None,
    ),
    "feel_right": (
        "Move right",
        "Slide to the robot over the sponge",
        "Slide across to the right",
        (1, 0),
    ),
}


# ---------------------------------------------------------------------------
# Safe Helpers
# ---------------------------------------------------------------------------
def _pt(x, y):
    return (int(round(x)), int(round(y)))


def _clamp01(val):
    return max(0.0, min(1.0, _safe_float(val, 0.0)))


def _clean_text(val):
    if val is None:
        return ""
    try:
        s = str(val)
    except Exception:
        return ""
    cleaned = "".join(c if 32 <= ord(c) < 127 else " " for c in s).strip()
    return cleaned


def _norm_step(step):
    key = _clean_text(step).lower()
    return key if key in FEEL_META else "feel_up"


def _step_index(g, step_key):
    raw = _get(g, "feel", None)
    if raw is not None and not isinstance(raw, bool):
        idx = _safe_int(raw, -1)
        if 0 <= idx < 4:
            return idx
    return FEEL_ORDER.index(step_key)


def _safe_hand(g):
    raw = _get(g, "hand", None)
    if raw is None:
        return None
    try:
        hx = float(raw[0])
        hy = float(raw[1])
        if math.isfinite(hx) and math.isfinite(hy):
            ix, iy = int(round(hx)), int(round(hy))
            if 0 <= ix < CAM_W and 0 <= iy < CAM_H:
                return (ix, iy)
    except Exception:
        pass
    return None


def _cycle_u(t, period, progress):
    """Smooth ease-in-out demo cycle that holds briefly at start and target."""
    if progress >= 0.96:
        return 1.0
    p = (t % period) / period
    if p < 0.12:
        return 0.0
    if p < 0.72:
        s = (p - 0.12) / 0.60
        return 0.5 - 0.5 * math.cos(math.pi * s)
    return 1.0


def _blend_color(c0, c1, frac):
    f = max(0.0, min(1.0, float(frac)))
    return (
        int(round(c0[0] + (c1[0] - c0[0]) * f)),
        int(round(c0[1] + (c1[1] - c0[1]) * f)),
        int(round(c0[2] + (c1[2] - c0[2]) * f)),
    )


# ---------------------------------------------------------------------------
# Soft Vector Primitives (matching play_rounds.py visual language)
# ---------------------------------------------------------------------------
def _draw_soft_chevron(out, cx, cy, dx, dy, size, color, radius=3):
    """Draw a plump rounded chevron pointing along unit vector (dx, dy)."""
    px, py = -dy, dx
    tip = (cx + dx * size * 0.42, cy + dy * size * 0.42)
    w1 = (cx - dx * size * 0.42 + px * size * 0.72, cy - dy * size * 0.42 + py * size * 0.72)
    w2 = (cx - dx * size * 0.42 - px * size * 0.72, cy - dy * size * 0.42 - py * size * 0.72)
    _draw_capsule(out, w1, tip, radius, color)
    _draw_capsule(out, w2, tip, radius, color)


def _draw_mini_robot_arm(out, base, elbow, tip, accent):
    """Draw a friendly two-link pastel robot arm with a U-shaped gripper."""
    bx, by = float(base[0]), float(base[1])
    ex, ey = float(elbow[0]), float(elbow[1])
    tx, ty = float(tip[0]), float(tip[1])

    # Base pedestal
    _fill_rounded_rect(out, int(round(bx - 18)), int(round(by - 4)), 36, 12, 6, INK_SECONDARY)

    # Upper arm & forearm capsules (outline + clean white core)
    _draw_capsule(out, (bx, by), (ex, ey), 9, INK_SECONDARY)
    _draw_capsule(out, (bx, by), (ex, ey), 6, WHITE)
    _draw_capsule(out, (ex, ey), (tx, ty), 8, INK_SECONDARY)
    _draw_capsule(out, (ex, ey), (tx, ty), 5, WHITE)

    # Joints
    cv2.circle(out, _pt(bx, by), 9, WHITE, -1, cv2.LINE_AA)
    cv2.circle(out, _pt(bx, by), 9, accent, 3, cv2.LINE_AA)
    cv2.circle(out, _pt(ex, ey), 8, WHITE, -1, cv2.LINE_AA)
    cv2.circle(out, _pt(ex, ey), 8, accent, 3, cv2.LINE_AA)

    # U-shaped gripper oriented along forearm
    vx, vy = tx - ex, ty - ey
    d = math.hypot(vx, vy)
    if d > 1.0:
        ux, uy = vx / d, vy / d
    else:
        ux, uy = 1.0, 0.0
    px, py = -uy, ux

    wrist = (tx, ty)
    c1_b = (tx + px * 10.0, ty + py * 10.0)
    c2_b = (tx - px * 10.0, ty - py * 10.0)
    c1_t = (c1_b[0] + ux * 13.0, c1_b[1] + uy * 13.0)
    c2_t = (c2_b[0] + ux * 13.0, c2_b[1] + uy * 13.0)

    _draw_capsule(out, c1_b, c2_b, 3, accent)
    _draw_capsule(out, c1_b, c1_t, 3, accent)
    _draw_capsule(out, c2_b, c2_t, 3, accent)
    cv2.circle(out, _pt(wrist[0], wrist[1]), 6, accent, -1, cv2.LINE_AA)


def _draw_face_silhouette(out, cx, cy, bottom_y):
    """Draw a calm, minimal face & shoulders silhouette for 'past your face'."""
    cx_i, cy_i = int(round(cx)), int(round(cy))
    # Shoulders arc (kept cleanly inside stage)
    sh_y = min(int(round(bottom_y - 2)), cy_i + 64)
    cv2.ellipse(out, (cx_i, sh_y), (46, 26), 0, 185, 355, WHITE, -1, cv2.LINE_AA)
    cv2.ellipse(out, (cx_i, sh_y), (46, 26), 0, 185, 355, BORDER_MUTED, 2, cv2.LINE_AA)

    # Head circle
    cv2.circle(out, (cx_i, cy_i), 33, WHITE, -1, cv2.LINE_AA)
    cv2.circle(out, (cx_i, cy_i), 33, BORDER_MUTED, 2, cv2.LINE_AA)

    # Gentle eyes and smile
    cv2.circle(out, (cx_i - 11, cy_i - 5), 3, INK_MUTED, -1, cv2.LINE_AA)
    cv2.circle(out, (cx_i + 11, cy_i - 5), 3, INK_MUTED, -1, cv2.LINE_AA)
    cv2.ellipse(out, (cx_i, cy_i + 5), (10, 7), 0, 15, 165, INK_MUTED, 2, cv2.LINE_AA)


def _draw_camera_badge(out, cx, cy, accent):
    """Draw a tiny friendly camera icon in the corner of the feel_out stage."""
    x, y = int(round(cx)), int(round(cy))
    _fill_rounded_rect(out, x - 20, y - 13, 40, 26, 8, INK_SECONDARY)
    _fill_rounded_rect(out, x - 9, y - 18, 18, 7, 3, INK_SECONDARY)
    cv2.circle(out, (x, y), 8, WHITE, -1, cv2.LINE_AA)
    cv2.circle(out, (x, y), 5, accent, -1, cv2.LINE_AA)
    cv2.circle(out, (x + 12, y - 7), 2, MINT, -1, cv2.LINE_AA)


# ---------------------------------------------------------------------------
# Four Story Scenes (drawn strictly inside stage box sx..sx+sw, sy..sy+sh)
# ---------------------------------------------------------------------------
def _draw_scene_up(out, ui, sx, sy, sw, sh, progress, t, pop_s):
    scx = sx + sw // 2
    active = progress > 0.05
    accent = MINT if active else SKY
    soft_ring = MINT_SOFT if active else SKY_SOFT
    u = _cycle_u(t, 2.8, progress)

    hand_x = scx - 108
    y_bot = sy + 136
    y_top = sy + 56
    hand_y = y_bot - (y_bot - y_top) * u

    # Start pad & upper target halo
    cv2.circle(out, _pt(hand_x, y_bot + 4), 22, WHITE, -1, cv2.LINE_AA)
    cv2.circle(out, _pt(hand_x, y_bot + 4), 22, BORDER_MUTED, 2, cv2.LINE_AA)

    halo_r = int(round(32 + 4 * math.sin(t * 3.0))) if progress >= 0.95 else 30
    cv2.circle(out, _pt(hand_x, y_top), halo_r, soft_ring, -1, cv2.LINE_AA)
    cv2.circle(out, _pt(hand_x, y_top), halo_r, accent, 2, cv2.LINE_AA)

    # Rising wave of soft upward chevrons
    for k in range(3):
        cy_c = y_bot - 20 - k * 24
        wave = 0.5 + 0.5 * math.sin(t * 4.2 - k * 1.1)
        col = _blend_color(BORDER_MUTED, accent, 0.35 + 0.65 * wave)
        _draw_soft_chevron(out, hand_x, cy_c, 0.0, -1.0, 14, col, radius=3)

    # Sync height dots between hand and robot gripper
    for k in range(3):
        dx_dot = scx - 42 + k * 24
        cv2.circle(out, _pt(dx_dot, hand_y), 3, accent, -1, cv2.LINE_AA)

    # Right half: table line + rising mini robot arm
    table_y = sy + 162
    cv2.line(out, _pt(scx + 42, table_y), _pt(scx + 218, table_y), BORDER_MUTED, 3, cv2.LINE_AA)
    base = (scx + 148, table_y - 4)
    elbow = (scx + 178, sy + 114 - 16 * u)
    tip = (scx + 84, hand_y)
    _draw_mini_robot_arm(out, base, elbow, tip, accent)

    # Friendly robot badge at base corner
    rx, ry = scx + 202, sy + 138
    cv2.circle(out, _pt(rx, ry), 20, WHITE, -1, cv2.LINE_AA)
    cv2.circle(out, _pt(rx, ry), 20, BORDER_CARD, 1, cv2.LINE_AA)
    _ui_emoji(ui, out, "robot", rx, ry, 28)

    # Hero yellow hand rising slowly
    hand_sz = int(round(78 * pop_s))
    _ui_emoji(ui, out, "open_hand", hand_x, hand_y, hand_sz, angle=-4.0 * u)

    if progress >= 0.95:
        _draw_burst_rays(out, hand_x, y_top, 38, 46, MINT, t)


def _draw_scene_left(out, ui, sx, sy, sw, sh, progress, t, pop_s):
    scx = sx + sw // 2
    active = progress > 0.05
    accent = MINT if active else SKY
    u = _cycle_u(t, 2.4, progress)

    bowl_x, bowl_y = sx + 82, sy + 96
    start_x, path_y = sx + 432, sy + 104
    end_x = sx + 148

    # Bowl destination pad on the left
    near_bowl = u > 0.78 or active
    pad_bg = MINT_SOFT if near_bowl else WHITE
    cv2.circle(out, _pt(bowl_x, bowl_y), 44, pad_bg, -1, cv2.LINE_AA)
    cv2.circle(out, _pt(bowl_x, bowl_y), 44, accent if near_bowl else BORDER_MUTED, 2, cv2.LINE_AA)
    _ui_emoji(ui, out, "bowl", bowl_x, bowl_y + 2, 64)

    # Calm face silhouette in the middle ("past your face")
    _draw_face_silhouette(out, scx + 14, sy + 88, sy + sh - 10)

    # Starting pad on the right
    cv2.circle(out, _pt(start_x, path_y), 20, WHITE, -1, cv2.LINE_AA)
    cv2.circle(out, _pt(start_x, path_y), 20, BORDER_MUTED, 2, cv2.LINE_AA)

    # Leftward wave of soft chevrons sweeping across to the bowl
    for k in range(4):
        cx_c = sx + 372 - k * 58
        wave = 0.5 + 0.5 * math.sin(t * 4.5 - k * 0.9)
        col = _blend_color(BORDER_MUTED, accent, 0.35 + 0.65 * wave)
        _draw_soft_chevron(out, cx_c, path_y, -1.0, 0.0, 14, col, radius=3)

    # Hero yellow hand gliding horizontally left, past the face toward the bowl
    hx = start_x - (start_x - end_x) * u
    hy = path_y - 10.0 * math.sin(math.pi * u)
    hand_sz = int(round(80 * pop_s))
    _ui_emoji(ui, out, "open_hand", hx, hy, hand_sz, angle=7.0 * math.sin(math.pi * u))

    if progress >= 0.95:
        _draw_burst_rays(out, bowl_x, bowl_y, 50, 58, MINT, t)


def _draw_scene_out(out, ui, sx, sy, sw, sh, progress, t, pop_s):
    scx = sx + sw // 2
    active = progress > 0.05
    accent = MINT if active else SKY
    u = _cycle_u(t, 2.4, progress)

    # Left half: hand pushing straight toward the camera (zooming bigger in place)
    lx, ly = scx - 116, sy + 96
    for r in (36, 54, 72):
        cv2.circle(out, _pt(lx, ly), r, BORDER_CARD, 2, cv2.LINE_AA)

    pulse_r = int(round(36 + 38 * u))
    cv2.circle(out, _pt(lx, ly), pulse_r, accent, 2, cv2.LINE_AA)

    # Camera badge at top-left of stage
    _draw_camera_badge(out, sx + 42, sy + 32, accent)

    # Radial depth ticks when hand pushes close
    if u > 0.45:
        for i in range(4):
            ang = math.radians(45 + i * 90)
            r0 = 56 + 10 * u
            r1 = r0 + 10
            p0 = (lx + r0 * math.cos(ang), ly + r0 * math.sin(ang))
            p1 = (lx + r1 * math.cos(ang), ly + r1 * math.sin(ang))
            _draw_capsule(out, p0, p1, 2, accent)

    # Yellow hand stays centered and grows larger toward the viewer
    hand_sz = int(round((54.0 + 54.0 * u) * pop_s))
    _ui_emoji(ui, out, "open_hand", lx, ly, hand_sz, angle=0.0)

    # Subtle vertical separator dots
    for k in range(5):
        cv2.circle(out, _pt(scx - 10, sy + 38 + k * 28), 2, BORDER_MUTED, -1, cv2.LINE_AA)

    # Right half: robot arm unfolding straight and stretching longer (no bowl!)
    base_x, base_y = scx + 36, sy + 112
    elbow_x = base_x + 34 + 48 * u
    elbow_y = base_y - 46 + 34 * u
    tip_x = base_x + 70 + 104 * u
    tip_y = base_y - 6

    _draw_mini_robot_arm(out, (base_x, base_y), (elbow_x, elbow_y), (tip_x, tip_y), accent)

    # Small robot badge at shoulder/base
    cv2.circle(out, _pt(base_x - 2, base_y), 20, WHITE, -1, cv2.LINE_AA)
    cv2.circle(out, _pt(base_x - 2, base_y), 20, BORDER_CARD, 1, cv2.LINE_AA)
    _ui_emoji(ui, out, "robot", base_x - 2, base_y, 28)

    # Horizontal length indicator underneath the stretching arm
    bar_y = sy + 154
    cv2.line(out, _pt(base_x, bar_y), _pt(base_x + 174, bar_y), BORDER_CARD, 4, cv2.LINE_AA)
    _draw_capsule(out, (base_x, bar_y), (tip_x, bar_y), 3, accent)
    cv2.line(out, _pt(base_x, bar_y - 7), _pt(base_x, bar_y + 7), accent, 3, cv2.LINE_AA)
    cv2.line(out, _pt(tip_x, bar_y - 7), _pt(tip_x, bar_y + 7), accent, 3, cv2.LINE_AA)

    if progress >= 0.95:
        _draw_burst_rays(out, lx, ly, 68, 76, MINT, t)


def _draw_scene_right(out, ui, sx, sy, sw, sh, progress, t, pop_s):
    active = progress > 0.05
    accent = MINT if active else SKY
    u = _cycle_u(t, 2.4, progress)

    start_x, path_y = sx + 86, sy + 104
    dest_x, dest_y = sx + 422, sy + 104
    end_x = sx + 356

    # Starting pad on the left
    cv2.circle(out, _pt(start_x, path_y), 20, WHITE, -1, cv2.LINE_AA)
    cv2.circle(out, _pt(start_x, path_y), 20, BORDER_MUTED, 2, cv2.LINE_AA)

    # Destination pad on the right: sponge + robot badge ("over the sponge")
    near_sponge = u > 0.78 or active
    pad_bg = MINT_SOFT if near_sponge else WHITE
    cv2.circle(out, _pt(dest_x, dest_y), 44, pad_bg, -1, cv2.LINE_AA)
    cv2.circle(out, _pt(dest_x, dest_y), 44, accent if near_sponge else BORDER_MUTED, 2, cv2.LINE_AA)

    bob = int(round(3.0 * math.sin(t * 3.5))) if near_sponge else 0
    _ui_emoji(ui, out, "sponge", dest_x, dest_y + 4 + bob, 60)

    # Cute robot badge perched above-right of the sponge
    rx, ry = dest_x + 36, dest_y - 44
    cv2.circle(out, _pt(rx, ry), 22, WHITE, -1, cv2.LINE_AA)
    cv2.circle(out, _pt(rx, ry), 22, BORDER_CARD, 1, cv2.LINE_AA)
    _ui_emoji(ui, out, "robot", rx, ry, 32)

    # Rightward wave of soft chevrons sweeping to the sponge
    for k in range(4):
        cx_c = sx + 144 + k * 56
        wave = 0.5 + 0.5 * math.sin(t * 4.5 - k * 0.9)
        col = _blend_color(BORDER_MUTED, accent, 0.35 + 0.65 * wave)
        _draw_soft_chevron(out, cx_c, path_y, 1.0, 0.0, 14, col, radius=3)

    # Hero yellow hand gliding left-to-right toward the sponge
    hx = start_x + (end_x - start_x) * u
    hy = path_y - 10.0 * math.sin(math.pi * u)
    hand_sz = int(round(80 * pop_s))
    _ui_emoji(ui, out, "open_hand", hx, hy, hand_sz, angle=-7.0 * math.sin(math.pi * u))

    if progress >= 0.95:
        _draw_burst_rays(out, dest_x, dest_y, 50, 58, MINT, t)


_SCENE_RENDERERS = {
    "feel_up": _draw_scene_up,
    "feel_left": _draw_scene_left,
    "feel_out": _draw_scene_out,
    "feel_right": _draw_scene_right,
}


# ---------------------------------------------------------------------------
# Step Progress Header (4-step pill + capsule dots)
# ---------------------------------------------------------------------------
def _draw_feel_header(out, ui, step_idx, active):
    pill_bg = MINT_SOFT if active else SKY_SOFT
    pill_bdr = MINT_BORDER if active else SKY_BORDER
    pill_ink = MINT_DARK if active else SKY_DARK
    accent = MINT if active else SKY

    _draw_pill(
        out,
        ui,
        "Step {} of 4".format(step_idx + 1),
        CARD_CX,
        CARD_Y + 34,
        pill_bg,
        pill_bdr,
        pill_ink,
        size=20,
        min_w=172,
    )

    # 4-dot progress indicator (past = mint, current = elongated capsule, future = muted)
    y = CARD_Y + 62
    dot_gap = 22
    cap_w = 26
    total_w = 3 * dot_gap + 12
    cur_x = CARD_CX - total_w // 2
    for i in range(4):
        if i == step_idx:
            _fill_rounded_rect(out, cur_x - 5, y - 5, cap_w, 10, 5, accent)
            cur_x += dot_gap + 12
        elif i < step_idx:
            cv2.circle(out, (int(cur_x), int(y)), 5, MINT, -1, cv2.LINE_AA)
            cur_x += dot_gap
        else:
            cv2.circle(out, (int(cur_x), int(y)), 5, BORDER_MUTED, -1, cv2.LINE_AA)
            cur_x += dot_gap


# ---------------------------------------------------------------------------
# Public Entry Point 1: Middle Tutorial Card
# ---------------------------------------------------------------------------
def draw_feel_card(out, g, ui, step, progress, t, message):
    """Draw the middle card (CARD_X..CARD_X+583, CARD_Y..CARD_Y+479) for feel_* steps."""
    if not _is_valid_canvas(out) or ui is None:
        return

    step_key = _norm_step(step)
    prog = _clamp01(progress)
    t_sec = _safe_float(t, 0.0)
    age = max(0.0, _safe_float(_get(g, "age", 99.0), 99.0))
    pop_s = _pop_scale(age)
    msg = _clean_text(message)
    step_idx = _step_index(g, step_key)

    title, subtitle, calm_cue, _ = FEEL_META[step_key]
    active = prog > 0.05
    done = prog >= 0.95

    # Outer card
    card_bdr = MINT_BORDER if active else BORDER_CARD
    _draw_card(out, CARD_X, CARD_Y, CARD_W, CARD_H, CARD_R, BG_CARD, card_bdr, 2 if active else 1)

    # 1. Top "Step X of 4" pill + 4-dot strip
    _draw_feel_header(out, ui, step_idx, active)

    # 2. Hero visual story stage (516 x 186)
    sw, sh = 516, 186
    sx = CARD_CX - sw // 2
    sy = CARD_Y + 78
    stage_bg = MINT_SOFT if done else BG_SUBTLE
    stage_bdr = MINT_BORDER if active else BORDER_CARD
    _draw_card(out, sx, sy, sw, sh, 24, stage_bg, stage_bdr, 2 if active else 1)

    scene_fn = _SCENE_RENDERERS.get(step_key, _draw_scene_up)
    scene_fn(out, ui, sx, sy, sw, sh, prog, t_sec, pop_s)

    # 3. Title (50 px) & Subtitle (23 px)
    title_col = MINT_DARK if done else INK_PRIMARY
    _ui_text(
        ui,
        out,
        title,
        CARD_CX,
        CARD_Y + 322,
        50,
        title_col,
        weight=800,
        align="center",
        width=CARD_W - 48,
    )
    _ui_text(
        ui,
        out,
        subtitle,
        CARD_CX,
        CARD_Y + 360,
        23,
        INK_SECONDARY,
        weight=600,
        align="center",
        width=CARD_W - 48,
    )

    # 4. Bottom progress + prominent message banner (when present)
    if msg:
        # Compact progress bar above the message banner
        bar_w, bar_h = 460, 12
        bx = CARD_CX - bar_w // 2
        by = CARD_Y + 380
        _fill_rounded_rect(out, bx, by, bar_w, bar_h, 6, BG_SUBTLE)
        _stroke_rounded_rect(out, bx, by, bar_w, bar_h, 6, BORDER_CARD, 1)
        fw = int(round(bar_w * prog))
        if fw >= 10:
            _fill_rounded_rect(out, bx, by, fw, bar_h, 6, MINT)

        # Prominent amber callout banner so corrective hints stand out clearly
        pw, ph = 516, 56
        px = CARD_CX - pw // 2
        py = CARD_Y + 404
        _draw_card(out, px, py, pw, ph, 18, AMBER_SOFT, AMBER, 2)
        _ui_text(
            ui,
            out,
            msg,
            CARD_CX,
            py + 36,
            22,
            AMBER_DARK,
            weight=800,
            align="center",
            width=pw - 32,
        )
    else:
        if done:
            cue_text, cue_col = "Nice! Got it!", MINT_DARK
        elif active:
            cue_text, cue_col = "Keep going...", MINT_DARK
        else:
            cue_text, cue_col = calm_cue, INK_SECONDARY

        _ui_text(
            ui,
            out,
            cue_text,
            CARD_CX,
            CARD_Y + 404,
            21,
            cue_col,
            weight=700,
            align="center",
            width=CARD_W - 64,
        )

        bar_w, bar_h = 440, 20
        bx = CARD_CX - bar_w // 2
        by = CARD_Y + 422
        _fill_rounded_rect(out, bx, by, bar_w, bar_h, 10, BG_SUBTLE)
        _stroke_rounded_rect(out, bx, by, bar_w, bar_h, 10, BORDER_CARD, 1)
        fw = int(round(bar_w * prog))
        if fw >= 14:
            _fill_rounded_rect(out, bx, by, fw, bar_h, 10, MINT)


# ---------------------------------------------------------------------------
# Public Entry Point 2: Mirrored Camera Overlay (strictly x 20..659, y 20..499)
# ---------------------------------------------------------------------------
def _draw_cam_chevron(roi, cx, cy, dx, dy, size, color):
    """Draw a white-haloed rounded directional chevron inside camera ROI."""
    margin = int(math.ceil(size + 8))
    if not (margin <= cx < CAM_W - margin and margin <= cy < CAM_H - margin):
        return
    _draw_soft_chevron(roi, cx, cy, dx, dy, size, WHITE, radius=5)
    _draw_soft_chevron(roi, cx, cy, dx, dy, size, color, radius=3)


def draw_feel_camera(out, g, ui, step, progress, t):
    """Draw direction and progress cues around g.hand strictly inside x 20..659, y 20..499."""
    if not _is_valid_image(out):
        return
    if out.shape[0] < CAM_Y + CAM_H or out.shape[1] < CAM_X + CAM_W:
        return

    hand = _safe_hand(g)
    if hand is None:
        return

    step_key = _norm_step(step)
    prog = _clamp01(progress)
    t_sec = _safe_float(t, 0.0)
    way = FEEL_META[step_key][3]

    # Zero-copy ROI view guarantees nothing can ever be drawn outside x 20..659, y 20..499
    roi = out[CAM_Y : CAM_Y + CAM_H, CAM_X : CAM_X + CAM_W]
    hx, hy = hand
    ring_r = 52
    accent = MINT if prog > 0.05 else SKY

    # 1. Core open-center ring (same visual language as V-sign and Lift progress ring)
    cv2.circle(roi, (hx, hy), ring_r, WHITE, 10, cv2.LINE_AA)
    cv2.circle(roi, (hx, hy), ring_r, BORDER_CARD, 6, cv2.LINE_AA)

    sweep = prog * 360.0
    if sweep > 1.0:
        cv2.ellipse(roi, (hx, hy), (ring_r, ring_r), -90.0, 0.0, sweep, MINT, 7, cv2.LINE_AA)
        # Rounded arc end caps
        cv2.circle(roi, (hx, hy - ring_r), 3, MINT, -1, cv2.LINE_AA)
        end_rad = math.radians(sweep)
        ex = int(round(hx + ring_r * math.sin(end_rad)))
        ey = int(round(hy - ring_r * math.cos(end_rad)))
        cv2.circle(roi, (ex, ey), 3, MINT, -1, cv2.LINE_AA)

    # 2. Directional cues outside the ring (never covering the hand)
    if way is None:
        # feel_out: expanding depth ring + 4 outward corner chevrons ("toward the camera")
        pulse_u = (t_sec * 0.85) % 1.0
        pr = int(round(ring_r + 12 + pulse_u * 30))
        cv2.circle(roi, (hx, hy), pr, WHITE, 6, cv2.LINE_AA)
        cv2.circle(roi, (hx, hy), pr, accent, 3, cv2.LINE_AA)

        drift = 4.0 * math.sin(t_sec * 4.2)
        dist = ring_r + 22.0 + drift
        for deg in (45, 135, 225, 315):
            rad = math.radians(deg)
            dx, dy = math.cos(rad), math.sin(rad)
            _draw_cam_chevron(roi, hx + dx * dist, hy + dy * dist, dx, dy, 10, accent)
    else:
        # feel_up / feel_left / feel_right: 2 animated rounded chevrons gliding outward
        dx, dy = float(way[0]), float(way[1])
        drift = 5.0 * math.sin(t_sec * 4.0)
        for k in range(2):
            dist = ring_r + 22.0 + k * 20.0 + drift
            cx = hx + dx * dist
            cy = hy + dy * dist
            ch_col = accent if k == 0 else _blend_color(SKY, MINT, prog)
            _draw_cam_chevron(roi, cx, cy, dx, dy, 13 if k == 0 else 11, ch_col)

    # 3. Subtle outer glow when step is complete
    if prog >= 0.95:
        cv2.circle(roi, (hx, hy), ring_r + 8, MINT, 3, cv2.LINE_AA)
