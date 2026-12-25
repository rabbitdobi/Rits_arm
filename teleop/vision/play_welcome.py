"""The pages before the start (who, name, notes), one choice each; play_window.py calls it.

Designed and written by Gemini (Antigravity), reviewed by Claude, 2026-12-24.
"""
import math

import cv2

from play_film import WATCH_BUTTONS

from play_rounds import (
    _draw_card,
    _fill_rounded_rect,
    _safe_float,
)

# ---------------------------------------------------------------------------
# Window Geometry & Click Targets (x, y, w, h)
# ---------------------------------------------------------------------------
WIN_W = 1624
WIN_H = 608
WIN_CX = WIN_W // 2  # 812

BUTTONS = {
    "who": {
        "guest": (284, 166, 500, 330),
        "team": (840, 166, 500, 330),
    },
    "name": {
        "next": (632, 384, 360, 74),
        "back": (44, 24, 136, 48),
    },
    "notes": {
        "agree": (632, 434, 360, 70),
        "back": (44, 24, 136, 48),
    },
    "watch": WATCH_BUTTONS,
}

# ---------------------------------------------------------------------------
# Palette (BGR tuples, matching play_rounds.py / play_view.py)
# ---------------------------------------------------------------------------
BG_CANVAS = (252, 250, 248)     # #F8FAFC
BG_CARD = (255, 255, 255)       # #FFFFFF
BG_SUBTLE = (249, 245, 241)     # #F1F5F9
BORDER_CARD = (240, 232, 226)   # #E2E8F0
BORDER_MUTED = (225, 213, 203)  # #CBD5E1

INK_PRIMARY = (59, 41, 30)      # #1E293B
INK_SECONDARY = (105, 85, 71)   # #475569
INK_MUTED = (139, 116, 100)     # #64748B
WHITE = (255, 255, 255)

MINT = (129, 185, 16)           # #10B981
MINT_SOFT = (231, 252, 220)     # #DCFCE7
MINT_BORDER = (206, 227, 167)   # #A7E3CE
MINT_DARK = (61, 128, 21)       # #15803D

SKY = (233, 165, 14)            # #0EA5E9
SKY_SOFT = (254, 242, 224)      # #E0F2FE
SKY_BORDER = (251, 217, 182)    # #B6D9FB
SKY_DARK = (161, 105, 3)        # #0369A1

PEACH_SOFT = (213, 237, 255)    # #FFEDD5
AMBER_SOFT = (199, 243, 254)    # #FEF3C7
CORAL_SOFT = (226, 226, 254)    # #FEE2E2

# ---------------------------------------------------------------------------
# Content Defaults
# ---------------------------------------------------------------------------
DEFAULT_NOTES = (
    "Your right hand moves the robot. It follows you.",
    "Keep your other hand and your body away from the robot.",
    "The sponge is clean. There are no chemicals.",
    "We film you and keep your name, movements and results for our class project.",
    "You can stop at any time. Just say stop.",
)

NOTE_ICONS = (
    ("open_hand", SKY_SOFT),
    ("robot", AMBER_SOFT),
    ("sponge", MINT_SOFT),
    ("eyes", PEACH_SOFT),
    ("star", BG_SUBTLE),
    ("stop", CORAL_SOFT),
)

_MAX_NAME_LEN = 24
_SPACE_ADVANCE_PX = 10


# ---------------------------------------------------------------------------
# Shared Helpers
# ---------------------------------------------------------------------------
def _clean_name(val):
    if val is None:
        return ""
    raw = val if isinstance(val, str) else str(val)
    chars = []
    for ch in raw:
        code = ord(ch)
        if ch in ("\r", "\n", "\t"):
            chars.append(" ")
        elif code >= 32 and code != 127:
            chars.append(ch)
    return "".join(chars)[:_MAX_NAME_LEN]


def _clean_notes(val):
    if isinstance(val, (list, tuple)):
        items = [s for s in val if isinstance(s, str) and s.strip()]
        if items:
            return items
    return DEFAULT_NOTES


def _draw_footer(out, ui):
    ui.text(
        out,
        "Esc  Exit",
        WIN_CX,
        586,
        20,
        INK_MUTED,
        weight=500,
        align="center",
        width=300,
    )


def _draw_step_dots(out, active_index):
    y = 30
    spacing = 22
    for idx in range(3):
        cx = WIN_CX + (idx - 1) * spacing
        if idx < active_index:
            color = MINT
            radius = 5
        elif idx == active_index:
            color = SKY if active_index == 1 else MINT
            radius = 6
        else:
            color = BORDER_MUTED
            radius = 5
        cv2.circle(out, (int(cx), int(y)), int(radius), color, -1, cv2.LINE_AA)


def _draw_back_button(out, ui, rect):
    x, y, w, h = rect
    _draw_card(out, x, y, w, h, 16, BG_CARD, border=BORDER_CARD, border_w=1)
    ui.text(
        out,
        "Back",
        x + w // 2,
        y + h // 2 + 8,
        22,
        INK_SECONDARY,
        weight=600,
        align="center",
        width=w - 20,
    )


def _draw_primary_button(out, ui, rect, label, active):
    x, y, w, h = rect
    if active:
        _fill_rounded_rect(out, x, y, w, h, 22, MINT)
        ink = WHITE
        weight = 800
    else:
        _draw_card(out, x, y, w, h, 22, BG_SUBTLE, border=BORDER_CARD, border_w=2)
        ink = INK_MUTED
        weight = 700
    ui.text(
        out,
        label,
        x + w // 2,
        y + h // 2 + 10,
        28,
        ink,
        weight=weight,
        align="center",
        width=w - 40,
    )


# ---------------------------------------------------------------------------
# Pages
# ---------------------------------------------------------------------------
def _draw_who_card(out, ui, rect, emoji_name, title, subtitle, key_hint,
                   soft_bg, border_color, dark_ink):
    x, y, w, h = rect
    cx = x + w // 2
    _draw_card(out, x, y, w, h, 28, BG_CARD, border=border_color, border_w=2)

    badge_size = 42
    bx = x + w - badge_size - 20
    by = y + 20
    _draw_card(out, bx, by, badge_size, badge_size, 12,
               soft_bg, border=border_color, border_w=1)
    ui.text(
        out,
        key_hint,
        bx + badge_size // 2,
        by + badge_size // 2 + 8,
        22,
        dark_ink,
        weight=800,
        align="center",
        width=badge_size - 6,
    )

    emoji_cy = y + 104
    cv2.circle(out, (int(cx), int(emoji_cy)), 54, soft_bg, -1, cv2.LINE_AA)
    cv2.circle(out, (int(cx), int(emoji_cy)), 54, border_color, 1, cv2.LINE_AA)
    ui.emoji(out, emoji_name, int(cx), int(emoji_cy), 68)

    ui.text(
        out,
        title,
        cx,
        y + 218,
        32,
        INK_PRIMARY,
        weight=800,
        align="center",
        width=w - 60,
    )
    ui.text(
        out,
        subtitle,
        cx,
        y + 268,
        22,
        INK_SECONDARY,
        weight=500,
        align="center",
        width=w - 60,
    )


def _draw_page_who(out, ui):
    ui.text(
        out,
        "Who is playing?",
        WIN_CX,
        108,
        46,
        INK_PRIMARY,
        weight=800,
        align="center",
        width=1200,
    )
    _draw_who_card(
        out,
        ui,
        BUTTONS["who"]["guest"],
        "wave",
        "I am a participant",
        "Try the robot for the first time",
        "1",
        MINT_SOFT,
        MINT_BORDER,
        MINT_DARK,
    )
    _draw_who_card(
        out,
        ui,
        BUTTONS["who"]["team"],
        "robot",
        "I am a team member",
        "Go straight in",
        "2",
        SKY_SOFT,
        SKY_BORDER,
        SKY_DARK,
    )
    _draw_footer(out, ui)


def _draw_page_name(out, g, ui, t_sec):
    _draw_back_button(out, ui, BUTTONS["name"]["back"])
    _draw_step_dots(out, 1)

    ui.text(
        out,
        "What is your name?",
        WIN_CX,
        136,
        46,
        INK_PRIMARY,
        weight=800,
        align="center",
        width=1100,
    )

    box_w = 720
    box_h = 92
    box_x = WIN_CX - box_w // 2
    box_y = 190
    _draw_card(out, box_x, box_y, box_w, box_h, 22,
               BG_CARD, border=SKY_BORDER, border_w=2)

    name_str = _clean_name(getattr(g, "name", None))
    has_name = bool(name_str.strip())

    tw = 0
    if has_name:
        tw = int(round(ui.text(
            out,
            name_str,
            WIN_CX,
            box_y + 58,
            36,
            INK_PRIMARY,
            weight=700,
            align="center",
            width=box_w - 64,
        )))

    if (t_sec % 1.0) < 0.55:
        trailing_spaces = len(name_str) - len(name_str.rstrip(" "))
        trail_px = trailing_spaces * _SPACE_ADVANCE_PX if tw > 0 else 0
        cursor_x = WIN_CX + (tw // 2 + 6 + trail_px if tw > 0 else 0)
        cursor_x = max(box_x + 32, min(box_x + box_w - 32, int(cursor_x)))
        cv2.line(
            out,
            (cursor_x, box_y + 22),
            (cursor_x, box_y + box_h - 22),
            SKY,
            3,
            cv2.LINE_AA,
        )

    ui.text(
        out,
        "A nickname is fine",
        WIN_CX,
        324,
        22,
        INK_MUTED,
        weight=500,
        align="center",
        width=600,
    )

    next_rect = BUTTONS["name"]["next"]
    _draw_primary_button(out, ui, next_rect, "Next", has_name)
    ui.text(
        out,
        "or press Enter",
        WIN_CX,
        next_rect[1] + next_rect[3] + 34,
        20,
        INK_MUTED,
        weight=500,
        align="center",
        width=400,
    )
    _draw_footer(out, ui)


def _draw_page_notes(out, g, ui):
    _draw_back_button(out, ui, BUTTONS["notes"]["back"])
    _draw_step_dots(out, 2)

    ui.text(
        out,
        "Before you start",
        WIN_CX,
        94,
        42,
        INK_PRIMARY,
        weight=800,
        align="center",
        width=1000,
    )

    card_x = 182
    card_y = 116
    card_w = 1260
    card_h = 296
    _draw_card(out, card_x, card_y, card_w, card_h, 24,
               BG_CARD, border=BORDER_CARD, border_w=1)

    notes = _clean_notes(getattr(g, "notes", None))
    count = len(notes)
    inner_pad = 20
    row_step = (card_h - 2 * inner_pad) / count
    circle_r = min(20, max(12, int(row_step * 0.38)))
    emoji_size = min(28, max(20, int(row_step * 0.56)))
    font_size = 24 if count <= 5 else 22

    icon_cx = card_x + 56
    text_x = card_x + 100
    text_w = card_w - 136

    for idx, line in enumerate(notes):
        row_cy = int(round(card_y + inner_pad + (idx + 0.5) * row_step))
        if idx < len(NOTE_ICONS):
            emoji_name, circle_bg = NOTE_ICONS[idx]
        else:
            emoji_name, circle_bg = ("sparkles", BG_SUBTLE)

        cv2.circle(out, (int(icon_cx), int(row_cy)), int(circle_r),
                   circle_bg, -1, cv2.LINE_AA)
        ui.emoji(out, emoji_name, int(icon_cx), int(row_cy), int(emoji_size))
        ui.text(
            out,
            line,
            text_x,
            row_cy + 8,
            font_size,
            INK_PRIMARY,
            weight=600,
            align="left",
            width=text_w,
        )

    agree_rect = BUTTONS["notes"]["agree"]
    _draw_primary_button(out, ui, agree_rect, "I agree", True)
    ui.text(
        out,
        "or press Enter",
        WIN_CX,
        agree_rect[1] + agree_rect[3] + 32,
        20,
        INK_MUTED,
        weight=500,
        align="center",
        width=400,
    )
    _draw_footer(out, ui)


# ---------------------------------------------------------------------------
# Entry Point
# ---------------------------------------------------------------------------
def draw_welcome(out, g, ui, t):
    out[:] = BG_CANVAS

    page = getattr(g, "page", None)
    if not isinstance(page, str) or page not in ("who", "name", "notes"):
        page = "who"

    t_sec = _safe_float(t, 0.0)
    if not math.isfinite(t_sec):
        t_sec = 0.0

    if page == "name":
        _draw_page_name(out, g, ui, t_sec)
    elif page == "notes":
        _draw_page_notes(out, g, ui)
    else:
        _draw_page_who(out, ui)
