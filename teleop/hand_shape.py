"""Rough shape of the uHand UNO, for the limits and the 3D view: where its parts are when the
fingers bend and the hand's wrist servo turns it.

Lengths along the hand are parts of the measured distance from the wrist axis to the open
fingertips. They come from photos of 2026-12-23 (fingers bent at 16:38, open at 16:52), good to about
1 cm; the width is the maker's 90 mm for this hand type. The palm's thickness is measured (arm_model).

`fingers` are the five values sent to the Arduino (thumb first; 180 open, 0 fist). They are what
was asked for: a finger stopped by an object is less bent than drawn.
"""
import math

KNUCKLE, MIDDLE = 0.71, 0.86          # finger joints, as parts of the hand's length
BEND = (math.radians(85), math.radians(80))      # of the two joints in a full fist
HALF_WIDTH, FINGERS_HALF_WIDTH = 0.045, 0.036
BACK = 0.02                           # back of the hand above the line from wrist to fingertips
FINGER = 0.006                        # half a finger's thickness
PALM_START, PALM_END = 0.37, 0.62
THUMB = 0.45                          # thumb's root along the hand
THUMB_OUT = 0.075                     # closed, its tip is this far to the palm side of the line
SIDES = (0.030, 0.010, -0.010, -0.030)           # index .. little finger


def finger(value, hand):
    """[(along, toward the palm side)] of knuckle, middle joint and tip of one finger."""
    shut = 1 - max(0.0, min(180.0, value)) / 180
    first, second = BEND[0] * shut, (BEND[0] + BEND[1]) * shut
    x1 = KNUCKLE * hand
    a, b = (MIDDLE - KNUCKLE) * hand, (1 - MIDDLE) * hand
    x2, n2 = x1 + a * math.cos(first), a * math.sin(first)
    return (x1, 0.0), (x2, n2), (x2 + b * math.cos(second), n2 + b * math.sin(second))


def thumb(value, hand):
    """[(along, toward the palm side, sideways)] of the thumb's root and tip."""
    shut = 1 - max(0.0, min(180.0, value)) / 180
    return ((THUMB * hand, 0.02, 0.035),
            (THUMB * hand + 0.03, 0.02 + (THUMB_OUT - 0.02) * shut, HALF_WIDTH - 0.03 * shut))


def palm_down(wrist):
    """1 with the palm facing the table, 0 with it facing sideways, for a wrist servo value.

    90 is sideways by the way wrist-limits is done. Which end is palm down is not known, so for the
    limits both ends count as palm down, the side that reaches lower. None (servo not powered or
    never told where to go): also palm down.
    """
    return 1.0 if wrist is None else abs(math.cos(math.radians(max(0, min(180, wrist)))))


def low_points(fingers, wrist, hand):
    """[(along, below)]: how far the hand reaches below its line from wrist to fingertips.

    A half-bent finger reaches lower than a fist. So each finger counts with its whole way back to
    open: opening then never needs more room than there is, and the hand can always let go.
    """
    down = palm_down(wrist)
    side = math.sqrt(max(0.0, 1 - down * down))
    out = []
    most = max(0, min(180, min(fingers[1:5])))
    for value in (most, *range(int(most) // 15 * 15 + 15, 181, 15)):
        thick = FINGER * max(side, min(1.0, (180 - value) / 45))
        for x, n in finger(value, hand)[1:]:
            out.append((x, n * down + FINGERS_HALF_WIDTH * side + thick))
    if fingers[0] < 170:
        x, n, s = thumb(fingers[0], hand)[1]
        out.append((x, n * down + s * side))
    if side > 0.05:
        out += [(PALM_START * hand, HALF_WIDTH * side), (PALM_END * hand, HALF_WIDTH * side)]
    return out
