"""The robot arm in 3D beside the camera picture, from the motor readings and the measured arm model.

Drawn with numpy and OpenCV in the dashboard's thread; it reads the snapshot only, never the bus.
World: metres, x forward at the start pose's base angle, y left, z up from the table. The parts'
lengths and heights are the measured ones; their thickness and the hand's shape are only drawn.
Fingers and the hand's turn are what the Arduino was last told (hand_shape.py).
"""
import math

import cv2
import numpy as np

import hand_shape as shape

from mirror_view import AA, BG, BLUE, GOLD, LINE, MINT, MUTED, PANEL, RED, TEXT, label

WIDTH = 440
TOP, HEIGHT = 64, 480                      # like the camera picture beside it
VIEW = (0, 50, WIDTH, 320)                 # the 3D part inside the panel: x, y, width, height
TURN = 2 * math.pi / 4096
NEAR = 0.01                                # closer than this to a limit is shown as a warning

ORANGE, DARK, GREY, BLACK, BOARD = (40, 115, 245), (92, 84, 78), (165, 160, 154), (74, 68, 64), (70, 62, 56)
TABLE, GRID, SHADOW = (205, 205, 200), (188, 188, 182), (150, 150, 146)

# From behind and above, like the films of the tutorial: the operator's left is left here too. (Seen from the side until
# 2026-12-25, the arm went left on the screen when hand and arm went right.)
EYE, LOOK, ZOOM = np.array((-0.80, -0.10, 0.80)), np.array((0.15, 0.0, 0.09)), 760
_f = (LOOK - EYE) / np.linalg.norm(LOOK - EYE)
_r = np.cross(_f, (0, 0, 1.0))
_r /= np.linalg.norm(_r)
AXES = np.array((_r, np.cross(_r, _f), _f))        # right, up, away from the eye
LIGHT = np.array((-0.35, -0.55, 0.76))
QUADS = np.array(((0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)))


def project(points):
    """World points to pixels in the 3D part, and their distance from the eye."""
    q = (np.asarray(points, float) - EYE) @ AXES.T
    w, h = VIEW[2:]
    return np.stack((w / 2 + ZOOM * q[..., 0] / q[..., 2], h / 2 - ZOOM * q[..., 1] / q[..., 2]), -1), q[..., 2]


def _px(points):
    return np.round(project(points)[0]).astype(np.int32)


def _box(start, along, x, n, s, colour):
    """Box in the arm's own frame: x along the part, n across it in the arm's plane, s sideways."""
    ca, sa = math.cos(along), math.sin(along)
    corners = np.array([(start[0] + a * ca - b * sa, c, start[1] + a * sa + b * ca)
                        for a in x for b in n for c in s])
    return corners, QUADS, colour


def _disc(centre, radius, s, colour, sides=14):
    """Cylinder across the arm: a joint."""
    t = np.arange(sides) * 2 * math.pi / sides
    rim = [np.stack((centre[0] + radius * np.cos(t), np.full(sides, c), centre[1] + radius * np.sin(t)), -1) for c in s]
    i = np.arange(sides)
    j = (i + 1) % sides
    return np.concatenate(rim), [i, i[::-1] + sides, *np.stack((i, j, j + sides, i + sides), -1)], colour


def _in_hand(wrist, along, turn, points):
    """Points (along the hand, toward its palm side, sideways) to the arm's frame."""
    x, n, s = np.asarray(points, float).T
    down, side = n * math.cos(turn) + s * math.sin(turn), s * math.cos(turn) - n * math.sin(turn)
    ca, sa = math.cos(along), math.sin(along)
    return np.stack((wrist[0] + x * ca + down * sa, side, wrist[1] + x * sa - down * ca), -1)


def _hand_box(wrist, along, turn, x, n, s, colour):
    return _in_hand(wrist, along, turn, [(a, b, c) for a in x for b in n for c in s]), QUADS, colour


def _link(wrist, along, turn, start, end, half, colour):
    """Square bar between two points of the hand."""
    start, end = np.array(start), np.array(end)
    way = (end - start) / max(1e-9, np.linalg.norm(end - start))
    across = np.cross(way, (0, 0, 1.0))
    across /= np.linalg.norm(across)
    third = np.cross(way, across)
    return (_in_hand(wrist, along, turn, [p + half * (i * across + j * third) for p in (start, end)
                                          for i in (-1, 1) for j in (-1, 1)]), QUADS, colour)


def solids(model, pose):
    """Parts of the arm in its own frame, before the base turns it."""
    p = model.points(pose)
    shoulder, elbow, wrist, tips = (0.0, model.shoulder), p["elbow"], p["wrist"], p["tips"]
    a, b, c = (math.atan2(q[1] - o[1], q[0] - o[0]) for o, q in ((shoulder, elbow), (elbow, wrist), (wrist, tips)))
    hand = model.hand
    out = [_box((0, 0), 0, (-.035, .035), (.012, model.shoulder - .02), (-.03, .03), DARK),
           _box(shoulder, a, (.02, model.upper - .02), (-.012, .012), (-.015, .015), DARK),
           _box(elbow, b, (.02, model.fore - .02), (-.012, .012), (-.015, .015), DARK)]
    out += [_disc(q, r, (-.027, .027), ORANGE) for q, r in ((shoulder, .032), (elbow, .028), (wrist, .028))]
    out += [_box(wrist, c, (.025, .085), (-.02, .02), (-.024, .024), GREY)]
    # The hand turned about its own length. Drawn as if servo value 0 were palm down: not checked.
    fingers = model.fingers or (180,) * 5
    turn = math.radians(model.wrist_turn or 0)
    out += [_hand_box(wrist, c, turn, (shape.PALM_START * hand, shape.PALM_END * hand), (-.012, .042),
                      (-.042, .042), BLACK)]
    for value, s in zip(fingers[1:], shape.SIDES):
        joints = [(shape.PALM_END * hand, 0.0), *shape.finger(value, hand)]
        out += [_link(wrist, c, turn, (*a, s), (*b, s), .007, BLACK) for a, b in zip(joints, joints[1:])]
    a, b = shape.thumb(fingers[0], hand)
    out.append(_link(wrist, c, turn, a, b, .008, BLACK))
    return out


def _turned(points, angle):
    ca, sa = math.cos(angle), math.sin(angle)
    return points @ np.array(((ca, sa, 0), (-sa, ca, 0), (0, 0, 1)))


def _table(img, model, live, angle, reach_colour):
    x0, x1, y0, y1 = -.20, .56, -.42, .46
    cv2.fillConvexPoly(img, _px(((x0, y0, 0), (x1, y0, 0), (x1, y1, 0), (x0, y1, 0))), TABLE, AA)
    lines = [((x, y0, 0), (x, y1, 0)) for x in np.arange(-.1, x1, .1)]
    lines += [((x0, y, 0), (x1, y, 0)) for y in np.arange(-.4, y1, .1)]
    cv2.polylines(img, list(_px(lines)), False, GRID, 1, AA)
    cv2.fillConvexPoly(img, _px(((-.13, -.10, 0), (.09, -.10, 0), (.09, .10, 0), (-.13, .10, 0))), BOARD, AA)
    # How far out the palm may be, over the base's own range.
    from arm_model import REACH
    low, high = ((v - live.home[1]) * TURN for v in live.limits[1])
    t = np.linspace(max(low, -math.pi), min(high, math.pi), 60)
    cv2.polylines(img, [_px(np.stack((REACH * np.cos(t), REACH * np.sin(t), 0 * t), -1))], False, reach_colour, 2, AA)


def _bar(img, y, name, value, limit, top, good, more_is_better):
    """One distance with its limit marked."""
    x0, x1 = 24, WIDTH - 24
    colour = MINT if good > NEAR else GOLD if good >= 0 else RED

    def at(v):
        return x0 + round((x1 - x0) * max(0, min(1, v / top)))
    label(img, name, x0, y, .48, TEXT)
    label(img, f"{value * 100:.1f} cm", x1 - 92, y, .56, colour, True)
    label(img, f"{'min' if more_is_better else 'max'} {limit * 100:.0f}", x1, y, .43, MUTED, True)
    cv2.line(img, (x0, y + 14), (x1, y + 14), LINE, 5)
    cv2.line(img, (x0, y + 14), (at(value), y + 14), colour, 5)
    cv2.line(img, (at(limit), y + 7), (at(limit), y + 21), TEXT, 2)


def _draw(img, live):
    from arm_model import REACH
    model, pose = live.model, live.present or live.goal
    old = live.state == "STOPPED"
    label(img, "ROBOT", 24, 34, .52, BLUE)
    note = "goal, no reading yet" if live.present is None else "last reading" if old else "motor readings"
    label(img, note, WIDTH - 24, 34, .45, GOLD if old or live.present is None else MUTED, True)
    room = model.margins(pose)
    x, y, w, h = VIEW
    low = _scene(img[y:y + h, x:x + w], live, model, pose, room, BG)       # nothing outside it is painted over
    _bar(img, 396, "Room under a closed hand", low, model.clear, .30, room["table"], True)
    _bar(img, 442, "Palm from the base", model.points(pose)["palm"][0], REACH, .45, room["reach"], False)


def picture(live, background=(255, 255, 255)):
    """Only the 3D part, on another background; None if it cannot be drawn."""
    canvas = np.empty((VIEW[3], VIEW[2], 3), np.uint8)
    try:
        pose = live.present or live.goal
        _scene(canvas, live, live.model, pose, live.model.margins(pose), background, note=False)
        return canvas
    except Exception:  # noqa: BLE001 - as in draw_robot: never a reason to stop the arm
        return None


def _scene(canvas, live, model, pose, room, background, note=True):
    """The arm on the table. Returns the height of its lowest point."""
    canvas[:] = background
    angle = (pose[1] - live.home[1]) * TURN
    _table(canvas, model, live, angle, GOLD if room["reach"] <= NEAR else (150, 120, 60))
    parts = [(_turned(p, angle), faces, colour) for p, faces, colour in
             solids(model, pose)]
    for points, _, _ in parts:
        cv2.fillConvexPoly(canvas, cv2.convexHull(_px(points * (1, 1, 0))), SHADOW, AA)
    faces = []
    for points, quads, colour in parts:
        flat, away = project(points)
        middle = points.mean(axis=0)
        for quad in quads:
            corner = points[quad]
            normal = np.cross(corner[1] - corner[0], corner[2] - corner[1])
            size = np.linalg.norm(normal)
            centre = corner.mean(axis=0)
            if size < 1e-12:
                continue
            normal = normal / size if normal @ (centre - middle) > 0 else -normal / size
            if normal @ (EYE - centre) > 0:
                shade = .62 + .5 * max(0.0, float(normal @ LIGHT))
                faces.append((away[quad].mean(), np.round(flat[quad]).astype(np.int32),
                              tuple(min(255, int(v * shade)) for v in colour)))
    for _, shape, colour in sorted(faces, key=lambda f: -f[0]):
        cv2.fillConvexPoly(canvas, shape, colour, AA)
    # Where the arm is told to go, as a thin line over the drawing.
    q = model.points(live.goal)
    line = np.array([(0, 0, model.shoulder)] + [(q[n][0], 0, q[n][1]) for n in ("elbow", "wrist", "tips")])
    cv2.polylines(canvas, [_px(_turned(line, (live.goal[1] - live.home[1]) * TURN))], False, BLUE, 2, AA)
    # From the lowest point straight down to the table.
    out, low = model.lowest(pose)
    colour = MINT if room["table"] > NEAR else GOLD if room["table"] >= 0 else RED
    top, foot = _px(_turned(np.array(((out, 0, low), (out, 0, 0.0))), angle))
    cv2.line(canvas, tuple(map(int, top)), tuple(map(int, foot)), colour, 3, AA)
    cv2.circle(canvas, tuple(map(int, foot)), 4, colour, -1, AA)
    if note:
        label(canvas, "blue line = goal", 24, 22, .42, BLUE)
    return low


def draw_robot(out, live):
    """Fill the panel right of the dashboard. A fault here must not count as a dead display,
    which would stop the arm: the panel then only says so."""
    img = out[TOP:TOP + HEIGHT, -WIDTH:]
    img[:] = PANEL
    try:
        _draw(img, live)
    except Exception as error:  # noqa: BLE001
        img[:] = PANEL
        label(img, "3D view failed", 24, 60, .6, GOLD)
        label(img, repr(error), 24, 90, .42, MUTED, width=WIDTH - 48)
