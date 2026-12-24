"""The main window for operators: white, one thing at a time. play_view.py draws it, guide.py knows the step.

The window with all numbers (mirror_view.py) is still there: menu o.
"""
import copy

import cv2
import numpy as np

import ui_kit
from play_view import draw_play

SIZE = (608, 1624)
WEAK_V = 10.5
FINE, WAITING, BONE = (150, 200, 60), (60, 170, 250), (255, 255, 255)       # BGR


def _keys(g):
    """The keys of the person beside the operator, for this moment."""
    if g.practising:
        return "T  Skip practice"
    if g.left is not None:
        return "2  In the bowl     1  Only lifted     0  Missed     T  Redo"
    keys = [] if g.placed or len(g.results) >= g.rounds else ["P  Sponge is back, hands are out"]
    return "     ".join(keys + ["2 / 1 / 0  Correct the result     T  Redo"] * bool(g.results)) or None


def _skeleton(img, arm, filtered, live_now):
    points = ((arm.get("stabilized") if filtered else None) or arm).get("points") or {}
    joints = []
    for name in ("Shoulder", "Elbow", "Wrist"):
        p = points.get("Right_" + name) or {}
        seen = p.get("visible") and p.get("image_x") is not None and p.get("image_y") is not None
        joints.append((round((1 - p["image_x"]) * 639), round(p["image_y"] * 479)) if seen else None)
    colour = FINE if live_now else WAITING
    for a, b in zip(joints, joints[1:]):
        if a and b:
            cv2.line(img, a, b, BONE, 9, cv2.LINE_AA)
            cv2.line(img, a, b, colour, 5, cv2.LINE_AA)
    for p in joints:
        if p:
            cv2.circle(img, p, 9, BONE, -1, cv2.LINE_AA)
            cv2.circle(img, p, 6, colour, -1, cv2.LINE_AA)


def _warning(live):
    """What the person at the keyboard must know, or None."""
    if live.fault:
        return f"{live.reason}. Check the arm, then Q and start again"
    if live.state == "STOPPED":
        return None if live.reason == "operator pressed S" else live.reason
    if live.view_issue and ("voltage" in live.view_issue or "Camera" in live.view_issue):
        return live.view_issue
    if getattr(live, "tired", False):
        return "Shoulder motor needs a rest: lower the arm"
    if live.blocked:
        return "Guard: motor " + ", ".join(f"{m}" for m in live.blocked)
    return None


def _upright(robot):
    """The arm's picture (440 wide, 320 high) for the window's upright place: 320 wide, 440 high."""
    if robot is None:
        return None
    small = cv2.resize(robot[:, 20:420], (320, 256), interpolation=cv2.INTER_AREA)
    out = np.full((440, 320, 3), 255, np.uint8)
    out[80:336] = small
    return out


def render_play(image, arm, live, fps, elapsed_ms, filtered=True, recording=False):
    from arm_view3d import picture
    camera = image.copy() if image.shape[:2] == (480, 640) else cv2.resize(image, (640, 480))
    _skeleton(camera, arm, filtered, live.state == "LIVE")
    g = copy.copy(live.guide_view)
    g.camera, g.robot, g.warn = camera, _upright(picture(live)), _warning(live)
    g.keys = _keys(g)
    g.fps, g.recording, g.fault = fps, recording, bool(live.fault)
    seconds = int(elapsed_ms / 1000)
    g.clock = f"{seconds // 60:02d}:{seconds % 60:02d}"
    out = np.empty((*SIZE, 3), np.uint8)
    draw_play(out, g, ui_kit)
    return out
