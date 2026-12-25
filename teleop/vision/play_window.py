"""The main window for operators: white, one thing at a time. play_view.py draws it, guide.py knows the step.

The window with all numbers (mirror_view.py) is still there: menu o.
"""
import copy

import cv2
import numpy as np

import ui_kit
from play_film import STEPS as FILMED, draw_watch
from play_view import draw_play
from play_welcome import draw_welcome

SIZE = (608, 1624)
WEAK_V = 10.5
FINE, WAITING, BONE = (150, 200, 60), (60, 170, 250), (255, 255, 255)       # BGR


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
        return "The robot cannot turn freely. Press H" if 1 in live.blocked else (
            "Guard: motor " + ", ".join(f"{m}" for m in live.blocked) + ". Press H if it is stuck")
    if live.state == "WAIT" and live.reason == "could not reach the start pose":
        return "The robot is not at its start. Press H"
    return None


def _panel(live):
    """The arm's live picture for the card at the right, 320 wide and 440 high; room for the version button below."""
    from arm_live import picture
    out = np.full((440, 320, 3), 255, np.uint8)
    robot = picture(live, (320, 336))
    if robot is None:
        from arm_view3d import picture as plain
        return _upright(plain(live))
    out[:336] = robot
    return out


def _big(live):
    """The same, large, for the practice page (play_film.LIVE)."""
    from arm_live import picture
    from arm_view3d import picture as plain
    from play_film import LIVE
    robot = picture(live, LIVE[2:])
    if robot is None and (robot := plain(live)) is not None:
        robot = cv2.resize(robot, LIVE[2:])
    return robot


def _upright(robot):
    """The arm's picture (440 wide, 320 high) for the window's upright place: 320 wide, 440 high."""
    if robot is None:
        return None
    small = cv2.resize(robot[:, 20:420], (320, 256), interpolation=cv2.INTER_AREA)
    out = np.full((440, 320, 3), 255, np.uint8)
    out[80:336] = small
    return out


def render_play(image, arm, live, fps, elapsed_ms, filtered=True, recording=False):
    camera = image.copy() if image.shape[:2] == (480, 640) else cv2.resize(image, (640, 480))
    _skeleton(camera, arm, filtered, live.state == "LIVE")
    g = copy.copy(live.guide_view)
    practice = g.step in FILMED                 # there the arm is in the card in the middle, and nowhere else
    g.camera, g.warn = camera, _warning(live)
    g.robot, g.robot_big = (None, _big(live)) if practice else (None if g.step == "welcome" else _panel(live), None)
    g.fps, g.recording, g.fault = fps, recording, bool(live.fault)
    seconds = int(elapsed_ms / 1000)
    g.clock = f"{seconds // 60:02d}:{seconds % 60:02d}"
    out = np.empty((*SIZE, 3), np.uint8)
    if g.step == "welcome":
        if g.page == "watch":
            draw_watch(out, g, ui_kit)
        else:
            draw_welcome(out, g, ui_kit, g.t)
        return out
    draw_play(out, g, ui_kit)
    return out
