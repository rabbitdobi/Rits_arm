"""OpenCV dashboard. Reads the last controller tick, never polls the bus."""

import math
import cv2
import numpy as np

# BGR
BG = (24, 20, 16)
PANEL = (34, 29, 24)
LINE = (62, 54, 45)
TEXT = (246, 244, 236)
MUTED = (183, 167, 151)
MINT = (180, 232, 87)
GOLD = (85, 191, 255)
RED = (114, 111, 255)
BLUE = (255, 193, 114)
AA = cv2.LINE_AA
NAMES = ("base", "shoulder", "elbow", "wrist")


def label(img, text, x, y, size=0.52, color=TEXT, right=False, width=None):
    font = cv2.FONT_HERSHEY_DUPLEX
    w = cv2.getTextSize(text, font, size, 1)[0][0]
    if width and w > width:
        size *= width / w
        w = cv2.getTextSize(text, font, size, 1)[0][0]
    cv2.putText(img, text, (x - w if right else x, y), font, size, color, 1, AA)


def chip(img, text, x, y, color, w):
    shade = tuple(int(0.16 * a + 0.84 * b) for a, b in zip(color, PANEL))
    cv2.rectangle(img, (x, y - 18), (x + w, y + 6), shade, -1)
    cv2.circle(img, (x + 12, y - 6), 3, color, -1, AA)
    label(img, text, x + 23, y - 1, 0.42, color, width=w - 29)


def joint_state(live, m):
    n = NAMES[m - 1]
    if m not in live.joints:
        return "Off", MUTED
    if live.state == "STOPPED":
        return "Stopped", RED
    if live.state != "LIVE":
        return "Waiting", GOLD
    v = live.view_verdicts.get(n)
    if v == "overlap_estimate":
        return "Estimate", BLUE
    if v == "outlier":
        return "Rejected", GOLD
    if v != "ok":
        return "Hold", GOLD
    if n in live.catching_up:
        return "Syncing", BLUE
    if m in (2, 3) and getattr(live, "edge", None):
        return "Edge", GOLD
    if m == 2 and getattr(live, "tired", False):
        return "Tired", RED
    if m == 2 and live.lift:
        return "Heavy", GOLD
    lo, hi = live.limits[m]
    if m not in live.absolute:
        lo = max(lo, live.home[m] - live.ranges[m])
        hi = min(hi, live.home[m] + live.ranges[m])
    if live.goal[m] <= max(lo, live.floor[m]) or live.goal[m] >= min(
        hi, live.ceiling[m]
    ):
        return "At limit", GOLD
    return "Tracking", MINT


def guidance(live, states):
    if live.state == "STOPPED":
        if live.fault:
            return "STOPPED", RED, live.reason, "Check load and travel. Q to exit and re-lock"
        return (
            "STOPPED",
            RED,
            live.reason.capitalize(),
            "Check clearance before pressing G to resume",
        )
    if live.view_issue == "Camera frame repeated":
        return "HOLD", GOLD, "Camera frame repeated", "Waiting for a fresh frame"
    if live.state == "WAIT":
        if (
            live.not_before is not None
            and live.last_frame is not None
            and live.last_frame < live.not_before
        ):
            seconds = math.ceil(live.not_before - live.last_frame)
            return (
                "SETUP",
                GOLD,
                f"Starting in {seconds} s",
                "Step back and hold your right arm still",
            )
        return (
            "SETUP",
            GOLD,
            "Finding neutral pose",
            live.view_issue or "Hold your right arm still",
        )
    paused = [n for n in states if n in ("Hold", "Rejected")]
    if paused:
        title = (
            "Tracking paused" if len(paused) == len(live.joints) else "Partial tracking"
        )
        return (
            ("HOLD" if len(paused) == len(live.joints) else "PARTIAL"),
            GOLD,
            title,
            live.view_issue or "Move slowly until tracking resumes",
        )
    if "Estimate" in states:
        return "ESTIMATE", BLUE, "Elbow estimated", "Short overlap recovery active"
    if "Edge" in states:
        edge = (getattr(live, "edge", None) or ["reach"])[0]
        return "EDGE", GOLD, {"table": "Close to the table", "reach": "Too far out for the shoulder",
                              "base": "Too close to the arm's base"}.get(edge, "Joint at its limit"), \
            "Move back, the arm follows again"
    if "Tired" in states:
        return "TIRED", RED, "Shoulder needs a rest: it is lowering", "Lower your arm and bend your elbow"
    if "Heavy" in states:
        return "HEAVY", GOLD, "Shoulder at its load limit", "Lower your arm or bend your elbow"
    if "At limit" in states:
        return (
            "LIMIT",
            GOLD,
            "Joint at travel limit",
            "Move back toward your starting pose",
        )
    if "Syncing" in states:
        return (
            "SYNC",
            BLUE,
            "Matching your pose",
            "Hold steady while the arm catches up",
        )
    return "LIVE", MINT, "Following your arm", "All active joints tracking"


def draw_arm(img, arm, filtered, states):
    data = arm.get("stabilized") if filtered else None
    points = (data or arm)["points"]

    def xy(name):
        p = points.get("Right_" + name) or {}
        if not p.get("visible"):
            return None
        return round((1 - p["image_x"]) * 639), round(p["image_y"] * 479)

    joints = [xy(n) for n in ("Shoulder", "Elbow", "Wrist")]
    for i, (a, b) in enumerate(zip(joints, joints[1:])):
        if a and b:
            cv2.line(img, a, b, BG, 7, AA)
            cv2.line(img, a, b, states[i + 1][1], 3, AA)
    for i, p in enumerate(joints):
        if p:
            ok = arm["points"]["Right_" + ("Shoulder", "Elbow", "Wrist")[i]].get(
                "valid"
            )
            col = states[i + 1][1] if ok else GOLD
            cv2.circle(img, p, 10, BG, -1, AA)
            cv2.circle(img, p, 8, col, 2, AA)
            cv2.circle(img, p, 3, TEXT, -1, AA)


def render_mirror(
    image, arm, live, fps, elapsed_ms, filtered=True, view="Camera", recording=False
):
    robot = getattr(live, "model", None) is not None      # only the arm over the top has a model
    if robot:
        from arm_view3d import WIDTH, draw_robot
    whole = np.empty((608, 1184 + (WIDTH if robot else 0), 3), np.uint8)
    whole[:] = BG
    out = whole[:, :1184]
    if robot:
        draw_robot(whole, live)
    out[64:544, 640:] = PANEL
    camera = out[64:544, :640]
    states = [joint_state(live, m) for m in range(1, 5)]
    if view == "Pose":
        camera[:] = (44, 34, 26)
        camera[16::24, 8::24] = (99, 84, 65)
        for x, dx in ((20, 1), (619, -1)):
            for y, dy in ((20, 1), (459, -1)):
                cv2.line(camera, (x, y), (x + dx * 18, y), MUTED, 1)
                cv2.line(camera, (x, y), (x, y + dy * 18), MUTED, 1)
    else:
        cv2.resize(image, (640, 480), dst=camera)
    draw_arm(camera, arm, filtered, states)
    tag, col, title, detail = guidance(live, [s[0] for s in states])
    # Application header
    logo = [(24, 43), (37, 22), (54, 34)]
    cv2.polylines(out, [np.array(logo, np.int32)], False, MINT, 3, AA)
    for p in logo:
        cv2.circle(out, p, 5, MINT, -1, AA)
        cv2.circle(out, p, 2, BG, -1, AA)
    label(out, "Arm Mirror", 73, 42, 0.85)
    cv2.line(out, (245, 19), (245, 46), LINE, 1)
    label(out, "RIGHT ARM", 266, 39, 0.48, MUTED)
    chip(out, tag, 526, 38, col, 97)
    label(out, view.upper(), 664, 39, 0.47, BLUE)
    label(out, "FILTERED" if filtered else "RAW", 768, 39, 0.47, MUTED)
    label(out, f"{fps:.0f} FPS", 948, 39, 0.48, TEXT, True)
    cv2.line(out, (972, 19), (972, 46), LINE)
    if recording:
        cv2.circle(out, (998, 32), 5, RED, -1, AA)
        label(out, "REC", 1011, 39, 0.47, RED)
    else:
        label(out, "PREVIEW", 988, 39, 0.42, MUTED)
    secs = int(elapsed_ms / 1000)
    label(out, f"{secs//60:02d}:{secs%60:02d}", 1158, 41, 0.63, TEXT, True, width=90)
    # Guidance and measured motor motion relative to lock
    label(out, title, 664, 105, 0.83, col, width=490)
    label(out, detail, 665, 134, 0.51, TEXT, width=492)
    cv2.line(out, (664, 154), (1159, 154), LINE)
    for x, txt in ((665, "JOINT"), (829, "STATE"), (1054, "GOAL"), (1157, "ACTUAL")):
        label(out, txt, x, 182, 0.43, MUTED, x > 1000)
    for i, (name, (state, color)) in enumerate(zip(NAMES, states)):
        m = i + 1
        y = 216 + 65 * i
        label(out, f"{m:03d}", 665, y, 0.44, MUTED)
        label(out, name.title(), 712, y, 0.59, TEXT if m in live.joints else MUTED)
        chip(out, state, 829, y, color, 110)
        for x, data in ((1054, live.goal), (1157, live.present)):
            value = "--"
            if data is not None and m in data and m in live.joints:
                value = f"{(data[m]-live.home[m])*360/4096:+.1f}"
            label(out, value, x, y, 0.56, TEXT if data is live.present else MUTED, True)
        # Same scale on all rows. Midpoint = locked pose.
        cy = y + 18
        cv2.line(out, (666, cy), (1156, cy), LINE, 3, AA)
        cv2.line(out, (911, cy - 4), (911, cy + 4), MUTED, 1)
        if m in live.joints:

            def at(data):
                return 911 + round(
                    245 * max(-1, min(1, (data[m] - live.home[m]) / 1024))
                )

            if live.present is not None:
                pos = at(live.present)
                cv2.line(out, (911, cy), (pos, cy), color, 3, AA)
                cv2.circle(out, (pos, cy), 5, color, -1, AA)
            goal = at(live.goal)
            cv2.line(out, (goal, cy - 6), (goal, cy + 6), TEXT, 2, AA)
    label(out, "Degrees from lock   /   +/-90 scale", 665, 460, 0.43, MUTED)
    label(
        out, "ABSOLUTE" if live.absolute else "RELATIVE", 1158, 460, 0.43, MUTED, True
    )
    cv2.line(out, (664, 477), (1159, 477), LINE)
    valid = sum(
        bool(arm["points"]["Right_" + n].get("valid"))
        for n in ("Shoulder", "Elbow", "Wrist")
    )
    label(out, f"Depth  {valid}/3", 665, 516, 0.52, MINT if valid == 3 else GOLD)
    dist = live.view_distance
    label(out, "Range  --" if dist is None else f"Range  {dist:.2f} m", 797, 516, 0.5)
    if live.blocked:
        label(
            out,
            "Guard  " + ", ".join(f"ID {m:03d}" for m in live.blocked),
            1158,
            516,
            0.48,
            GOLD,
            True,
            width=182,
        )
    else:
        label(out, "D455", 1158, 516, 0.48, MUTED, True)
    # Stable keyboard hints across states
    for x, key, txt in [
        (24, "S", "Stop"),
        (181, "G", "Locked" if live.fault else "Resume"),
        (345, "R", "Locked" if live.fault else "New operator"),
        (560, "V", "Raw / filtered"),
        (780, "D", "Camera / depth / pose"),
        (1044, "Q", "Exit"),
    ]:
        cv2.rectangle(out, (x, 561), (x + 31, 591), LINE, -1)
        label(out, key, x + 9, 583, 0.56, RED if key == "S" else TEXT)
        label(out, txt, x + 45, 583, 0.54, TEXT)
    if robot and getattr(live, "wrist_fixed", None) is not None:
        for x, key in ((1200, "J"), (1238, "K")):
            cv2.rectangle(whole, (x, 561), (x + 31, 591), LINE, -1)
            label(whole, key, x + 9, 583, 0.56)
        label(whole, f"Turn hand ({live.wrist_fixed})", 1283, 583, 0.54)
    return whole
