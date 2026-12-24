"""OpenCV dashboard. Reads the last controller tick, never polls the bus."""

import math
import cv2
import numpy as np

from seat import GOOD, Seat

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
_FINGERS = ("Thumb", "Index", "Mid", "Ring", "Pinky")
_seat = Seat()


def _mix(color, base, alpha):
    return tuple(int(alpha * a + (1.0 - alpha) * b) for a, b in zip(color, base))


def _text(img, text, x, y, size=0.52, color=TEXT, right=False, width=None, thickness=1):
    font = cv2.FONT_HERSHEY_DUPLEX
    w = cv2.getTextSize(text, font, size, thickness)[0][0]
    if width and w > width:
        size *= width / w
        w = cv2.getTextSize(text, font, size, thickness)[0][0]
    cv2.putText(img, text, (x - w if right else x, y), font, size, color, thickness, AA)


def label(img, text, x, y, size=0.52, color=TEXT, right=False, width=None):
    _text(img, text, x, y, size, color, right, width, 1)


def chip(img, text, x, y, color, w):
    shade = _mix(color, PANEL, 0.16)
    cv2.rectangle(img, (x, y - 18), (x + w, y + 6), shade, -1)
    cv2.circle(img, (x + 12, y - 6), 3, color, -1, AA)
    label(img, text, x + 23, y - 1, 0.42, color, width=w - 29)


def _small_chip(img, text, x, y, color, w):
    shade = _mix(color, PANEL, 0.16)
    cv2.rectangle(img, (x, y - 14), (x + w, y + 4), shade, -1)
    cv2.circle(img, (x + 10, y - 5), 3, color, -1, AA)
    label(img, text, x + 20, y - 1, 0.40, color, width=w - 25)


def _draw_wrapped(img, text, x, y, width, size=0.50, color=TEXT, line_gap=24):
    font = cv2.FONT_HERSHEY_DUPLEX
    if cv2.getTextSize(text, font, size, 1)[0][0] <= width:
        label(img, text, x, y + line_gap // 2 - 2, size, color, width=width)
        return
    words = text.split(" ")
    if len(words) == 1:
        mid = max(1, len(text) // 2)
        line1, line2 = text[:mid], text[mid:]
    else:
        line1 = words[0]
        idx = 1
        while idx < len(words):
            cand = line1 + " " + words[idx]
            if cv2.getTextSize(cand, font, size, 1)[0][0] <= width:
                line1 = cand
                idx += 1
            else:
                break
        line2 = " ".join(words[idx:])
    label(img, line1, x, y, size, color, width=width)
    if line2:
        label(img, line2, x, y + line_gap, size, color, width=width)


def _clean_text(raw):
    return " ".join(str(raw).split())


def _parse_five_fingers(text):
    parts = [p.strip() for p in text.split(",")]
    if len(parts) != 5:
        return None
    vals = []
    for p in parts:
        if not p.isdigit():
            return None
        v = int(p)
        if not (0 <= v <= 180):
            return None
        vals.append(v)
    return vals


def _parse_wrist(text):
    if not text:
        return "", False
    low = text.lower()
    if low.startswith("wrist"):
        wrist = "Wrist" + text[5:]
        warn = "old firmware" in low or "hold" in low
        return wrist, warn
    return "", False


def _parse_hand_status(raw):
    if raw is None:
        return dict(
            kind="none",
            badge="INACTIVE",
            color=MUTED,
            fingers=None,
            wrist="",
            wrist_warn=False,
            message="No hand link",
        )
    try:
        text = _clean_text(raw)
        if not text:
            return dict(
                kind="none",
                badge="INACTIVE",
                color=MUTED,
                fingers=None,
                wrist="",
                wrist_warn=False,
                message="No hand link",
            )
        if text.startswith("HAND LOW"):
            rest = text[len("HAND LOW"):].lstrip(" ,:-")
            if rest.lower().startswith("raise your arm"):
                rest = rest[len("raise your arm"):].strip()
            parts = rest.split("|", 1)
            left = parts[0].strip()
            right = parts[1].strip() if len(parts) > 1 else ""
            fingers = _parse_five_fingers(left)
            wrist, wrist_warn = _parse_wrist(right)
            if fingers is not None:
                msg = right if (right and not wrist) else "Raise your arm above the table"
                return dict(
                    kind="low",
                    badge="HAND LOW - RAISE YOUR ARM",
                    color=GOLD,
                    fingers=fingers,
                    wrist=wrist,
                    wrist_warn=wrist_warn,
                    message=msg,
                )
            msg = left
            if right and not wrist:
                msg = f"{msg} | {right}" if msg else right
            if not msg:
                msg = "Raise your arm above the table"
            return dict(
                kind="low",
                badge="HAND LOW - RAISE YOUR ARM",
                color=GOLD,
                fingers=None,
                wrist=wrist,
                wrist_warn=wrist_warn,
                message=msg,
            )
        if text == "HAND LIVE" or text.startswith("HAND LIVE "):
            rest = text[len("HAND LIVE"):].strip()
            parts = rest.split("|", 1)
            left = parts[0].strip()
            right = parts[1].strip() if len(parts) > 1 else ""
            fingers = _parse_five_fingers(left)
            wrist, wrist_warn = _parse_wrist(right)
            if fingers is not None:
                if "old firmware" in right.lower():
                    summary = right
                elif sum(v < 70 for v in fingers[1:]) >= 3:
                    summary = "Grip / fist"
                elif sum(v > 120 for v in fingers[1:]) >= 3:
                    summary = "Hand open"
                else:
                    summary = "Fingers active"
                return dict(
                    kind="live",
                    badge="FINGERS LIVE",
                    color=MINT,
                    fingers=fingers,
                    wrist=wrist,
                    wrist_warn=wrist_warn,
                    message=summary,
                )
            if left.lower().startswith("fingers hold"):
                msg = left[0].upper() + left[1:]
                if right and not wrist:
                    msg = f"{msg} | {right}"
                return dict(
                    kind="hold",
                    badge="FINGERS HOLD",
                    color=GOLD,
                    fingers=None,
                    wrist=wrist,
                    wrist_warn=wrist_warn,
                    message=msg,
                )
            return dict(
                kind="raw",
                badge="HAND",
                color=MUTED,
                fingers=None,
                wrist="",
                wrist_warn=False,
                message=text,
            )
        if text.startswith("HAND HOLD"):
            if "|" in text:
                msg = text.split("|", 1)[1].strip()
            else:
                msg = text[len("HAND HOLD"):].strip()
            if msg:
                msg = msg[0].upper() + msg[1:]
            else:
                msg = "Hand paused"
            col = MUTED if "arm not live" in msg.lower() else GOLD
            return dict(
                kind="hold",
                badge="HOLD",
                color=col,
                fingers=None,
                wrist="",
                wrist_warn=False,
                message=msg,
            )
        if text.startswith("HAND |"):
            msg = text.split("|", 1)[1].strip() or text
            msg = msg[0].upper() + msg[1:]
            return dict(
                kind="setup",
                badge="SETUP",
                color=GOLD,
                fingers=None,
                wrist="",
                wrist_warn=False,
                message=msg,
            )
        return dict(
            kind="raw",
            badge="HAND",
            color=MUTED,
            fingers=None,
            wrist="",
            wrist_warn=False,
            message=text,
        )
    except Exception:
        return dict(
            kind="raw",
            badge="HAND",
            color=MUTED,
            fingers=None,
            wrist="",
            wrist_warn=False,
            message=_clean_text(raw),
        )


def _draw_hand(img, raw_status):
    info = _parse_hand_status(raw_status)
    x0, y0, x1, y1 = 656, 194, 1168, 294
    col = info["color"]
    is_low = info["kind"] == "low"
    bg = _mix(GOLD, PANEL, 0.20) if is_low else _mix(BG, PANEL, 0.35)
    border = GOLD if is_low else LINE
    cv2.rectangle(img, (x0, y0), (x1, y1), bg, -1)
    cv2.rectangle(img, (x0, y0), (x1, y1), border, 1)
    if info["kind"] != "none":
        bar_w = 5 if is_low else 3
        cv2.rectangle(img, (x0, y0), (x0 + bar_w, y1), col, -1)

    hx = x0 + 16
    hy = y0 + 23
    wrist = info["wrist"]
    wrist_w = 190 if wrist else 0
    if is_low:
        _text(img, info["badge"], hx, hy, 0.58, GOLD, width=x1 - 12 - hx - wrist_w, thickness=2)
    else:
        label(img, "HAND", hx, hy, 0.46, MUTED)
        cv2.circle(img, (hx + 60, hy - 5), 3, col, -1, AA)
        label(img, info["badge"], hx + 70, hy, 0.46, col, width=x1 - 12 - (hx + 70) - wrist_w)
    if wrist:
        wcol = GOLD if (is_low or info["wrist_warn"]) else MUTED
        label(img, wrist, x1 - 12, hy, 0.42, wcol, right=True, width=182)

    bx0, bx1 = x0 + 16, x1 - 12
    if info["fingers"] is not None:
        bar_col = GOLD if is_low else MINT
        gap = 11
        slot_w = (bx1 - bx0 - gap * 4) // 5
        for i, (fname, val) in enumerate(zip(_FINGERS, info["fingers"])):
            sx = bx0 + i * (slot_w + gap)
            label(img, fname, sx, y0 + 50, 0.42, GOLD if is_low else TEXT)
            by0, by1 = y0 + 58, y0 + 70
            cv2.rectangle(img, (sx, by0), (sx + slot_w, by1), LINE, -1)
            fill = round(slot_w * val / 180)
            if fill > 0:
                cv2.rectangle(img, (sx, by0), (sx + fill, by1), bar_col, -1)
            else:
                cv2.rectangle(img, (sx, by0), (sx + 2, by1), MUTED, -1)
        label(img, "Closed -> Open", bx0, y0 + 90, 0.37, MUTED)
        if info["message"]:
            mcol = GOLD if (is_low or info["wrist_warn"]) else MUTED
            label(img, info["message"], bx1, y0 + 90, 0.40, mcol, right=True, width=330)
    elif info["message"]:
        mcol = GOLD if is_low else (TEXT if info["kind"] != "none" else MUTED)
        _draw_wrapped(img, info["message"], bx0, y0 + 54, bx1 - bx0, size=0.62, color=mcol, line_gap=26)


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
    if _seat.update(arm, elapsed_ms / 1000) and live.state != "STOPPED":
        # Also over a lost arm: sliding back is why it is lost.
        col, title, detail = GOLD, "MOVE FORWARD", "Slide your chair toward the robot"
        x = round(GOOD * 640)
        cv2.line(camera, (x, 60), (x, 420), GOLD, 2, AA)
        cv2.arrowedLine(camera, (x - 110, 60), (x - 8, 60), GOLD, 6, AA, tipLength=0.35)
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

    # Primary guidance hero card (readable from 1.5 m)
    hx0, hy0, hx1, hy1 = 656, 74, 1168, 182
    cv2.rectangle(out, (hx0, hy0), (hx1, hy1), _mix(col, PANEL, 0.14), -1)
    cv2.rectangle(out, (hx0, hy0), (hx1, hy1), _mix(col, LINE, 0.35), 1)
    cv2.rectangle(out, (hx0, hy0), (hx0 + 7, hy1), col, -1)
    _text(out, title, hx0 + 20, hy0 + 50, 1.24, col, width=hx1 - hx0 - 32, thickness=2)
    _text(out, detail, hx0 + 20, hy0 + 88, 0.70, TEXT, width=hx1 - hx0 - 32, thickness=1)

    # Dedicated hand status and five-finger bars
    _draw_hand(out, getattr(live, "hand_status", None))

    # Compact joint table
    for x, txt in ((664, "JOINT"), (824, "STATE"), (1054, "GOAL"), (1158, "ACTUAL")):
        label(out, txt, x, 319, 0.40, MUTED, x > 1000)
    for i, (name, (state, color)) in enumerate(zip(NAMES, states)):
        m = i + 1
        y = 344 + 38 * i
        label(out, f"{m:03d}", 664, y, 0.42, MUTED)
        label(out, name.title(), 708, y, 0.52, TEXT if m in live.joints else MUTED)
        _small_chip(out, state, 824, y, color, 108)
        for x, data in ((1054, live.goal), (1158, live.present)):
            value = "--"
            if data is not None and m in data and m in live.joints:
                value = f"{(data[m]-live.home[m])*360/4096:+.1f}"
            label(out, value, x, y, 0.49, TEXT if data is live.present else MUTED, True)
        # Same scale on all rows. Midpoint = locked pose.
        cy = y + 12
        cv2.line(out, (666, cy), (1156, cy), LINE, 2, AA)
        cv2.line(out, (911, cy - 3), (911, cy + 3), MUTED, 1)
        if m in live.joints:

            def at(data):
                return 911 + round(
                    245 * max(-1, min(1, (data[m] - live.home[m]) / 1024))
                )

            if live.present is not None:
                pos = at(live.present)
                cv2.line(out, (911, cy), (pos, cy), color, 2, AA)
                cv2.circle(out, (pos, cy), 3, color, -1, AA)
            goal = at(live.goal)
            cv2.line(out, (goal, cy - 5), (goal, cy + 5), TEXT, 2, AA)
    label(out, "Degrees from lock  /  +/-90 scale", 664, 493, 0.39, MUTED)
    label(
        out, "ABSOLUTE" if live.absolute else "RELATIVE", 1158, 493, 0.39, MUTED, True
    )
    cv2.line(out, (664, 504), (1159, 504), LINE)
    valid = sum(
        bool(arm["points"]["Right_" + n].get("valid"))
        for n in ("Shoulder", "Elbow", "Wrist")
    )
    label(out, f"Depth  {valid}/3", 664, 529, 0.48, MINT if valid == 3 else GOLD)
    dist = live.view_distance
    label(out, "Range  --" if dist is None else f"Range  {dist:.2f} m", 796, 529, 0.48)
    if live.blocked:
        label(
            out,
            "Guard  " + ", ".join(f"ID {m:03d}" for m in live.blocked),
            1158,
            529,
            0.46,
            GOLD,
            True,
            width=185,
        )
    else:
        label(out, "D455", 1158, 529, 0.46, MUTED, True)

    # Bottom keyboard hints: S Stop is primary; secondary keys stay calm and stable
    cv2.rectangle(out, (20, 553), (176, 599), _mix(RED, BG, 0.25), -1)
    cv2.rectangle(out, (20, 553), (176, 599), RED, 2)
    cv2.rectangle(out, (28, 560), (62, 592), RED, -1)
    _text(out, "S", 38, 584, 0.68, BG, thickness=2)
    _text(out, "STOP", 74, 584, 0.72, TEXT, thickness=2)
    cv2.line(out, (192, 558), (192, 594), LINE, 1)
    for x, key, txt, dim in [
        (208, "G", "Locked" if live.fault else "Resume", bool(live.fault)),
        (334, "R", "Locked" if live.fault else "New operator", bool(live.fault)),
        (516, "V", "Raw / filtered", False),
        (706, "D", "Camera / depth / pose", False),
        (1044, "Q", "Exit", False),
    ]:
        cv2.rectangle(out, (x, 562), (x + 28, 590), LINE, -1)
        kcol = MUTED if dim else TEXT
        tcol = MUTED if (dim or key in ("V", "D")) else TEXT
        label(out, key, x + 8, 582, 0.50, kcol)
        label(out, txt, x + 37, 582, 0.48, tcol)
    if robot and getattr(live, "wrist_fixed", None) is not None:
        for x, key in ((1200, "J"), (1238, "K")):
            cv2.rectangle(whole, (x, 561), (x + 31, 591), LINE, -1)
            label(whole, key, x + 9, 583, 0.56)
        places = getattr(getattr(live, "hand", None), "places", None)
        label(whole, f"Turn hand ({live.wrist_fixed})" if places is None else
              "Palm down / side: rest and twist", 1283, 583, 0.54)
    return whole
