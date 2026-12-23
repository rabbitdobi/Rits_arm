"""Offline checks for matched relative mirror-hand recordings (no hardware imports).

python3 tools/replay_mirror_hand.py path/to/mirror-*.jsonl[.gz]
Uses immediate simulated motor feedback to isolate tracking. Separately feeds recorded
positions and prior goals to stall detection, stopping at the first conflict. The
wrist comparison assumes the 0/90/180 bench calibration unless recorded in settings.
"""
import argparse
from collections import Counter
import json
from pathlib import Path
from types import SimpleNamespace

from replay_ab import read
from arm_mirror import MirrorControl
from hand_link import HandLink


def companion(path, pattern):
    files = [p for p in path.parent.glob(pattern) if p.name.endswith((".jsonl", ".jsonl.gz"))]
    if len(files) != 1:
        raise ValueError(f"{path.name}: expected one {pattern}, found {len(files)}")
    return read(files[0])


def controller(s, clock, write=None, consensus=False):
    goal = {int(k): v for k, v in s["start_goal"].items()}
    bus = SimpleNamespace(fast_positions=goal.copy, send_pose=goal.update)
    return MirrorControl(bus, {int(k): v for k, v in s["limits"].items()}, s["joints"],
                         s["signs"], s["gains"], s["range_deg"], s["speed_deg"],
                         goal=goal, clock=clock, start_delay=5, log=write,
                         shoulder_down_deg=s.get("shoulder_down_deg") or None,
                         shoulder_board=s.get("shoulder_board"), shoulder_floor=s.get("shoulder_floor"),
                         elbow_consensus=consensus)


def conflict(s, rows):
    c = controller(s, lambda: 0)
    for prev, row in zip(rows, rows[1:]):
        # Older logs time camera capture, not the stall check. Reuse the
        # recorded detector decisions rather than inventing a processing delay.
        if not row.get("present"):
            continue
        c.goal = {int(k): v for k, v in prev["goal"].items()}
        c.present = {int(k): v for k, v in row["present"].items()}
        for key, value in (row.get("blocked") or {}).items():
            if (prev.get("blocked") or {}).get(key) == value:
                continue
            c.present[int(key)] = value
            c._retreat(int(key), row["t"])
            if c.fault:
                return dict(seconds=round(row["t"] - rows[0]["t"], 2), **c.fault)


def reversals(values):
    steps = [b - a for a, b in zip(values, values[1:])]
    return sum(a * b < 0 and min(abs(a), abs(b)) >= 4 for a, b in zip(steps, steps[1:]))


def rapid_finger_turns(packets):
    """Ignore stationary/small steps, so a one-packet hold cannot hide a turn."""
    total = 0
    for finger in range(5):
        previous, last = 0, 0.
        for a, b in zip(packets, packets[1:]):
            step = b["values"][finger] - a["values"][finger]
            if abs(step) >= 4:
                if step * previous < 0 and b["t"] - last <= .30:
                    total += 1
                previous, last = step, b["t"]
    return total


def compare(s, rows, human, targets, consensus, window, timed=False):
    out, packets = [], []
    finger_error, wrist_error = [], []
    c = controller(s, lambda: t, lambda line: out.append(json.loads(line)), consensus)
    cfg = s["hand"]
    hand = HandLink(SimpleNamespace(write=len), wrist=cfg["wrist"], wrist_sign=cfg["wrist_sign"],
                    wrist_gain=cfg["wrist_gain"], log=packets.append, timed_slew=timed,
                    wrist_cal=cfg.get("wrist_cal") or dict(palm=0, neutral=90, back=180),
                    steady=cfg.get("steady", False), wrist_fixed=cfg.get("wrist_fixed"))
    for i, (row, arm, target) in enumerate(zip(rows, human, targets)):
        t = row["t"]
        c.frame(dict(human_arm=arm, depth=dict(color_frame_number=i)), 255, t, t)
        packet = hand.update(dict(targets=target), t, paused=c.tracking not in ("LIVE", "PARTIAL"))
        if packet:
            if packets[-1]["fingers_valid"]:
                finger_error.extend(abs(a - b) for a, b in zip(
                    hand.fingers, target["fingers"]["targets_0_180"]))
            if packets[-1]["wrist_valid"]:
                wrist_error.append(abs(hand.wrist_value - hand._wrist_target(target["wrist"])))
    steps = [abs(x["filtered"]["elbow"] - y["filtered"]["elbow"]) for x, y in zip(out, out[1:])
             if x["verdict"].get("elbow") == y["verdict"].get("elbow") == "ok"]
    stats = dict(tracking=Counter(x["tracking"] for x in out), elbow_pairs=len(steps),
                 jumps_over_15=sum(d > 15 for d in steps), max_step=round(max(steps, default=0), 2),
                 consensus_frames=sum(x["source"].get("elbow") == "depth_consensus" for x in out),
                 packets=len(packets))
    if cfg["wrist"]:
        stats["wrist_reversals"] = reversals([x["values"][5] for x in packets])
    stats["finger_reversals"] = sum(reversals([x["values"][j] for x in packets]) for j in range(5))
    stats["finger_turns_300ms"] = rapid_finger_turns(packets)
    for name, errors in (("wrist_error_p90_deg", wrist_error), ("finger_error_p90_units", finger_error)):
        if errors:
            stats[name] = round(sorted(errors)[int(.9 * len(errors))], 2)
    if window:
        angles = [x["filtered"]["elbow"] for x, a in zip(out, human)
                  if window[0] <= a["timestamp_ms"] / 1000 <= window[1] and x["verdict"].get("elbow") == "ok"]
        stats["elbow_window_min_max"] = [min(angles), max(angles)] if angles else None
    return stats


def report(path, window):
    stamp = path.name.split("mirror-")[-1].split(".")[0]
    s, *rows = read(path)
    if not s.get("hand") or any(s.get(k) for k in ("robot_zero", "depth_guard", "recover_elbow",
                                                  "soft_return", "torso_compensation", "adaptive_shoulder")):
        raise ValueError("Expected default relative mirror-hand settings")
    human = companion(path, f"*fingers-{stamp}*.human-arm.jsonl*")
    targets = companion(path, f"*fingers-{stamp}*.targets.jsonl*")
    # Q is handled after logging the camera frame and before calling the controller.
    if (len(human) != len(targets) or len(human) - len(rows) not in (0, 1)
            or any(a["timestamp_ms"] != b["timestamp_ms"] for a, b in zip(human, targets))
            or any(abs((r["t"] - rows[0]["t"]) - (a["timestamp_ms"] - human[0]["timestamp_ms"]) / 1000)
                   > 0.08 for r, a in zip(rows, human))):
        raise ValueError(f"{stamp}: mismatched camera and arm frames")
    return dict(run=stamp, conflict=conflict(s, rows),
                default=compare(s, rows, human, targets, False, window),
                timed=compare(s, rows, human, targets, False, window, timed=True),
                consensus=compare(s, rows, human, targets, True, window))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("logs", nargs="+", type=Path)
    parser.add_argument("--window", nargs=2, type=float, metavar=("START_S", "END_S"))
    args = parser.parse_args()
    for path in args.logs:
        print(json.dumps(report(path, args.window), indent=2))
