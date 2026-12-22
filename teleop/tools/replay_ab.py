"""Offline comparison. Run python3 tools/replay_ab.py logs/ [simulated_board] [configured_floor]."""

import sys
import json
import csv
import gzip
import math
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from arm_mirror import MirrorControl, COUNTS_PER_DEG as C


def read(p):
    with (gzip.open if p.suffix == ".gz" else open)(p, "rt") as f:
        return [json.loads(s) for s in f]


def replay(h, s, e, opts, board, trace=None, audit=None):
    assert len(h) - len(e) in (0, 1), "unpaired frames"
    state = {int(k): float(v) for k, v in s["start_goal"].items()}
    goal = dict(state)
    vel = dict.fromkeys(state, 0.0)

    def pos():
        return {k: round(v) for k, v in state.items()}

    bus = SimpleNamespace(fast_positions=pos, positions=pos, send_pose=goal.update)
    speed = s["speed_deg"]
    c = MirrorControl(
        bus,
        {int(k): v for k, v in s["limits"].items()},
        s["joints"],
        s["signs"],
        s["gains"],
        s["range_deg"],
        speed,
        goal=pos(),
        clock=lambda: t,
        start_delay=5.0,
        shoulder_down_deg=s.get("shoulder_down_deg", 15) or None,
        shoulder_board=s.get("shoulder_board"),
        **opts
    )
    live = low = active = returns = rapid = lag = stops = 0
    previous = None
    contact = under = travel = 0
    old_shoulder = goal[2]
    for i, (frame, row) in enumerate(zip(h[len(h) - len(e) :], e)):
        t = row["t"]
        dt = 0.0
        if i:
            dt = t - e[i - 1]["t"]
            for m in state:
                want = max(
                    -speed * C, min(speed * C, (goal[m] - state[m]) / max(dt, 0.001))
                )
                vel[m] += max(-970 * C * dt, min(970 * C * dt, want - vel[m]))
                state[m] += vel[m] * dt
            if state[2] <= board:
                state[2] = board
                vel[2] = max(0, vel[2])
        old = goal[3]
        last = c.joint_good.get("elbow", -math.inf) if c.state == "LIVE" else -math.inf
        c.frame({"human_arm": frame, "depth": {"color_frame_number": i}}, 255, t, t)
        if audit is not None:
            audit(c, goal, t)
        stops += previous == "LIVE" and c.state != "LIVE"
        previous = c.state
        if c.state != "LIVE":
            continue
        live += 1
        if 2 in c.joints:
            if trace is not None:
                trace.append(
                    (t - e[0]["t"], c.filters["shoulder"].value, goal[2], state[2])
                )
            active += 1
            contact += state[2] <= board
            under += goal[2] < board
            travel += abs(goal[2] - old_shoulder)
            old_shoulder = goal[2]
            low += goal[2] == max(c.floor[2], c.home[2] - c.ranges[2], c.limits[2][0])
        if (
            0.1 <= t - last <= 1
            and dt < t - last - 0.0001
            and c.joint_good.get("elbow") == t
        ):
            returns += 1
            rapid += abs(goal[3] - old) > max(1, int(30 * C * dt))
        lag += abs(c._target()[3] - goal[3]) / C
    return [
        live,
        active,
        low,
        returns,
        rapid,
        round(lag, 2),
        stops,
        contact,
        under,
        round(travel / C, 2),
    ]


if __name__ == "__main__":
    board = int(sys.argv[2]) if len(sys.argv) > 2 else 825
    floor = int(sys.argv[3]) if len(sys.argv) > 3 else 860
    w = csv.writer(sys.stdout)
    w.writerow(
        "run,variant,live,shoulder_live,floor_goal,elbow_returns,fast_returns,elbow_error_sum_deg,stops,contact_frames,below_board_goals,shoulder_travel_deg".split(
            ","
        )
    )
    for p in sorted(Path(sys.argv[1]).rglob("*mirror-*.jsonl*")):
        if not p.name.endswith((".jsonl", ".jsonl.gz")):
            continue
        run = p.name.split("mirror-")[1].split(".")[0]
        human = next(
            x
            for x in p.parent.glob("*fingers-" + run + "*.human-arm.jsonl*")
            if x.name.endswith((".jsonl", ".jsonl.gz"))
        )
        h = read(human)
        s, *e = read(p)
        assert not s.get("robot_zero")
        guard = dict(shoulder_floor=floor) if 2 in s["joints"] else {}
        variants = {
            "baseline": {},
            "adaptive": dict(adaptive_shoulder=True),
            "floor": guard,
            "mapped": dict(adaptive_shoulder=True, **guard),
            "combined": dict(adaptive_shoulder=True, soft_return=True, **guard),
        }
        for name, opts in variants.items():
            w.writerow([run, name, *replay(h, s, e, opts, board)])
