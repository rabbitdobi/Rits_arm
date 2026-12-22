"""Replay a bench run through the full current pipeline (angles, overlap, fusion, control).

Usage: python tools/replay_full.py <linux-demo dir> <fingers-*.human-arm.jsonl> <mirror-*.jsonl>

Uses the recorded tracker frames (skeleton, image points, depth) and the mirror log's
timestamps and settings, drives the current MirrorControl against a simple motor model,
and prints how long it was live, restarts, and per-joint lag behind the commanded target.
"""
import json
import statistics as st
import sys
from unittest.mock import Mock

sys.path.insert(0, sys.argv[1])
from arm_mirror import COUNTS_PER_DEG as C, MirrorControl  # noqa: E402

H = [json.loads(line) for line in open(sys.argv[2])]
M = [json.loads(line) for line in open(sys.argv[3])]
S, E = M[0], M[1:]
offset = len(H) - len(E)
state = {int(k): float(v) for k, v in S["start_goal"].items()}
goal, vel = dict(state), {m: 0.0 for m in state}
bus = Mock()
bus.fast_positions.side_effect = bus.positions.side_effect = lambda: {m: int(round(v)) for m, v in state.items()}
bus.send_pose.side_effect = lambda p: goal.update(p)


def advance(dt, speed=S["speed_deg"], accel=970.0):
    for m in state:
        want = max(-speed * C, min(speed * C, (goal[m] - state[m]) / max(dt, 1e-3)))
        vel[m] += max(-accel * C * dt, min(accel * C * dt, want - vel[m]))
        state[m] += vel[m] * dt


clock = [0.0]
c = MirrorControl(bus, {int(k): tuple(v) for k, v in S["limits"].items()}, S["joints"], S["signs"],
                  S["gains"], S["range_deg"], S["speed_deg"], goal={m: int(v) for m, v in state.items()},
                  clock=lambda: clock[0], start_delay=5.0)
live = restarts = 0
previous = None
lag = {m: [] for m in c.joints}
for i, e in enumerate(E):
    if i:
        advance(e["t"] - E[i - 1]["t"])
    clock[0] = e["t"]
    c.frame({"human_arm": H[i + offset], "depth": {"color_frame_number": i}}, 0xFF, e["t"], e["t"])
    restarts += previous == "LIVE" and c.state == "WAIT"
    previous = c.state
    if c.state == "LIVE":
        live += 1
        for m in c.joints:
            lag[m].append(abs(goal[m] - state[m]) / C)
print(f"live {100 * live / len(E):.0f}%, restarts {restarts}")
for m, values in lag.items():
    values.sort()
    print(f"  motor {m}: lag median {st.median(values):.1f} deg, p90 {values[int(.9 * len(values))]:.1f} deg")
