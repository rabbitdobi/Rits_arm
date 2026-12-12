"""Replay a bench mirror log through the current MirrorControl with a simple motor model.

Usage: python tools/replay_mirror.py <linux-demo dir> output/mirror-<time>.jsonl [speed_deg]

The motor moves toward its goal at the profile velocity (with acceleration), so the
reported lag between what the operator's elbow asks for and where the motor is
approximates the bench.
"""
import collections
import json
import statistics as st
import sys
from unittest.mock import Mock

sys.path.insert(0, sys.argv[1])
from arm_mirror import COUNTS_PER_DEG, NAMES, MirrorControl  # noqa: E402

L = [json.loads(line) for line in open(sys.argv[2])]
settings, E = L[0], L[1:]
speed = float(sys.argv[3]) if len(sys.argv) > 3 else settings["speed_deg"]
accel = float(sys.argv[4]) if len(sys.argv) > 4 else 645.0  # deg/s^2
state = {int(k): float(v) for k, v in settings["start_goal"].items()}
goal = {m: v for m, v in state.items()}
vel = {m: 0.0 for m in state}
bus = Mock()
bus.positions.side_effect = lambda: {m: int(round(v)) for m, v in state.items()}
bus.fast_positions.side_effect = bus.positions.side_effect
bus.send_pose.side_effect = lambda p: goal.update(p)
clock = [E[0]["t"]]


def advance(dt):
    vmax, a = speed * COUNTS_PER_DEG, accel * COUNTS_PER_DEG
    for m in state:
        err = goal[m] - state[m]
        want = max(-vmax, min(vmax, err / max(dt, 1e-3)))
        vel[m] += max(-a * dt, min(a * dt, want - vel[m]))
        state[m] += vel[m] * dt


class Replay(MirrorControl):
    def measure(self, frame):
        return frame["_m"]


c = Replay(bus, {int(k): tuple(v) for k, v in settings["limits"].items()}, settings["joints"],
           settings["signs"], settings["gains"], settings["range_deg"], speed,
           goal={m: int(v) for m, v in state.items()}, clock=lambda: clock[0], start_delay=5.0)
states, restarts, lag = collections.Counter(), 0, []
prev = None
for i, e in enumerate(E):
    if i:
        advance(e["t"] - E[i - 1]["t"])
    clock[0] = e["t"]
    c.frame({"_m": (e["skeleton"] or None, e["depth"], e.get("operator_z")),
             "depth": {"color_frame_number": i}}, 0xFF, e["t"], e["t"])
    states[c.state] += 1
    restarts += prev == "LIVE" and c.state == "WAIT"
    prev = c.state
    if c.state == "LIVE":
        m = c.joints[0]
        n = NAMES[m - 1]
        raw = (e["skeleton"] or {}).get(n)
        if raw is not None and c.zero.get(n) is not None:
            want = c.start[m] + c.signs[m] * (raw - c.zero[n]) * COUNTS_PER_DEG
            want = max(c.home[m] - c.range, min(c.home[m] + c.range, want))
            lag.append(abs(want - state[m]) / COUNTS_PER_DEG)
print(f"speed {speed:g} deg/s: LIVE {100 * states['LIVE'] / len(E):.0f}%, restarts {restarts}, "
      f"lag behind operator median {st.median(lag):.1f} deg, p90 {sorted(lag)[int(.9 * len(lag))]:.1f} deg")
