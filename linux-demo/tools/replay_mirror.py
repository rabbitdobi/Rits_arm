"""Replay a bench mirror log through the current MirrorControl (mock motors).

Usage: python tools/replay_mirror.py . output/mirror-<time>.jsonl
"""
import json, sys, collections
from unittest.mock import Mock
sys.path.insert(0, sys.argv[1])
import arm_mirror
from arm_mirror import MirrorControl

L = [json.loads(l) for l in open(sys.argv[2])]
settings, E = L[0], L[1:]
state = {int(k): v for k, v in settings["start_goal"].items()}
bus = Mock(); bus.positions.side_effect = lambda: dict(state); bus.send_pose.side_effect = lambda p: state.update(p)
clock = [0.0]

class Replay(MirrorControl):
    def measure(self, frame):
        return frame["_m"]

c = Replay(bus, {int(k): tuple(v) for k, v in settings["limits"].items()}, settings["joints"],
           settings["signs"], settings["gains"], settings["range_deg"], settings["speed_deg"],
           goal=dict(state), clock=lambda: clock[0], start_delay=5.0)
states, restarts, m3 = collections.Counter(), 0, []
prev = None
for i, e in enumerate(E):
    clock[0] = e["t"]
    skel = e["skeleton"] or None
    c.frame({"_m": (skel, e["depth"], e.get("operator_z", e.get("shoulder_z"))), "depth": {"color_frame_number": i}}, 0xFF, e["t"], e["t"])
    states[c.state] += 1
    if prev == "LIVE" and c.state == "WAIT": restarts += 1
    prev = c.state
    m3.append(state[3])
print("states", dict(states), f"LIVE {100*states['LIVE']/len(E):.0f}%", "restarts", restarts,
      "motor3 range", min(m3), max(m3))
