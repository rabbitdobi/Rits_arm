"""Compare base commands on identical rolling one-second motion windows."""

import csv
import sys
from bisect import bisect_left
from pathlib import Path
from replay_ab import C, read, replay
from arm_mirror import world_angles, wrap
from torso_heading import pair_yaw


def features(h):
    p = h.get("world_points")
    a = world_angles(p, h.get("points")) or {}
    return (
        a.get("base"),
        a.get("elbow"),
        pair_yaw(p, "Shoulder", 0.16),
        pair_yaw(p, "Hip", 0.09),
    )


def compare(h, s, e):
    rows = []
    for weight in (0, 0.25, 0.5, 0.75, 1):
        trace = []

        def save(c, goal, t):
            trace.append(
                (
                    c.state == "LIVE",
                    goal[1],
                    c.joint_good.get("base") == t,
                    abs(goal[1] - c.home[1]) >= c.ranges[1],
                )
            )

        opts = dict(
            adaptive_shoulder=True,
            soft_return=True,
            depth_guard=True,
            torso_compensation=weight,
            shoulder_floor=860 if 2 in s["joints"] else None,
        )
        result = replay(h, s, e, opts, 825, audit=save)
        rows.append((weight, trace, result[6]))
    f = [features(v) for v in h[-len(e) :]]
    times = [v["t"] for v in e]
    windows = []
    for i, t in enumerate(times):
        j = bisect_left(times, t - 1)
        if t - times[j] < 0.92 or not all(
            all(r[0] for r in trace[j : i + 1]) for _, trace, _ in rows
        ):
            continue
        if any(x is None for x in f[i] + f[j]):
            continue
        arm, bend, shoulder, hip = [wrap(x - y) for x, y in zip(f[i], f[j])]
        if abs(shoulder - hip) > 12:
            continue
        body = (shoulder + hip) / 2
        if abs(body) >= 15 and abs(wrap(arm - body)) <= 8:
            windows.append(("body", j, i, body))
        if abs(body) <= 5 and 20 <= abs(arm) <= 90:
            windows.append(("turn", j, i, arm))
        if abs(bend) >= 45 and abs(wrap(arm - body)) <= 12:
            windows.append(("bend", j, i, bend))
    for weight, trace, stops in rows:
        live = [v for v in trace if v[0]]
        result = [
            weight,
            len(live),
            sum(not v[2] for v in live),
            sum(v[3] for v in live),
            stops,
        ]
        for name in ("body", "turn", "bend"):
            moves = [
                ((trace[i][1] - trace[j][1]) * s["signs"][0] / C, ref)
                for kind, j, i, ref in windows
                if kind == name
            ]
            result.extend([len(moves), round(sum(abs(m) for m, _ in moves), 3)])
            if name == "turn":
                result.append(sum(m * r > 0 for m, r in moves))
        yield result


if __name__ == "__main__":
    w = csv.writer(sys.stdout)
    w.writerow(
        "run weight live held limit stops body_n body_sum turn_n turn_sum same_dir bend_n bend_sum".split()
    )
    for p in sorted(Path(sys.argv[1]).rglob("*mirror-*.jsonl*")):
        if not p.name.endswith((".jsonl", ".jsonl.gz")):
            continue
        s, *e = read(p)
        if 1 not in s["joints"]:
            continue
        if s.get("robot_zero"):
            raise ValueError("relative logs only")
        run = p.name.split("mirror-")[1].split(".")[0]
        (human,) = [
            x
            for x in p.parent.glob("*fingers-" + run + "*.human-arm.jsonl*")
            if x.name.endswith((".jsonl", ".jsonl.gz"))
        ]
        for row in compare(read(human), s, e):
            w.writerow([run, *row])
