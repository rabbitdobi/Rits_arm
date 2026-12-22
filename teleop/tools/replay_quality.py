"""Compare P2 to the previous combined configuration on matched relative logs."""

import csv
import sys
from pathlib import Path
from replay_ab import read, replay, C


class Audit:
    def __init__(self):
        self.previous = self.goal = None
        self.jumps = self.travel = self.shadow = self.rejected = self.fused = 0
        self.variation = self.samples = self.holes = 0
        self.commands = []
        self.values = []
        self.reversals = 0
        self.delta = None
        self.series = {}

    def __call__(self, c, goal, t):
        self.commands.append((c.state, tuple(goal.values())))
        if c.state != "LIVE":
            self.previous = self.goal = self.delta = None
            return
        if self.goal is not None:
            self.travel += abs(goal[3] - self.goal) / C
        self.goal = goal[3]
        self.shadow += c.shadow_elbow is not None
        self.rejected += c.depth_status in ("length", "implausible", "depth_edge")
        self.fused += c.source.get("elbow") == "fused"
        if c.joint_good.get("elbow") != t:
            self.previous = self.delta = None
            self.holes += 1
            return
        v = c.filters["elbow"].value
        self.values.append(v)
        self.series[t] = v
        if self.previous is not None:
            delta = abs(v - self.previous)
            step = v - self.previous
            if (
                self.delta is not None
                and step * self.delta < 0
                and min(abs(step), abs(self.delta)) > 5
            ):
                self.reversals += 1
            self.delta = step
            self.jumps += delta > 15
            self.variation += delta
            self.samples += 1
        self.previous = v

    def result(self):
        vals = sorted(self.values)
        span = vals[int(0.95 * len(vals))] - vals[int(0.05 * len(vals))] if vals else 0
        return [
            self.fused,
            self.rejected,
            self.shadow,
            self.jumps,
            self.samples,
            round(self.variation, 2),
            round(self.travel, 2),
            round(span, 2),
            self.holes,
            self.reversals,
        ]


def main(root):
    w = csv.writer(sys.stdout)
    w.writerow(
        "run variant live stops error_sum fused flagged shadow jumps pairs variation travel span holds reversals changed_deg_sum max_change_deg".split()
    )
    for p in sorted(root.rglob("*mirror-*.jsonl*")):
        if not p.name.endswith((".jsonl", ".jsonl.gz")):
            continue
        run = p.name.split("mirror-")[1].split(".")[0]
        (human,) = [
            x
            for x in p.parent.glob("*fingers-" + run + "*.human-arm.jsonl*")
            if x.name.endswith((".jsonl", ".jsonl.gz"))
        ]
        h = read(human)
        s, *e = read(p)
        if s.get("robot_zero"):
            raise ValueError("relative logs only")
        opts = dict(
            adaptive_shoulder=True,
            soft_return=True,
            shoulder_floor=860 if 2 in s["joints"] else None,
        )
        for name, flags in [
            ("previous", {}),
            ("audit", dict(audit_overlap=True)),
            ("guard", dict(depth_guard=True, audit_overlap=True)),
        ]:
            a = Audit()
            m = replay(h, s, e, dict(opts, **flags), 825, audit=a)
            if name == "previous":
                ref = a.commands
                series = a.series
            if name == "audit" and a.commands != ref:
                raise RuntimeError("audit changed commands")
            if a.series.keys() != series.keys():
                raise RuntimeError("changed valid frames")
            changes = [abs(v - series[t]) for t, v in a.series.items()]
            w.writerow(
                [
                    run,
                    name,
                    m[0],
                    m[6],
                    m[5],
                    *a.result(),
                    round(sum(changes), 2),
                    round(max(changes, default=0), 2),
                ]
            )


if __name__ == "__main__":
    main(Path(sys.argv[1]))
