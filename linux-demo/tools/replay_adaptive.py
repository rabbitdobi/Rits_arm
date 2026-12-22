"""P6 vs P7, paired offline replays."""

import sys, csv, math
from pathlib import Path
from collections import defaultdict
from statistics import mean
from replay_continuity import frames, recordings, evaluate
from arm_continuity import Continuity, AdaptiveContinuity


def results(data):
    def avg(key):
        return round(mean(data[key]), 3) if data[key] else ""

    def p95(key):
        items = sorted(data[key])
        return round(items[math.ceil(0.95 * len(items)) - 1], 3) if items else ""

    return [
        len(data["p6_updates"]),
        sum(data["p6_updates"]),
        avg("p6_err"),
        avg("delta_error"),
        avg("quiet"),
        avg("fast"),
        p95("jump6"),
        len(data["p6_return"]),
        p95("p6_return"),
        len(data["p6_peak"]),
        p95("p6_peak"),
        avg("lag_deg"),
        p95("ms"),
        sum(data["unsettled"]),
        sum(data["end_miss"]),
        sum(data["rebound"]),
        len(data["quiet"]),
        len(data["fast"]),
    ]


def run(root):
    writer = csv.writer(sys.stdout)
    writer.writerow(
        "run mode version frames updates mae deltaMAE quietStep fastMAE gap95 returns step95 windows peak95 lagMAE hit95ms missed endMiss rebound quietN fastN".split()
    )
    totals = defaultdict(lambda: defaultdict(list))
    for name, h, s, e, intr in recordings(root):
        rows = list(frames(h, s, e))
        for mode in ("actual", "masked"):
            for version, tracker in (("P6", Continuity), ("P7", AdaptiveContinuity)):
                data = evaluate(rows, intr, mode == "masked", tracker)
                writer.writerow([name, mode, version, *results(data)])
                for k, v in data.items():
                    totals[mode, version][k].extend(v)
    for (mode, version), data in totals.items():
        writer.writerow(["TOTAL", mode, version, *results(data)])


if __name__ == "__main__":
    run(Path(sys.argv[1]))
