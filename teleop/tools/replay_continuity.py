"""Compare angle streams during and after real and masked gaps."""

import sys
import csv
import math
from collections import defaultdict
from pathlib import Path
from replay_akc import (
    recordings,
    confirmed,
    remove_depth,
    trace,
    AKC,
    xyz,
    JOINTS,
    flex,
    world_angles,
    calibrated_elbow,
    overlapped,
)
from arm_continuity import Continuity, current_angle


def frames(h, s, e):
    for r, arm, event in zip(trace(h, s, e, False), h[len(h) - len(e) :], e):
        p = arm.get("points") or {}
        raw = (world_angles(arm.get("world_points")) or {}).get("elbow")
        pose = None if raw is None else calibrated_elbow(raw)
        overlap = "elbow" in overlapped(p)
        joints = [xyz(p.get(k)) for k in JOINTS[:3]]
        angle = (
            flex(*joints)
            if r[3] and not overlap and pose is not None and None not in joints
            else None
        )
        yield event["t"], r[0] == "LIVE", p, pose, angle, overlap and not r[3]


def evaluate(rows, intr, mask, tracker_type=Continuity, on_hold=None):
    data = defaultdict(list)
    tracker = tracker_type()
    model = AKC(intr)
    prior = base = None
    gap = False
    post = []
    streak = [0, 0]
    for i, (t, live, p, pose, angle, overlap) in enumerate(rows):
        if not live or not (
            mask and i % 19 < 5 and angle is not None or not mask and overlap
        ):
            streak = [0, 0]
        if not live:
            tracker = tracker_type()
            model = AKC(intr)
            prior = base = None
            gap = False
            post = []
            continue
        hidden = mask and i % 19 < 5
        measure = None if hidden else angle
        old = tracker.value
        before = base
        if measure is not None:
            model.observe(t, p)
            prior = None
            base = measure
            out, src = tracker.update(t, measure)
            if gap:
                post = []
                start = t
                data["p5_return"].append(abs(base - before))
                data["p6_return"].append(abs(out - old))
            if gap or post:
                post.append(
                    (abs(base - before), abs(out - old), abs(out - base), t - start)
                )
                if len(post) == 5:
                    data["p5_peak"].append(max(x[0] for x in post))
                    data["p6_peak"].append(max(x[1] for x in post))
                    data["lag_deg"].extend(x[2] for x in post)
                    hit = next((x[3] for x in post if x[2] <= 3), None)
                    data["unsettled"].append(int(hit is None))
                    data["end_miss"].append(int(post[-1][2] > 3))
                    data["rebound"].append(
                        int(
                            hit is not None
                            and any(x[3] > hit and x[2] > 3 for x in post)
                        )
                    )
                    if hit is not None:
                        data["ms"].append(1000 * hit)
                    post = []
            gap = False
            continue
        post = []
        eligible = hidden if mask else overlap
        points = remove_depth(p)
        guess = model.predict(t, points, pose) if eligible else None
        candidate = guess.angle if confirmed(t, guess, prior) else None
        prior = (t, guess.angle) if guess else None
        fallback = None
        if (
            eligible
            and model.last
            and 0 < t - model.last[0] <= 0.18
            and pose is not None
            and "shoulder" not in overlapped(p)
        ):
            a = current_angle(points, intr, model.last)
            if a is not None and 0 <= a <= 150 and abs(a - pose) <= 25:
                fallback = a
        if candidate is not None:
            base = candidate
        out, src = tracker.update(t, None, candidate, fallback)
        if base is None:
            continue
        gap = gap or eligible
        if not eligible or (mask and angle is None):
            continue
        if on_hold is not None and src == "hold":
            on_hold(p, pose, model.last, t)
        data["p5_updates"].append(int(candidate is not None))
        data["p6_updates"].append(int(src in ("akc", "ray")))
        for j, key in enumerate(("p5_updates", "p6_updates")):
            streak[j] = streak[j] + 1 if data[key][-1] else 0
            data[key + "_streak"].append(streak[j])
        data["jump5"].append(abs(base - before))
        data["jump6"].append(abs(out - old))
        if mask and i > 0 and rows[i - 1][4] is not None and rows[i - 1][1]:
            change = angle - rows[i - 1][4]
            data["delta_error"].append(abs(out - old - change))
            if abs(change) <= 1:
                data["quiet"].append(abs(out - old))
            if abs(change) >= 5:
                data["fast"].append(abs(out - angle))
        if mask:
            data["p5_err"].append(abs(base - angle))
            data["p6_err"].append(abs(out - angle))
    return data


def report(name, mode, data):
    def avg(k):
        a = data[k]
        return round(sum(a) / len(a), 3) if a else ""

    def p95(k):
        a = sorted(data[k])
        return round(a[math.ceil(0.95 * len(a)) - 1], 2) if a else ""

    return [
        name,
        mode,
        len(data["p5_updates"]),
        sum(data["p5_updates"]),
        sum(data["p6_updates"]),
        avg("p5_err"),
        avg("p6_err"),
        len(data["p5_return"]),
        p95("p5_return"),
        p95("p6_return"),
        len(data["p5_peak"]),
        p95("p5_peak"),
        p95("p6_peak"),
        avg("lag_deg"),
        p95("ms"),
        sum(data["unsettled"]),
        sum(n == 3 for n in data["p5_updates_streak"]),
        sum(n == 3 for n in data["p6_updates_streak"]),
        p95("jump5"),
        p95("jump6"),
    ]


def run(root):
    writer = csv.writer(sys.stdout)
    writer.writerow(
        "run mode frames updates5 updates6 mae5 mae6 returns p95step5 p95step6 windows p95peak5 p95peak6 lagMAE p95msHit missed sustained5 sustained6 gap95_5 gap95_6".split()
    )
    totals = {mode: defaultdict(list) for mode in ("actual", "masked")}
    for name, h, s, e, intr in recordings(root):
        rows = list(frames(h, s, e))
        for mode, total in totals.items():
            data = evaluate(rows, intr, mode == "masked")
            writer.writerow(report(name, mode, data))
            for k, v in data.items():
                total[k].extend(v)
    for mode, total in totals.items():
        writer.writerow(report("TOTAL", mode, total))


if __name__ == "__main__":
    run(Path(sys.argv[1]))
