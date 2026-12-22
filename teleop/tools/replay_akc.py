"""P5: offline only. Run python3 tools/replay_akc.py /path/to/logs."""

import csv
import gzip
import json
import sys
from pathlib import Path
from replay_ab import read
from replay_overlap import trace
from arm_akc import AKC, JOINTS, flex, xyz, ray
from arm_mirror import world_angles, calibrated_elbow, overlapped


def remove_depth(points):
    masked = points.copy()
    for k in JOINTS[:2]:
        p = points.get(k) or {}
        masked[k] = {field: p.get(field) for field in ("visible", "image_x", "image_y")}
    return masked


def confirmed(t, guess, prior):
    return bool(
        guess and prior and 0 < t - prior[0] <= 0.1 and abs(guess.angle - prior[1]) <= 8
    )


def evaluate(h, s, e, intr):
    rows = trace(h, s, e, False)
    aligned = h[len(h) - len(e) :]
    actual = AKC(intr)
    test = AKC(intr)
    stats = dict(
        holds=0,
        overlaps=0,
        p4=0,
        p5=0,
        extra=0,
        upper=0,
        masked=0,
        accepted=0,
        all_hold_deg=0.0,
        all_akc_deg=0.0,
        ray_deg=0.0,
        hold_deg=0.0,
        pose_deg=0.0,
        akc_deg=0.0,
        hold_mm=0.0,
        akc_mm=0.0,
        bad=0,
        raybad=0,
        holdbad=0,
    )
    pending = previous = None
    for i, (r, arm, event) in enumerate(zip(rows, aligned, e)):
        t = event["t"]
        p = arm.get("points") or {}
        raw = (world_angles(arm.get("world_points")) or {}).get("elbow")
        pose = None if raw is None else calibrated_elbow(raw)
        if r[0] != "LIVE":
            actual = AKC(intr)
            test = AKC(intr)
            pending = previous = None
            continue
        clear = r[3] and pose is not None and "elbow" not in overlapped(p)
        if clear:
            actual.observe(t, p)
        if not r[3]:
            stats["holds"] += 1
            stats["p4"] += int(r[1] is not None)
        if not r[3] and "elbow" in overlapped(p):
            stats["overlaps"] += 1
            guess = actual.predict(t, remove_depth(p), pose)
            if confirmed(t, guess, pending):
                stats["upper"] += int("shoulder" in overlapped(p))
                stats["p5"] += 1
                stats["extra"] += int(r[1] is None)
            pending = (t, guess.angle) if guess else None
        else:
            pending = None

        # Hide five consecutive frames every 19 frames regardless of quality.
        # Withhold all shoulder and elbow XYZ even on frames that cannot be scored.
        if i % 19 >= 5:
            previous = None
            if clear:
                test.observe(t, p)
            continue
        masked = remove_depth(p)
        estimate = test.predict(t, masked, pose)
        ready = confirmed(t, estimate, previous)
        previous = (t, estimate.angle) if estimate else None
        if not clear or not test.last:
            continue
        shoulder, elbow, wrist = (xyz(p.get(k, {})) for k in JOINTS[:3])
        if None in (shoulder, elbow, wrist):
            continue
        truth = flex(shoulder, elbow, wrist)
        if truth is None:
            continue
        stats["masked"] += 1
        _, s0, e0, w0 = test.last
        held_error = abs(flex(s0, e0, w0) - truth)
        stats["all_hold_deg"] += held_error
        stats["all_akc_deg"] += held_error
        if not ready:
            continue
        s1, e1 = (
            tuple(v * old[2] for v in ray(masked[k], intr))
            for k, old in zip(JOINTS, (s0, e0))
        )
        baseline = flex(s1, e1, wrist)
        if baseline is None:
            continue
        stats["all_akc_deg"] += abs(estimate.angle - truth) - held_error
        stats["ray_deg"] += abs(baseline - truth)
        stats["raybad"] += int(abs(baseline - truth) > 20)
        stats["holdbad"] += int(held_error > 20)
        stats["accepted"] += 1
        stats["hold_deg"] += held_error
        stats["pose_deg"] += abs(pose - truth)
        stats["akc_deg"] += abs(estimate.angle - truth)
        stats["hold_mm"] += 1000 * abs(e0[2] - elbow[2])
        stats["akc_mm"] += 1000 * abs(estimate.elbow[2] - elbow[2])
        stats["bad"] += int(abs(estimate.angle - truth) > 20)
    return stats


def recordings(root):
    for p in sorted(root.rglob("*mirror-*.jsonl*")):
        if not p.name.endswith((".jsonl", ".jsonl.gz")):
            continue
        s, *e = read(p)
        if not {1, 2, 3, 4}.issubset(s["joints"]):
            continue
        if s.get("robot_zero"):
            raise ValueError("Relative logs only")
        name = p.name.split("mirror-")[1].split(".")[0]
        (human,) = [
            x
            for x in p.parent.glob("*fingers-" + name + "*.human-arm.jsonl*")
            if x.name.endswith((".jsonl", ".jsonl.gz"))
        ]
        path = human.with_name(human.name.replace(".human-arm.jsonl", ".depth.json"))
        with (gzip.open if path.suffix == ".gz" else open)(path, "rt") as f:
            meta = json.load(f)
        if meta["distortion_model"] != "distortion.inverse_brown_conrady":
            raise ValueError("Unexpected D455 calibration")
        yield name, read(human), s, e, meta["intrinsics"]


def run(root):
    writer = None
    totals = {}
    for name, h, s, e, intr in recordings(root):
        row = dict(run=name, **evaluate(h, s, e, intr))
        if writer is None:
            writer = csv.DictWriter(sys.stdout, fieldnames=list(row))
            writer.writeheader()
        for k, v in row.items():
            if k != "run":
                totals[k] = totals.get(k, 0) + v
        writer.writerow(means(row))
    if writer:
        writer.writerow(means(dict(run="TOTAL", **totals)))


def means(row):
    output = row.copy()
    for key, value in row.items():
        if key.endswith(("_deg", "_mm")):
            count = row["masked" if key.startswith("all_") else "accepted"]
            output[key] = round(value / count, 3) if count else ""
    return output


if __name__ == "__main__":
    run(Path(sys.argv[1]))
