"""Audit observed gaps and three-frame right elbow masks with no device access."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
from statistics import median

from elbow_geometry import ElbowGeometry, measured
from replay_ab import read
from arm_mirror import overlapped
from elbow_presence import JOINTS, PresenceAudit, angle


def audit(rows, phase=0, *, count_natural=True, weak_comparison=None):
    real, masked = ElbowGeometry(), ElbowGeometry()
    previous = PresenceAudit() if weak_comparison is not None else None
    natural, outcomes, pairs = {}, Counter(), []
    for i, arm in enumerate(rows):
        pts, t = arm["points"], arm["timestamp_ms"]
        s, e, w = measured(pts)
        overlap = "elbow" in overlapped(pts)
        if count_natural:
            actual = real.update(t, pts)
            if previous is not None:
                old = previous.update(arm) or {}
                if not overlap and pts[JOINTS[1]].get("image_issue") == "low_presence":
                    prior = old.get("reason") == "candidate"
                    current = actual["reason"] == "candidate"
                    label = ("both" if prior else "geometry_only") if current else (
                        "presence_only" if prior else "neither")
                    weak_comparison[label] += 1
        if count_natural and (overlap or not e):
            label = "overlap" if overlap else pts[JOINTS[1]].get("image_issue", "unknown")
            if label == "ok":
                label = "depth"
            natural.setdefault(label, Counter())[actual["reason"]] += 1
        if (i - phase) % 10 >= 3:
            masked.update(t, pts)
            continue
        # Hide the full three-frame block, even when one frame is unscorable.
        # Supply no elbow image coordinates, world pose or stabilizer output.
        result = masked.update(t, {JOINTS[0]: pts[JOINTS[0]], JOINTS[2]: pts[JOINTS[2]]})
        ref = angle((s, e, w)) if s and e and w and not overlap else None
        if ref is None:
            continue
        outcomes[result["reason"]] += 1
        if result["reason"] == "candidate":
            # Reference-only stratum. It is never passed to either estimator.
            axial = abs(w[2] - e[2]) >= .8 * math.dist(w, e)
            pairs.append(dict(axial=axial, hold_mm=1000 * math.dist(e, result["anchor_xyz"]),
                              geometry_mm=1000 * math.dist(e, result["xyz_m"]),
                              hold_deg=abs(ref - result["anchor_deg"]),
                              rigid_deg=abs(ref - result["rigid_deg"]),
                              geometry_deg=abs(ref - result["degrees"])))
    return natural, outcomes, pairs


def summarize(pairs):
    if not pairs:
        return {}
    result = {}
    for key in ("hold_mm", "geometry_mm", "hold_deg", "rigid_deg", "geometry_deg"):
        values = sorted(p[key] for p in pairs)
        result[key] = dict(median=round(median(values), 2),
                           p90=round(values[math.ceil(.9 * len(values)) - 1], 2))
        if key.endswith("_deg"):
            result[key]["over15"] = sum(v > 15 for v in values)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("logs", type=Path, nargs="+")
    options = parser.add_mutually_exclusive_group()
    options.add_argument("--phase", type=int, default=0, choices=range(10))
    options.add_argument("--all-phases", action="store_true", help="repeat on the same recordings")
    args = parser.parse_args()
    natural, outcomes, pairs, seen = {}, Counter(), [], set()
    weak = Counter()
    shifts = [[] for _ in range(9)] if args.all_phases else []
    for path in args.logs:
        name = path.name.split("fingers-")[-1].split(".human-arm")[0]
        if name in seen:
            raise ValueError(f"duplicate recording: {name}")
        seen.add(name)
        rows = read(path)
        real, counts, errors = audit(rows, args.phase, weak_comparison=weak)
        for i, shift in enumerate(shifts, start=1):
            shift.extend(audit(rows, i, count_natural=False)[2])
        for label, reasons in real.items():
            natural.setdefault(label, Counter()).update(reasons)
        outcomes.update(counts)
        pairs.extend(errors)
    axial = [p for p in pairs if p["axial"]]
    report = dict(runs=len(seen), phase=args.phase, natural=natural, weak_candidates=weak,
                  masked=sum(outcomes.values()), outcomes=outcomes, paired=summarize(pairs),
                  axial=dict(n=len(axial), paired=summarize(axial)))
    if shifts:
        report["phases"] = [dict(phase=i, n=len(p), paired=summarize(p))
                            for i, p in enumerate([pairs] + shifts)]
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
