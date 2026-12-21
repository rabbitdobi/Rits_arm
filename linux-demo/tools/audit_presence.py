"""Audit weak elbow frames and hide real measurements for a paired comparison.

Usage: python3 tools/audit_presence.py path/to/*.human-arm.jsonl.gz
Reference = withheld raw D455 elbow angle, not ground truth.
"""
from collections import Counter
import json
from pathlib import Path
from statistics import median
import sys

from replay_ab import read
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "mediapipe" / "VincentMediapipe"))
from elbow_presence import PresenceAudit, JOINTS, angle, xyz


def hide(arm):
    points = arm["points"]
    elbow = dict(points["Right_Elbow"], visible=False, valid=False, image_issue="low_presence",
                 presence=.5, X_m=None, Y_m=None, Z_m=None, image_x=None, image_y=None)
    return dict(arm, points=dict(points, Right_Elbow=elbow))


def metrics(pairs):
    if not pairs:
        return dict(n=0)
    def stats(values):
        return dict(median=round(median(values), 2), p90=round(sorted(values)[int(.9*len(values))], 2),
                    over15=sum(x > 15 for x in values))
    base, proposed = zip(*pairs)
    return dict(n=len(pairs), hold=stats(base), candidate=stats(proposed))


def audit(rows, phase=0):
    real, masked = PresenceAudit(), PresenceAudit()
    reasons, errors, returns, samples = Counter(), [], [], []
    pending = None
    eligible = 0
    for i, arm in enumerate(rows):
        result = real.update(arm)
        if result:
            reasons[result["reason"]] += 1
        points = arm["points"]
        chain = [xyz(points[k]) for k in JOINTS]
        truth = angle(chain) if all(chain) else None
        if pending and truth is not None and arm["timestamp_ms"] - pending[0] <= 150:
            returns.append((abs(truth - pending[1]), abs(truth - pending[2])))
        pending = None
        if result and result["reason"] == "candidate":
            pending = arm["timestamp_ms"], result["anchor_deg"], result["degrees"]
            measured = xyz(arm.get("weak_elbow_depth", {}))
            if measured:
                check = angle((chain[0], measured, chain[2]))
                if check is not None:
                    samples.append((abs(check - result["anchor_deg"]), abs(check - result["degrees"])))
        # Regular 3-frame masks, with the intervening measurements untouched.
        if (i - phase) % 10 < 3 and truth is not None and points["Right_Elbow"]["image_issue"] == "ok":
            eligible += 1
            test = masked.update(hide(arm))
            if test["reason"] == "candidate":
                errors.append((abs(truth - test["anchor_deg"]), abs(truth - test["degrees"])))
        else:
            masked.update(arm)
    return dict(weak_frames=sum(reasons.values()), outcomes=reasons, masked_frames=eligible,
                masked_errors_deg=metrics(errors), immediate_return_steps_deg=metrics(returns),
                weak_depth_disagreement_deg=metrics(samples))


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("logs", nargs="+", type=Path)
    parser.add_argument("--all-phases", action="store_true", help="Shift the same three-frame mask ten ways")
    args = parser.parse_args()
    for path in args.logs:
        rows = read(path)
        report = audit(rows)
        if args.all_phases:
            phases = [report] + [audit(rows, i) for i in range(1, 10)]
            report["mask_phases"] = [dict(eligible=p["masked_frames"], **p["masked_errors_deg"])
                                     for p in phases]
        print(json.dumps(dict(log=path.name, **report)))
