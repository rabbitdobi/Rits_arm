"""Classify unfilled P7 overlaps by missing observations and anchor age."""

import sys
from collections import Counter
from pathlib import Path
from replay_continuity import frames, recordings, evaluate, JOINTS, xyz
from arm_continuity import AdaptiveContinuity


def run(root):
    total = Counter()
    for name, h, s, e, intr in recordings(root):
        counts = Counter()

        def hold(points, pose, last, t):
            counts["held"] += 1
            bad = [k for k in JOINTS[:3] if not xyz(points.get(k))]
            if bad:
                counts["missing_xyz"] += 1
            holes = [
                k
                for k in bad
                if (points.get(k) or {}).get("reason")
                in ("center_hole", "sparse_depth", "depth_edge")
            ]
            if holes:
                counts["local_depth_issue"] += 1
            if JOINTS[2] in holes:
                counts["wrist_depth_issue"] += 1
            if not last or t - last[0] > 0.35:
                counts["no_recent_anchor"] += 1
            elif (
                pose is not None
                and JOINTS[2] in holes
                and all((points.get(k) or {}).get("visible") for k in JOINTS[:2])
            ):
                counts["wrist_recheck"] += 1
            if pose is None:
                counts["no_pose"] += 1

        evaluate(list(frames(h, s, e)), intr, False, AdaptiveContinuity, on_hold=hold)
        print(name, dict(counts))
        total.update(counts)
    print("TOTAL", dict(total))


if __name__ == "__main__":
    run(Path(sys.argv[1]))
