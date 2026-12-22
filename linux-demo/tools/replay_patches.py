"""Score masked real Z16 patches from recorded .depth-samples or human-arm JSONL."""

import sys, json, gzip
from pathlib import Path
from collections import Counter
import numpy as np

sys.path.insert(
    0, str(Path(__file__).resolve().parents[1] / "mediapipe" / "VincentMediapipe")
)
from depth_patch import patches, decode, center_depth


def samples(root):
    for path in sorted(root.glob("*.depth-samples/*.json")):
        saved = json.loads(path.read_text())
        if not saved.get("human_arm"):
            continue
        points = saved["human_arm"]["points"]
        with np.load(path.with_suffix(".npz")) as data:
            yield points, float(data["meters_per_unit"]), list(
                patches(data["depth_z16"], points)
            )
    for path in sorted(root.glob("*.human-arm.jsonl*")):
        if not path.name.endswith((".jsonl", ".jsonl.gz")):
            continue
        with (gzip.open if path.suffix == ".gz" else open)(path, "rt") as f:
            for line in f:
                row = json.loads(line)
                record = row.get("right_depth_patch")
                if record:
                    yield row["points"], record["meters_per_unit"], list(decode(record))


def run(root):
    counts = Counter()
    errors = {1: [], 3: []}
    for points, scale, items in samples(root):
        counts["frames"] += 1
        for k, patch in items:
            p = points[k]
            if not p.get("valid"):
                if p.get("reason") in ("center_hole", "sparse_depth", "depth_edge"):
                    counts["invalid"] += 1
                    if center_depth(patch, scale):
                        counts[k + "_candidate"] += 1
                continue
            counts["references"] += 1
            for hole in errors:
                masked = patch.copy()
                masked[8 - hole : 9 + hole, 8 - hole : 9 + hole] = 0
                result = center_depth(masked, scale, hole)
                if result:
                    errors[hole].append(abs(np.array(result) - p["Z_m"]) * 1000)
    if not counts:
        raise ValueError("No raw samples or right_depth_patch records")
    print(dict(counts))
    for r, values in errors.items():
        print("hole width", 2 * r + 1, "accepted", len(values))
        if values:
            print(
                "plane/median MAE mm",
                np.mean(values, axis=0),
                "p95",
                np.percentile(values, 95, axis=0),
                "over 20 mm",
                np.sum(np.array(values) > 20, axis=0),
            )


if __name__ == "__main__":
    run(Path(sys.argv[1]))
