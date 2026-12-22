"""Replay actual overlaps and inject 2-D wrist projection overlaps into visible sequences."""

import csv
import sys
from pathlib import Path
from replay_ab import C, read, replay
from arm_mirror import world_angles


def mask(h, offset, ref):
    out = h.copy()
    indices = set()
    for start in range(30, len(h) - 5, 19):
        if any(
            not ref[i - offset][0] == "LIVE" or not ref[i - offset][3]
            for i in range(start - 3, start + 6)
        ):
            continue
        if any(
            (world_angles(r.get("world_points"), r.get("points")) or {}).get("elbow")
            is None
            for r in h[start - 1 : start + 6]
        ):
            continue
        for i in range(start, start + 5):
            points = h[i]["points"].copy()
            e = points["Right_Elbow"]
            points["Right_Wrist"] = dict(
                points["Right_Wrist"], image_x=e["image_x"], image_y=e["image_y"]
            )
            out[i] = dict(h[i], points=points)
            indices.add(i - offset)
    return out, indices


def trace(h, s, e, enable):
    rows = []

    def save(c, goal, t):
        rows.append(
            (
                c.state,
                c.recovered,
                goal[3],
                c.joint_good.get("elbow") == t,
                c.filters["elbow"].value,
                tuple(goal[m] for m in (1, 2, 4)),
            )
        )

    opts = dict(
        adaptive_shoulder=True,
        soft_return=True,
        depth_guard=True,
        torso_compensation=0.5,
        shoulder_floor=860,
        audit_overlap=True,
        recover_elbow=enable,
    )
    replay(h, s, e, opts, 825, audit=save)
    return rows


def evaluate(h, s, e):
    ref = trace(h, s, e, False)
    real = trace(h, s, e, True)
    if any((a[0], a[3], a[5]) != (b[0], b[3], b[5]) for a, b in zip(ref, real)):
        raise RuntimeError("state, timing or another axis changed")
    holes = [i for i, r in enumerate(real) if r[0] == "LIVE" and not r[3]]
    filled = [i for i in holes if real[i][1] is not None]
    masked, ids = mask(h, len(h) - len(e), ref)
    hold = trace(masked, s, e, False)
    rec = trace(masked, s, e, True)
    valid = [
        i
        for i in sorted(ids)
        if ref[i][3] and all(t[i][0] == "LIVE" for t in (ref, hold, rec))
    ]
    use = [i for i in valid if rec[i][1] is not None]

    def err(tr, ix):
        return round(sum(abs(ref[i][2] - tr[i][2]) / C for i in ix), 3)

    return [
        len(holes),
        len(filled),
        sum(real[i][2] != ref[i][2] for i in filled),
        len(valid),
        len(use),
        err(hold, use),
        err(rec, use),
        err(hold, valid),
        err(rec, valid),
        round(sum(abs(ref[i][4] - rec[i][1]) for i in use), 3),
        round(sum(abs(ref[i][4] - hold[i][4]) for i in use), 3),
    ]


if __name__ == "__main__":
    writer = csv.writer(sys.stdout)
    writer.writerow(
        "run holds estimates changed masked eligible cmd_hold cmd_est all_hold all_est angle_est angle_hold".split()
    )
    for p in sorted(Path(sys.argv[1]).rglob("*mirror-*.jsonl*")):
        if not p.name.endswith((".jsonl", ".jsonl.gz")):
            continue
        s, *e = read(p)
        if not {1, 2, 3, 4}.issubset(s["joints"]):
            continue
        if s.get("robot_zero"):
            raise ValueError("relative logs only")
        run = p.name.split("mirror-")[1].split(".")[0]
        (human,) = [
            x
            for x in p.parent.glob("*fingers-" + run + "*.human-arm.jsonl*")
            if x.name.endswith((".jsonl", ".jsonl.gz"))
        ]
        writer.writerow([run, *evaluate(read(human), s, e)])
