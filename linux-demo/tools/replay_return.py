"""Paired, offline ID 003 command experiment. Never opens a device.

Replay each recording once, then start every policy from the same held goal
at each return. Report both uninterrupted tracking and five camera frames
including brief losses. These are overlapping windows, not independent trials.
"""
import argparse
import json
import math
from pathlib import Path
from statistics import mean

from replay_mirror_hand import companion, controller, read
from arm_mirror import (COUNTS_PER_DEG as C, HOLD_TO_WAIT, RESYNC_SPEED_DEG,
                        STEP_DT_MAX, overlapped)

POLICIES = ("default", "ramp", "guard", "bend_only")


def align(rows, human):
    # Q is processed after camera logging but before sending the frame to mirror.
    if not rows or len(human) - len(rows) not in (0, 1):
        raise ValueError("unpaired frame counts")
    times = [r["t"] for r in rows]
    stamps = [a["timestamp_ms"] / 1000 for a in human[:len(rows)]]
    for seq in (times, stamps):
        if any(not math.isfinite(t) or (i and t <= seq[i-1]) for i, t in enumerate(seq)):
            raise ValueError("invalid recording clock")
    if any(abs((t - times[0]) - (s - stamps[0])) > .08 for t, s in zip(times, stamps)):
        raise ValueError("camera and mirror clocks diverge")
    return human[:len(rows)]


def replay(settings, rows, human):
    if any(settings.get(k) for k in ("robot_zero", "soft_return", "recover_elbow",
                                     "depth_guard", "torso_compensation", "elbow_consensus")):
        raise ValueError("expected standard relative tracking")
    out = []
    c = controller(settings, lambda: t, lambda line: out.append(json.loads(line)))
    c.adaptive_shoulder = settings.get("adaptive_shoulder", False)
    for i, (r, arm) in enumerate(zip(rows, align(rows, human))):
        t = r["t"]
        dt = min(STEP_DT_MAX, t - c.last_send) if c.last_send is not None else 0
        slow = ("elbow" in c.catching_up or
                t - c.joint_good.get("elbow", t) > HOLD_TO_WAIT)
        c.frame(dict(human_arm=arm, depth=dict(color_frame_number=i)), 255, t, t)
        if len(out) != i + 1:
            raise ValueError("missing controller log entry")
        out[-1].update(dt=dt, slow=slow, overlap="elbow" in overlapped(arm.get("points")))
    return out


def windows(rows):
    """A gap must be bracketed by accepted observations. Initial WAIT is excluded."""
    last = None
    for i, row in enumerate(rows):
        if row["verdict"].get("elbow") != "ok":
            continue
        if last is not None and i > last + 1:
            end = i + 1
            while (end < len(rows) and rows[end]["t"] - row["t"] <= 1
                   and rows[end]["verdict"].get("elbow") == "ok"):
                end += 1
            yield last, i, rows[i:end]
        last = i


def speed_cap(policy, age, row, speed):
    if policy == "ramp":
        return min(speed, RESYNC_SPEED_DEG) + max(0, speed - RESYNC_SPEED_DEG) * min(age / .08, 1)
    if policy in ("guard", "bend_only") and age < .35:
        depth = row["depth"].get("elbow")
        if policy == "bend_only":
            if depth is None or row["raw"]["elbow"] - depth > 35:
                return min(speed, RESYNC_SPEED_DEG)
            return speed
        conflict = depth is not None and abs(row["raw"]["elbow"] - depth) > 35
        if age < .08 or conflict:
            return min(speed, RESYNC_SPEED_DEG)
    return speed


def trial(window, start, speed, policy):
    """Reproduce the existing rate limiter with immediate feedback and fixed targets."""
    goal = start
    travel, lag = [], []
    for row in window:
        age = row["t"] - window[0]["t"]
        if row["target"] is not None and row["verdict"].get("elbow") == "ok":
            target = row["target"]["3"]
            # A reversal towards extension should never be slowed by the bend guard.
            cap = speed if policy == "bend_only" and target <= goal else speed_cap(policy, age, row, speed)
            if row["slow"]:
                cap = min(cap, RESYNC_SPEED_DEG)
            limit = max(1, int(cap * C * row["dt"]))
            goal += max(-limit, min(limit, target - goal))
            lag.append(abs(target - goal) / C)
        else:
            lag.append(None)
        if policy == "default" and goal != row["goal"]["3"]:
            raise ValueError(f"baseline mismatch at {row['t']}")
        travel.append(abs(goal - start) / C)
    return dict(first=travel[0], peak=max(travel), peak5=max(travel[:5]) if len(travel) >= 5 else None,
                lag5=lag[4] if len(lag) >= 5 else None,
                caught_ms=next((round(1000 * (r["t"] - window[0]["t"]))
                                for r, err in zip(window, lag) if err is not None and err <= 4), None))


def events(rows, speed):
    for last, i, window in windows(rows):
        gap = rows[last+1:i]
        duration = round(rows[i]["t"] - rows[last]["t"], 4)
        overlap = any(r["overlap"] for r in gap)
        start = rows[i-1]["goal"]["3"]
        base = trial(window, start, speed, "default")
        # Compare the same large corrections, including interrupted recoveries.
        target = rows[i]["target"]
        eligible = ((overlap or duration >= .35) and target is not None
                    and abs(target["3"] - start) >= 12*C)
        bend = rows[i]["raw"]["elbow"] - rows[last]["filtered"]["elbow"] > 35
        depth = rows[i]["depth"].get("elbow")
        suspect = (eligible and bend and target["3"] > start and not rows[i]["slow"] and
                   (depth is None or rows[i]["raw"]["elbow"] - depth > 35))
        # Include a brief second loss, but never bridge a controller restart.
        stop = i
        while stop < len(rows) and rows[stop]["t"] - rows[i]["t"] <= .7 and rows[stop]["state"] == "LIVE":
            stop += 1
        burst = rows[i:stop]
        complete = stop < len(rows) and rows[stop]["t"] - rows[i]["t"] > .7
        result = dict(seconds=round(rows[i]["t"] - rows[0]["t"], 3), gap_s=duration,
                      overlap=overlap, wait=any(r["state"] == "WAIT" for r in gap),
                      outliers_only=all(r["verdict"].get("elbow") == "outlier" for r in gap),
                      frames=len(window), eligible=eligible, suspect=suspect)
        for policy in POLICIES:
            active = suspect if policy == "bend_only" else eligible
            if policy != "default" and not active:
                result[policy] = base
                continue
            values = base if policy == "default" else trial(window, start, speed, policy)
            extended = trial(burst, start, speed, policy)
            values["camera_peak5"] = extended["peak5"]
            values["peak700"] = extended["peak"] if complete else None
            result[policy] = values
        yield result


def stats(group):
    def summarize(values):
        if not values:
            return None
        return dict(n=len(values), mean=round(mean(values), 2),
                    p95=round(sorted(values)[math.ceil(.95 * len(values))-1], 2))

    return {p: {k: summarize([e[p][k] for e in group if e[p][k] is not None])
                for k in ("first", "camera_peak5", "peak700", "peak5", "lag5", "caught_ms")}
            for p in POLICIES}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="+", type=Path)
    parser.add_argument("--events", action="store_true", help="emit per-event JSON lines")
    args = parser.parse_args()
    all_events, seen = [], set()
    for path in args.paths:
        stamp = path.name.split("mirror-")[-1].split(".")[0]
        s, *rows = read(path)
        if s.get("joints") != [1, 2, 3, 4]:
            raise ValueError(f"{stamp}: expected four axes")
        if s["signs"][2] * s["gains"][2] <= 0:
            raise ValueError(f"{stamp}: expected increasing ID 003 for flexion")
        if stamp in seen:
            raise ValueError(f"duplicate run {stamp}")
        seen.add(stamp)
        human = companion(path, f"*fingers-{stamp}*.human-arm.jsonl*")
        trace = replay(s, rows, human)
        for event in events(trace, s["speed_deg"]):
            event["run"] = stamp
            all_events.append(event)
            if args.events:
                print(json.dumps(event))
    if not args.events:
        eligible = [e for e in all_events if e["eligible"]]
        print(json.dumps(dict(runs=len(seen), returns=len(all_events),
                              outliers_only=sum(e["outliers_only"] for e in all_events),
                              overlap=sum(e["overlap"] for e in all_events),
                              long_gap=sum(e["gap_s"] >= .35 for e in all_events),
                              eligible=len(eligible), comparison=stats(eligible),
                              suspect=stats([e for e in eligible if e["suspect"]])), indent=2))


if __name__ == "__main__":
    main()
