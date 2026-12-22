"""Per-joint summary of one or more mirror-*.jsonl(.gz) bench logs.

    python3 tools/mirror_run_summary.py runs/2026-12-18_*/*/*mirror-*.jsonl.gz

For each joint, over LIVE frames: operator change from the first LIVE pose (p5/median/p95),
robot goal change, correlation of the two, share of frames on the low/high limit (the
shoulder's low limit is the board line or the 15 deg cap, whichever the log's settings
used), and share of frames where the motor lags its goal by more than 5 deg. These are
the numbers in the 2026-12-18 handover.
"""
import gzip
import json
import statistics
import sys
from collections import Counter

C = 4096 / 360
NAMES = ("base", "shoulder", "elbow", "wrist")


def load(path):
    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "rt") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    return rows[0], rows[1:]


def pct(values, p):
    s = sorted(values)
    return s[min(len(s) - 1, int(p * len(s)))]


def summary(path):
    st, rows = load(path)
    live = [r for r in rows if r["state"] == "LIVE" and r.get("present")]
    print(f"== {path}")
    print(f"   {rows[-1]['t'] - rows[0]['t']:.0f} s, LIVE {len(live)}/{len(rows)} frames, "
          f"range {st['range_deg']}, speed {st['speed_deg']}, start {st['start_goal']}")
    if "tracking" in rows[0]:
        print("   tracking", dict(Counter(r["tracking"] for r in rows)))
    print(f"   frames with a new arm target: {sum(r.get('target') is not None for r in rows)}/{len(rows)}")
    fault = next((r for r in rows if r.get("fault")), None)
    if fault:
        print(f"   STOPPED at {fault['t'] - rows[0]['t']:.2f}s: {fault['fault']}")
    shoulder = [r["telemetry"]["2"] for r in rows if (r.get("telemetry") or {}).get("2")]
    if shoulder:
        print(f"   ID 002 ({len(shoulder)} samples): peak |current| "
              f"{max(abs(x['current_ma']) for x in shoulder):.1f} mA, "
              f"min voltage {min(x['voltage_v'] for x in shoulder):.1f} V, "
              f"max temperature {max(x['temperature_c'] for x in shoulder)} C")
    if not live:
        return
    start = {k: int(v) for k, v in st["start_goal"].items()}
    board = st.get("shoulder_board")
    down = st.get("shoulder_down_deg") or 0
    for i, n in enumerate(NAMES):
        j = str(i + 1)
        reach = st["range_deg"][i] * C
        low, high = start[j] - reach, start[j] + reach
        if j == "2":
            if board:
                low = max(low, min(board, start[j]))
            if down:
                low = max(low, start[j] - down * C)
        seen = [r for r in live if r["filtered"].get(n) is not None]
        if not seen:
            print(f"   {n:8s} never seen")
            continue
        h0 = seen[0]["filtered"][n]
        human = [r["filtered"][n] - h0 for r in seen]
        robot = [(r["goal"][j] - start[j]) / C for r in seen]
        corr = (statistics.correlation(human, robot)
                if len(set(human)) > 1 and len(set(robot)) > 1 else float("nan"))
        goals = [r["goal"][j] for r in live]
        lag = [abs(r["present"][j] - r["goal"][j]) / C for r in live]
        print(f"   {n:8s} operator {pct(human, .05):+5.0f}/{statistics.median(human):+5.0f}/"
              f"{pct(human, .95):+5.0f} deg | robot {min(robot):+6.1f}..{max(robot):+6.1f} | "
              f"corr {corr:.2f} | at limit low {100 * sum(g <= low + 3 for g in goals) / len(goals):3.0f}% "
              f"high {100 * sum(g >= high - 3 for g in goals) / len(goals):3.0f}% | "
              f"lag>5deg {100 * sum(x > 5 for x in lag) / len(lag):3.0f}%")


if __name__ == "__main__":
    for p in sys.argv[1:]:
        summary(p)
