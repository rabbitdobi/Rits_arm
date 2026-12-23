"""Joint travel limits that protect the cables, measured on the arm with torque off.

The motors' own limits are 0..4095 and mirroring allowed +-120 degrees from wherever the arm was
locked, so nothing kept a cable from being pulled. The limits here are absolute encoder
positions: they hold whatever the start pose is. Measure again after moving a cable, a horn or
the hand. Only the base needs a measurement (team decision 2026-12-23); the other joints are
limited only if somebody measures them too.
"""
import json
from datetime import datetime
from pathlib import Path

import arm_side
from xm430_arm_demo import JOINTS, DemoError

PATH = Path(__file__).resolve().parent / "calibration" / "cable_limits.json"
COUNTS_PER_DEG = 4096 / 360
MARGIN_DEG = 5.0          # stay this far inside both measured ends (overshoot, sag)
REQUIRED = (1,)           # joints ./demo.sh cable-limits measures unless told otherwise
MIN_SPAN_DEG = 15.0       # a smaller measured travel is a slip of the hand
UNMEASURED_RANGE_DEG = 45.0  # each way from the start, for a required joint not measured yet
RANGE_DEG = 120.0         # each way from the start, for every other joint


def load(path=None):
    """{motor: (low, high)} with the margin already applied; {} when never measured on this side."""
    path = path or arm_side.own(PATH)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
    except (OSError, ValueError) as exc:
        raise DemoError(f"{path} is unreadable ({exc}); delete it and run ./demo.sh cable-limits again") from exc
    try:
        if data["version"] != 1:
            raise ValueError("unknown version")
        out = {int(m): (int(v[0]), int(v[1])) for m, v in data["limits"].items()}
        if not set(out) <= set(JOINTS) or any(not 0 <= a < b <= 4095 for a, b in out.values()):
            raise ValueError("limits out of range")
    except (KeyError, TypeError, ValueError, IndexError, AttributeError) as exc:
        raise DemoError(f"{path} is not valid ({exc}); delete it and run ./demo.sh cable-limits again") from exc
    return out


def tighten(limits, cable):
    """Motor limits narrowed by the cable limits (never widened)."""
    out = {m: (max(low, cable[m][0]), min(high, cable[m][1])) if m in cable else (low, high)
           for m, (low, high) in limits.items()}
    if any(low >= high for low, high in out.values()):
        raise DemoError("Cable limits do not fit the motor limits: run ./demo.sh cable-limits again")
    return out


def default_ranges(cable):
    return tuple(UNMEASURED_RANGE_DEG if m in REQUIRED and m not in cable else RANGE_DEG for m in JOINTS)


def fallback(limits, cable, start, ranges):
    """Limits with every unmeasured joint kept within its range around the start pose."""
    out = dict(limits)
    for m, reach in zip(JOINTS, ranges):
        if m not in cable:
            counts = int(reach * COUNTS_PER_DEG)
            out[m] = max(limits[m][0], start[m] - counts), min(limits[m][1], start[m] + counts)
    return out


def check_start(pose, limits, cable, inside=0):
    for m in cable:
        low, high = limits[m][0] + inside, limits[m][1] - inside
        if not low <= pose[m] <= high:
            way = "up" if pose[m] < low else "down"
            raise DemoError(f"ID {m:03} {JOINTS[m]} starts at {pose[m]}, outside its cable limits {low}..{high}: "
                            f"turn it so the number goes {way}, then start again. Mirror cancelled.")


def measure(bus, limits, joints, path=None, ask=input):
    """Read both safe ends of each joint, moved by hand. Joints not measured keep their old limits."""
    path = path or arm_side.own(PATH)
    try:
        saved = load(path)
    except DemoError:
        if set(joints) != set(JOINTS):
            raise  # the other joints' limits would be lost
        saved = {}
    print("Cable limits, with torque off. For each joint, turn it by hand to the last position where\n"
          "EVERY cable still has slack (stop before it pulls), first one way, then the other.\n"
          "Put the other joints where the cable is tightest: slack in a folded arm can be gone in a\n"
          f"stretched one. {MARGIN_DEG:g} deg is kept free at both ends. Support the arm all the time.")
    for m in joints:
        ends, poses = [], []
        for side in ("one way", "the other way"):
            ask(f"ID {m:03} {JOINTS[m]}: turn it {side}, hold it there, press Enter (Ctrl+C cancels): ")
            poses.append(bus.capture(limits, tolerance=25, joints=(m,)))
            ends.append(poses[-1][m])
            print(f"  read {ends[-1]}")
        moved = [j for j in JOINTS if j != m and abs(poses[0][j] - poses[1][j]) > 20 * COUNTS_PER_DEG]
        if moved:
            print("  NOTE: " + ", ".join(f"ID {j:03}" for j in moved) + " also moved more than 20 deg between "
                  "the two ends. If that changed the cable's slack, press Ctrl+C and measure again")
        span = (max(ends) - min(ends)) / COUNTS_PER_DEG
        if span < MIN_SPAN_DEG:
            raise DemoError(f"ID {m:03}: only {span:.0f} deg between the two ends. Nothing saved; start again")
        # The count jumps between 4095 and 0; the allowed side would be the wrong one.
        ask(f"  {span:.0f} deg of travel. Turn it to the middle of that travel, press Enter: ")
        last = bus.capture(limits, tolerance=25, joints=(m,))
        here = last[m]
        if not min(ends) < here < max(ends):
            raise DemoError(f"ID {m:03}: the middle reads {here}, not between {min(ends)} and {max(ends)}: its "
                            "travel crosses the motor's 0/4095 mark. Nothing saved")
        margin = round(MARGIN_DEG * COUNTS_PER_DEG)
        saved[m] = (min(ends) + margin, max(ends) - margin)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = dict(version=1, measured=datetime.now().isoformat(timespec="seconds"), margin_deg=MARGIN_DEG,
                limits={str(m): list(v) for m, v in sorted(saved.items())})
    part = path.with_suffix(".part")
    part.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    part.replace(path)
    print(f"Saved {path}:")
    for m, (low, high) in sorted(saved.items()):
        print(f"  ID {m:03} {JOINTS[m]}: {low}..{high} ({(high - low) / COUNTS_PER_DEG:.0f} deg)")
    for j in JOINTS:
        if not limits[j][0] <= last[j] <= limits[j][1]:
            print(f"NOTE: ID {j:03} {JOINTS[j]} reads {last[j]}, past its 0/4095 mark. The measurement is fine, "
                  "but bend it back before mirroring (check the number with ./demo.sh check)")
    return saved
