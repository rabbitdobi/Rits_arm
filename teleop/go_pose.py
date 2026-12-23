"""Move the arm by itself, slowly, to the saved start pose, one joint at a time.

Joints that lift the hand go first (fold the elbow, raise the shoulder), then the ones that lower
it, then the wrist, and the base last, when the arm is clear of the table. Enter stops it.
"""
import json
import time
from itertools import permutations
from pathlib import Path

import arm_side
from arm_model import NOT_MEASURED, ArmModel
from arm_mirror import LIFT_STRAIN_MA, LIFT_STRAIN_S, SHOULDER_BOARD_COUNTS, STALL_LIGHT_COUNTS
from cable_limits import REQUIRED
from lock_pose import typed
from xm430_arm_demo import (GOAL_POSITION, JOINTS, PROFILE_ACCELERATION, PROFILE_VELOCITY, TORQUE_ENABLE,
                            DemoError)

PATH = Path(__file__).resolve().parent / "calibration" / "start_pose.json"
# Bench 2026-12-23 15:20: forearm and hand up, shoulder load only 167 mA.
DEFAULT = {1: 1953, 2: 1156, 3: 1642, 4: 449}
SPEED = 12 * 4096 / 360    # counts per second (12 deg/s)
TICK_S = 0.05
GAP = {2: 100}             # counts a moving joint may trail its goal; the shoulder carries the arm
GAP_OTHER = 70
MAX_MA = 1300
STUCK_S = 0.5
LOWEST_SHOULDER = SHOULDER_BOARD_COUNTS + 50   # a start pose must be clear of the table
THERE = 45                 # counts: closer than this to the target, nothing has to move
LONGEST = 1700             # counts, 150 deg: a longer way is the wrong way round and winds up the cables
ARRIVED = 60               # counts; the shoulder rests a little below its goal


def load(path=None):
    side = "under" if path else arm_side.current()
    path = path or arm_side.own(PATH)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        pose = {int(m): int(v) for m, v in data["pose"].items()}
    except FileNotFoundError:
        if side == "over":
            raise DemoError("No start pose for this side yet: calibrate first (c in the menu, or ./demo.sh calibrate)")
        return dict(DEFAULT)
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        raise DemoError(f"{path} is not valid ({exc}); delete it to use the built-in start pose") from exc
    if set(pose) != set(JOINTS) or any(not 0 <= v <= 4095 for v in pose.values()):
        raise DemoError(f"{path} is not valid; delete it to use the built-in start pose")
    return pose


def refuse(target, limits, now=None, cable=None):
    """Raise DemoError if the arm must not go to `target` (or not from `now`)."""
    for m, v in target.items():
        if not limits[m][0] <= v <= limits[m][1]:
            raise DemoError(f"Start pose: ID {m:03} {v} is outside the motor's {limits[m][0]}..{limits[m][1]}")
    if target[2] < LOWEST_SHOULDER:
        raise DemoError(f"Start pose: shoulder {target[2]} is too close to the table, {LOWEST_SHOULDER} or more needed")
    if now and arm_side.wrong_way(now[2]):
        raise DemoError(f"ID 002 shoulder is at {now[2]}: {arm_side.WRONG_WAY}")
    for m, v in target.items() if now else ():
        if abs(v - now[m]) > LONGEST:
            raise DemoError(f"ID {m:03} {JOINTS[m]} would turn {abs(v - now[m]) * 360 // 4096} deg (from {now[m]} to {v}) "
                            "and pull its cables: bring it closer by hand first. If it already looks right, its "
                            "count is a turn off: reboot the motors")
    for m in REQUIRED if now else ():
        if m in (cable or {}) and not cable[m][0] <= now[m] <= cable[m][1]:
            raise DemoError(f"ID {m:03} {JOINTS[m]} is at {now[m]}, outside its cable limits {cable[m][0]}..{cable[m][1]}: "
                            "turn it back by hand first, then start again")


def route(now, target, model):
    """Joint order (base last) whose whole way is clear by the model; DemoError if there is none.

    The arm may lie on the table at the start: then it must not get lower, only out of it.
    """
    broken = model.blocked(target)
    if broken:
        raise DemoError(f"Start pose breaks the arm model's limits ({', '.join(broken)}): {model.describe(target)}. "
                        "Set another one (4 in the menu)")
    first = order(now, target, over=True)[:3]
    for way in sorted(permutations((2, 3, 4)), key=lambda w: sum(a != b for a, b in zip(w, first))):
        pose, lowest = dict(now), min(model.height(now), model.clear)
        clear = True
        for m in way:
            start = pose[m]
            for k in range(1, 21):
                pose[m] = start + round((target[m] - start) * k / 20)
                room = model.margins(pose)
                clear = clear and model.height(pose) >= lowest - 0.005 and (
                    room["base"] >= min(0.0, model.margins(now)["base"]) - 0.005)
        if clear:
            return list(way) + [1]
    raise DemoError("No clear way to the start pose from here (the arm would touch the table or its base). "
                    "Raise it a little by hand, then start again")


def order(now, target, over=False):
    up = {m: target[m] > now[m] for m in JOINTS}
    if over:    # the elbow folds down: raise the shoulder before it, lower the shoulder after it
        return ([2, 3] if up[2] else [3, 2]) + [4, 1]
    return [m for m in (3, 2) if up[m]] + [m for m in (3, 2) if not up[m]] + [4, 1]


def move(bus, start, target, key=typed, clock=time.monotonic, way=None):
    """From the locked pose `start` to `target`. Returns the final goals; the motors stay locked.

    Anything unexpected stops the arm where it is, still locked, and raises DemoError.
    """
    goal = dict(start)
    for m in JOINTS:
        bus.write(m, PROFILE_VELOCITY, 12, 4)      # 16.5 deg/s: also bounds a lost write
        bus.write(m, PROFILE_ACCELERATION, 5, 4)
    present, strain = dict(start), None
    try:
        for m in way or order(start, target):
            print(f"  ID {m:03} {JOINTS[m]}: {goal[m]} -> {target[m]}", flush=True)
            before, stuck, arrived = clock(), None, None
            while True:
                if key(TICK_S) is not None:
                    raise DemoError("Stopped by Enter")
                now = clock()
                dt, before = min(0.15, now - before), now
                present = bus.fast_positions()
                load = abs(((bus.telemetry or {}).get(2) or {}).get("current_ma") or 0.0)
                strain = None if load < LIFT_STRAIN_MA else now if strain is None else strain
                if strain is not None and now - strain >= LIFT_STRAIN_S:
                    raise DemoError(f"The shoulder carries too much ({load:.0f} mA for {LIFT_STRAIN_S:.0f} s)")
                ma = abs(((bus.telemetry or {}).get(m) or {}).get("current_ma") or 0.0)
                gap = abs(goal[m] - present[m])
                if gap > GAP.get(m, GAP_OTHER) or ma > MAX_MA:
                    stuck = now if stuck is None else stuck
                    if now - stuck >= STUCK_S:
                        raise DemoError(f"ID {m:03} {JOINTS[m]} does not follow (at {present[m]}, goal {goal[m]}, "
                                        f"{ma:.0f} mA): something is in the way or it is too heavy")
                    continue                       # do not push further ahead
                stuck = None
                if goal[m] != target[m]:
                    step = max(1, int(SPEED * dt))
                    goal[m] += max(-step, min(step, target[m] - goal[m]))
                    bus.send_pose(goal)
                elif gap <= ARRIVED:
                    break
                else:
                    arrived = now if arrived is None else arrived
                    if now - arrived > 2:
                        raise DemoError(f"ID {m:03} {JOINTS[m]} stops at {present[m]} instead of {target[m]}")
                    bus.send_pose(goal)            # writes are not acknowledged
        bus.send_pose(goal)
        bus.verify_hold(goal)
        return goal
    except BaseException as exc:
        held = hold_here(bus, goal, present)
        if isinstance(exc, DemoError):
            raise DemoError(f"{exc}. " + (
                "The arm is held where it is: support it, then ./demo.sh release" if held else
                "THE STOP IS NOT CONFIRMED: support the arm and cut its power")) from exc
        if not held:
            print("THE STOP IS NOT CONFIRMED: support the arm and cut its power")
        raise


def holding(goal, present):
    """Goals that keep every joint where it is. The shoulder keeps a normal push, or it would drop."""
    hold = {m: goal[m] if abs(goal[m] - present[m]) <= STALL_LIGHT_COUNTS else present[m] for m in goal}
    if goal[2] > present[2]:
        hold[2] = min(goal[2], present[2] + STALL_LIGHT_COUNTS)
    return hold


def locked(bus):
    """True if all four motors are locked, False if all are loose; a mixture is an error."""
    on = [bool(bus.read(m, TORQUE_ENABLE)) for m in JOINTS]
    if any(on) and not all(on):
        raise DemoError("Only some motors are locked. Support the arm, run ./demo.sh release, then start again")
    return all(on)


def hold_here(bus, goal, present):
    """Command every motor to stay where it is and read it back. True if confirmed."""
    for _ in range(3):
        try:
            present = bus.fast_positions()
        except Exception:  # noqa: BLE001 - still send the stop with the last reading
            pass
        hold = holding(goal, present)
        try:
            bus.send_pose(hold)
            bus.verify_hold(hold)
            return True
        except Exception:  # noqa: BLE001 - try again, then report it
            continue
    return False


def go(bus, limits, target, cable=None, key=typed, ask=input, clock=time.monotonic):
    """Move the arm to `target` from where it lies or is locked. Returns the goals; motors stay locked."""
    now, held = bus.positions(), locked(bus)
    if getattr(bus, "over", False) and not set(REQUIRED) <= set(cable or {}):
        raise DemoError("The base range is not measured for this side yet: calibrate first")
    model = ArmModel.load() if getattr(bus, "over", False) else None
    if model and not model.measured:
        raise DemoError(f"Not started: {NOT_MEASURED}")
    if model:
        route(now, target, model)
    refuse(target, limits, now, cable)
    if held:
        bus.torque_may_be_on = True
        goals = {m: bus.read(m, GOAL_POSITION, 4) for m in JOINTS}
        if all(abs(goals[m] - target[m]) <= THERE and abs(now[m] - target[m]) <= ARRIVED for m in JOINTS):
            print("  already in the start pose, motors locked")
            return goals
    print("\nThe arm now moves BY ITSELF to the start pose: "
          + ", ".join(f"{m:03} {target[m]}" for m in JOINTS) + ".\n"
          "It folds up first and turns last. Clear the space around it and above it (laptop, bottles,\n"
          "cables), hands off, power cutoff ready.")
    ask("Press Enter to start; Enter again stops it at once (Ctrl+C cancels): ")
    pose = bus.positions()
    refuse(target, limits, pose, cable)
    if held:
        start = holding({m: bus.read(m, GOAL_POSITION, 4) for m in JOINTS}, pose)
        bus.send_pose(start)
    else:
        start = bus.enable(pose, limits, tolerance=25)
    goal = move(bus, start, target, key, clock, route(start, target, model) if model else None)
    print("  start pose reached, motors locked")
    return goal
