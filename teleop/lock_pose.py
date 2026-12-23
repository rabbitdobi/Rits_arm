"""Set the arm's pose one joint at a time: turn a joint by hand, Enter locks it, go on to the next.

With all four locked the arm holds itself, so the hands are free, e.g. for a photo. Nothing
moves by itself, with one exception: a shoulder that carries too much for too long gives way in
3 deg steps, because its own overload trip would drop the arm.
"""
import json
import math
import os
import select
import sys
import time
from datetime import datetime
from pathlib import Path

import arm_model
import arm_side
import cable_limits
from arm_mirror import (EFFORT_S, SHOULDER_BOARD_COUNTS, STALL_LIGHT_COUNTS, TIRED_MA, TIRED_STRAIN_MA)
from xm430_arm_demo import (GOAL_POSITION, JOINTS, PROFILE_ACCELERATION, PROFILE_VELOCITY, STATUS_RETURN_LEVEL,
                            TORQUE_ENABLE, DemoError)

MIRROR_FIXED, MIRROR_FOLLOW = 12, 13    # exit codes: the menu goes on to mirroring, the arm stays locked
PATH = Path(__file__).resolve().parent / "calibration" / "locked_pose.json"
HINTS = {1: "", 2: "about 1100-1200", 3: "about 1600-1700", 4: "about 400-500"}
SLIP = 25          # counts a joint may move while it is being locked, about 2 deg
POLL_S = 0.2
EASE_S = 1.0


def typed(timeout):
    """A line typed within `timeout` seconds, or None. Raises EOFError when the input is closed."""
    if not select.select([sys.stdin], [], [], timeout)[0]:
        return None
    line = sys.stdin.readline()
    if not line:
        raise EOFError("input closed")
    return line.strip().lower()


class PoseLock:
    def __init__(self, bus, limits, cable=None, clock=time.monotonic):
        self.bus, self.limits, self.cable, self.clock = bus, limits, cable or {}, clock
        self.goals = {}            # locked motors, in the order they were locked
        self.effort, self.last, self.eased = 0.0, None, None
        self.tired = False

    def problem(self, m, value):
        """Why this joint cannot be locked here, or None."""
        low, high = self.limits[m]
        if not low <= value <= high:
            return (f"reads {value}, past its 0/4095 mark: turn it back until the number is between {low} and "
                    f"{high}. If it cannot get there, press Ctrl+C and run ./demo.sh reboot-motors")
        return None

    def advice(self, m, value):
        """What would stop mirroring from this pose, or None."""
        if m in self.cable:
            low, high = self.cable[m][0] + SLIP, self.cable[m][1] - SLIP
            if not low <= value <= high:
                return f"mirror needs {low}..{high}"
        if m == 2 and value < SHOULDER_BOARD_COUNTS:
            return f"mirror needs {SHOULDER_BOARD_COUNTS} or more"
        return None

    def hint(self, m):
        if m in self.cable and m == 1:
            return f"about {sum(self.cable[m]) // 2}"
        return "as it should start" if getattr(self.bus, "over", False) else HINTS[m]

    def lock(self, m):
        """Hold motor m where it is now. Returns its position."""
        bus = self.bus
        bus.check_hardware(m)
        if bus.read(m, STATUS_RETURN_LEVEL) != 2:
            raise DemoError(f"ID {m:03}: status return level must acknowledge writes")
        here = bus.positions()[m]
        why = self.problem(m, here)
        if why:
            raise ValueError(why)
        bus.write(m, PROFILE_VELOCITY, 6, 4)
        bus.write(m, PROFILE_ACCELERATION, 1, 4)
        bus.write(m, GOAL_POSITION, here, 4)
        bus.torque_may_be_on = True
        bus.write(m, TORQUE_ENABLE, 1)
        goal, now = bus.read(m, GOAL_POSITION, 4), bus.positions()[m]
        if abs(goal - now) > SLIP:
            bus.write(m, TORQUE_ENABLE, 0)
            raise ValueError("moved while it was being locked: hold it still and press Enter again")
        self.goals[m] = goal
        return now

    def unlock_last(self):
        m = next(reversed(self.goals))
        self.bus.write(m, TORQUE_ENABLE, 0)
        del self.goals[m]
        return m

    def read(self):
        """(positions, telemetry); also protects a locked shoulder from its overload trip."""
        pose = self.bus.fast_positions()
        data = self.bus.telemetry or {}
        now = self.clock()
        current = abs((data.get(2) or {}).get("current_ma") or 0.0)
        dt = 0.0 if self.last is None else max(0.0, min(1.0, now - self.last))
        self.last = now
        self.effort += (current ** 2 - self.effort) * (1 - math.exp(-dt / EFFORT_S))
        if self.effort > TIRED_MA ** 2:
            self.tired = True
        elif self.effort < TIRED_STRAIN_MA ** 2:
            self.tired = False
        if (2 in self.goals and self.tired and current > TIRED_STRAIN_MA and self.goals[2] > pose[2]
                and (self.eased is None or now - self.eased >= EASE_S)):
            lower = max(min(self.goals[2], SHOULDER_BOARD_COUNTS), self.goals[2] - STALL_LIGHT_COUNTS)
            self.eased = now
            if lower < self.goals[2]:
                self.bus.write(2, GOAL_POSITION, lower, 4)
                self.goals[2] = lower
        return pose, data


def save(pose, path=PATH):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(dict(version=1, measured=datetime.now().isoformat(timespec="seconds"),
                                    pose={str(m): v for m, v in pose.items()}), indent=2) + "\n", encoding="utf-8")


def run(bus, limits, order=tuple(JOINTS), key=typed, path=None, clock=time.monotonic, goals=None,
        menu=None):
    """goals: the pose the motors already hold (after go-pose). menu: started from the menu, which can go on
    to mirroring. Only r loosens the arm; Enter never does once all joints are locked."""
    path = path or arm_side.own(PATH)
    menu = bool(os.environ.get("ARM_MENU")) if menu is None else menu
    choices = ("  2 Enter   start mirroring, wrist fixed      3 Enter   start mirroring, wrist follows\n" if menu else "") + (
        "  s Enter   save this as the start pose        b Enter   correct the last joint\n"
        "  r Enter   loosen the arm                     q Enter   leave, the arm stays locked")
    if goals is None and any(bus.read(m, TORQUE_ENABLE) for m in JOINTS):
        raise DemoError("Some motors are still locked. Support the arm, run ./demo.sh release, then start again")
    lock = PoseLock(bus, limits, cable_limits.load(), clock)
    over = getattr(bus, "over", False)
    model = arm_model.ArmModel.load() if over else None
    if over:
        choices += "\n  z Enter   the fingertips touch the table now: correct the model's height with it"
    lock.goals = {m: goals[m] for m in order} if goals else {}
    if not goals:
        print("\nSet the arm one joint at a time. Support the arm until all four joints are locked.\n"
              "  Enter     lock the joint shown\n"
              "  b Enter   back: loosen the joint locked last (support the arm first)\n"
              "  Ctrl+C    leave; locked joints stay locked until ./demo.sh release\n")
    shown = False
    while True:
        waiting = [m for m in order if m not in lock.goals]
        pose, data = lock.read()
        if waiting:
            m, shown = waiting[0], False
            note = lock.problem(m, pose[m]) and "past the 0/4095 mark" or lock.advice(m, pose[m])
            line = (f"ID {m:03} {JOINTS[m]:<11} now {pose[m]:>5}   aim: {lock.hint(m)}"
                    + (f"   ({note})" if note else "") + "   Enter = lock" + (
                        f"   | palm {model.points(pose)['palm'][0] * 100:.0f} cm out, "
                        f"{model.points(pose)['palm'][1] * 100:.0f} high" if model else ""))
        else:
            if not shown:
                shown = True
                save(pose, path)
                print("\r\033[K\n================ ALL LOCKED ================")
                for j in JOINTS:
                    note = lock.advice(j, pose[j])
                    print(f"  ID {j:03} {JOINTS[j]:<11} {pose[j]:>5}" + (f"   {note}" if note else ""))
                if model:
                    print("  " + model.describe(pose))
                print("============================================\n"
                      "The arm holds itself. If you support it, let go slowly.\n" + choices)
            load = abs((data.get(2) or {}).get("current_ma") or 0.0)
            line = (f"holding   shoulder {pose[2]}  load {load:.0f} mA"
                    + ("   TOO HEAVY: lowering slowly, support it" if lock.tired else ""))
        print("\r\033[K" + line, end="", flush=True)
        text = key(POLL_S)
        if text is None:
            continue
        print()
        if text == "b":
            if lock.goals:
                m = lock.unlock_last()
                print(f"ID {m:03} {JOINTS[m]} is loose again")
        elif text == "s" and not waiting:
            import go_pose

            try:
                go_pose.refuse(lock.goals, limits)
                if model and model.blocked(lock.goals):
                    raise DemoError(f"Outside the arm model: {model.describe(lock.goals)}")
            except DemoError as why:
                print(f"NOT saved. {why}")
                continue
            save(lock.goals, go_pose.PATH if path == PATH else path.with_name(
                path.name.replace("locked_pose", "start_pose") if "locked_pose" in path.name else "start_pose.json"))
            print(f"Saved as the start pose: {dict(sorted(lock.goals.items()))}")
        elif text and waiting:
            print("Press Enter alone to lock this joint, or b to go back")
        elif waiting:
            try:
                print(f"  locked ID {m:03} {JOINTS[m]} at {lock.lock(m)}")
            except ValueError as why:
                print(f"  NOT locked, ID {m:03} {why}")
        elif text in ("2", "3") and menu:
            return MIRROR_FIXED if text == "2" else MIRROR_FOLLOW
        elif text == "z" and over:
            try:
                low = arm_model.touch(pose, arm_side.own(arm_model.PATH, "under"))
                model = arm_model.ArmModel.load()
                print(f"Table corrected by {low * 1000:+.0f} mm. Now: {model.describe(pose)}")
            except ValueError as why:
                print(f"NOT corrected: {why}")
        elif text == "q":
            return 0
        elif text != "r":
            print("The arm stays locked. Choose:\n" + choices)
        else:
            print("Support the arm with both hands, then press Enter to loosen it (n Enter = no): ")
            while (text := key(POLL_S)) is None:
                lock.read()
            if text:
                continue
            bus.release()
            print("All joints are loose.")
            return 0
