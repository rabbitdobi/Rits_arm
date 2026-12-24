"""One window for a lab session: shows the arm's state and starts the steps of demo.sh by key.

Before the arm moves, a motor error or a lock left from the last run is cleared first, so no
command has to be remembered. Looking at the state only reads; every step that loosens the
motors asks for the arm to be supported.
"""
import json
import os
import subprocess
import sys
from pathlib import Path

import arm_model
import arm_side
import cable_limits
import go_pose
from lock_pose import MIRROR_FIXED, MIRROR_FOLLOW
from xm430_arm_demo import (ERROR_BITS, HARDWARE_ERROR, JOINTS, PRESENT_POSITION, PRESENT_VOLTAGE, TORQUE_ENABLE,
                            ArmBus, DemoError)

HERE = Path(__file__).resolve().parent
PALM_DOWN, SIDE = "10", "90"             # the two positions of 3, whatever 2 was last turned to
SETTINGS = HERE / "calibration" / "menu.json"
LOW_VOLTS, WEAK_VOLTS = 11.0, 11.6      # below the first, mirroring refuses to start
LOW_VOLTS_HELD = 10.6                    # the same with the arm locked: it already draws current
KEYS = """
  1  go to the start pose        THE ARM MOVES BY ITSELF
  2  play: show a V to start     THE ARM MOVES BY ITSELF to its start, then waits for a V sign (wrist {wrist})
  o  the same, old window        THE ARM MOVES BY ITSELF, then follows you without a sign
  3  mirror, twist to turn       the same; rest your arm and twist it: hand sideways (bottle), or back
  4  set a pose by hand          lock joint by joint; s saves a new start pose
  c  calibrate                   after mounting: side, base range, start pose
  m  measure the arm model       use the lab's measurement, or touch the table 8 times
  t  test one joint              THE ARM MOVES BY ITSELF, then one joint follows you
  r  release   b  reboot motors   u  upload logs   w  change the fixed wrist angle
  p  update the program           Enter  check again   q  quit"""


def read_state(bus):
    """{motor: dict(pos, error, torque, volts)}; works while a motor reports an error. Reads only."""
    out = {}
    for m in JOINTS:
        value = bus.read_any(m, PRESENT_POSITION, 4)
        out[m] = dict(pos=value - (1 << 32) if value >= 1 << 31 else value, error=bus.read_any(m, HARDWARE_ERROR),
                      torque=bus.read_any(m, TORQUE_ENABLE),
                      volts=(bus.read_any(m, PRESENT_VOLTAGE, 4) & 0xFFFF) / 10)   # 144-145 of the four bytes
    return out


def look(port):
    """The arm's state, or a text saying why it cannot be read."""
    if not Path(port).exists():
        return f"Serial port {port} not found: plug in the U2D2"
    try:
        import dynamixel_sdk

        bus = ArmBus(dynamixel_sdk, port)
        try:
            return read_state(bus)
        finally:
            bus.close()
    except (DemoError, OSError, ImportError, RuntimeError) as exc:
        return f"{exc}\n  No answer from the motors: is the 12 V power on, and no other program using the arm?"


def problems(state, cable, limits=None):
    """[(kind, text)], most urgent first. Kinds: error, locked, position, supply."""
    out = []
    for m, s in state.items():
        if s["error"]:
            names = ", ".join(n for bit, n in ERROR_BITS.items() if s["error"] & bit) or "unknown"
            out.append(("error", f"ID {m:03} {JOINTS[m]}: {names} error. Support the arm, then b (reboot)"))
    locked = [m for m, s in state.items() if s["torque"]]
    if locked and len(locked) < len(state):
        out.append(("locked", f"only partly locked: {', '.join(JOINTS[m] for m in locked)}. Support the arm, then r (release)"))
    for m, s in state.items():
        if not 0 <= s["pos"] <= 4095:
            out.append(("position", f"ID {m:03} {JOINTS[m]}: {s['pos']} is past the 0/4095 mark. Bend it back by "
                                    "hand; if the number still does not fit, b (reboot)"))
        elif m in cable_limits.REQUIRED and m in cable and not cable[m][0] <= s["pos"] <= cable[m][1]:
            out.append(("position", f"ID {m:03} {JOINTS[m]}: {s['pos']} is outside its cable limits "
                                    f"{cable[m][0]}..{cable[m][1]}. Turn it back by hand"))
    if arm_side.wrong_way(state[2]["pos"]) and state[2]["pos"] <= 4095:
        out.append(("position", f"ID 002 shoulder: {arm_side.WRONG_WAY}"))
    volts = min(s["volts"] for s in state.values())
    if volts < (LOW_VOLTS_HELD if locked else LOW_VOLTS):
        out.append(("supply", f"supply only {volts:.1f} V: charge the Kobuki battery"))
    return out


def show(state, cable):
    if isinstance(state, str):
        print(f"\n  ARM: {state}")
        return
    volts = min(s["volts"] for s in state.values())
    print("\n  " + "   ".join(f"{JOINTS[m]} {s['pos']}" for m, s in state.items())
          + f"   {volts:.1f} V" + (" (weak)" if LOW_VOLTS <= volts < WEAK_VOLTS else ""))
    if arm_side.current() == "over" and all(0 <= s["pos"] <= 4095 for s in state.values()):
        model = arm_model.ArmModel.load()
        print("  " + model.describe({m: s["pos"] for m, s in state.items()}) if model.measured else
              "  !! " + arm_model.NOT_MEASURED)
    found = problems(state, cable)
    for _, text in found:
        print(f"  !! {text}")
    if not found:
        print("  HOLDING: all joints are locked. 1, 2, 3 go on from here; r loosens the arm"
              if all(s["torque"] for s in state.values()) else "  READY")


def load_wrist(path=SETTINGS):
    try:
        value = json.loads(path.read_text(encoding="utf-8"))["fix_wrist"]
        return value if type(value) is int and 0 <= value <= 180 else 0
    except (OSError, ValueError, KeyError, TypeError):
        return 0


def save_wrist(value, path=SETTINGS):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(dict(fix_wrist=value)) + "\n", encoding="utf-8")


class Menu:
    def __init__(self, port, ask=input, run=None, look=look, settings=SETTINGS):
        self.port, self.ask, self.look, self.settings = port, ask, look, settings
        self.run = run or self.step
        self.wrist = load_wrist(settings)

    @staticmethod
    def step(*args):
        """Run ./demo.sh <args> in this window. Ctrl+C ends the step, not the menu."""
        print(f"\n--- ./demo.sh {' '.join(args)}", flush=True)
        process = subprocess.Popen([str(HERE / "demo.sh"), *args], cwd=HERE)
        while True:
            try:
                code = process.wait()
                break
            except KeyboardInterrupt:
                continue                    # the step got it too and stops the arm itself
        print(f"--- {args[0]} " + ("done" if code in (0, MIRROR_FIXED, MIRROR_FOLLOW) else f"ended with code {code}, see above"))
        return code

    def prepare(self, cable, by_hand=False):
        """Clear what stands in the way of a start. True when the arm is ready.

        by_hand: the joints are about to be set by hand, so a wrong position is no obstacle."""
        for kind, command in (("error", "reboot-motors"), ("locked", "release")):
            state = self.look(self.port)
            if isinstance(state, str):
                break
            on = by_hand and kind == "locked" and any(s["torque"] for s in state.values())
            if on or any(k == kind for k, _ in problems(state, cable)):
                show(state, cable)
                print(f"  First: {command}. It asks you to support the arm.")
                if self.run(command):
                    return False
        state = self.look(self.port)
        if isinstance(state, str) or any(not (by_hand and k == "position") for k, _ in problems(state, cable)):
            show(state, cable)
            print("  Not started: solve the points above first.")
            return False
        return True

    def change_wrist(self):
        text = self.ask(f"Fixed wrist angle 0-180 (now {self.wrist}): ").strip()
        if not text.isdigit() or not 0 <= int(text) <= 180:
            print("  Not changed: a number from 0 to 180 is needed")
            return
        self.wrist = int(text)
        save_wrist(self.wrist, self.settings)

    def once(self):
        """Show the state, take one key. False to quit; "restart" after an update."""
        self.wrist = load_wrist(self.settings)       # J and K may have turned it while mirroring
        try:
            cable = cable_limits.load()
        except (DemoError, RuntimeError) as exc:
            print(f"\n  !! {exc}")
            cable = {}
        try:
            go_pose.load()
            if arm_side.current() == "over":
                print("\n  Arm works over the top")
        except (DemoError, RuntimeError) as exc:
            print(f"\n  !! {exc}")
        state = self.look(self.port)
        show(state, cable)
        print(KEYS.format(wrist=self.wrist))
        key = self.ask("> ").strip().lower()
        moves = {"1": ("go-pose",), "2": ("mirror-hand", "--auto-start", "--fix-wrist", str(self.wrist), "--guide"),
                 "o": ("mirror-hand", "--auto-start", "--fix-wrist", str(self.wrist)),
                 "3": ("mirror-hand", "--auto-start", "--fix-wrist", PALM_DOWN, "--twist-wrist", SIDE), "4": ("lock-pose",), "c": ("calibrate",),
                 "m": ("measure-model",)}
        steps = {"r": "release", "b": "reboot-motors", "u": "upload"}
        if key == "t":
            joint = self.ask("Joint 1 base, 2 shoulder, 3 elbow, 4 wrist pitch: ").strip()
            if joint in ("1", "2", "3", "4") and self.prepare(cable):
                self.run("mirror", "--auto-start", "--joints", joint)
        elif key in moves:
            if self.prepare(cable, by_hand=key in "4cm"):
                code = self.run(*moves[key])
                # 2 or 3 was chosen while the arm was held: go on without loosening it.
                follow = {MIRROR_FIXED: "2", MIRROR_FOLLOW: "3"}.get(code)
                if follow and key in "14c":
                    self.run(*moves[follow])
        elif key in steps:
            self.run(steps[key])
        elif key == "w":
            self.change_wrist()
        elif key == "p":
            print("\n--- git pull --ff-only", flush=True)
            if subprocess.run(["git", "pull", "--ff-only"], cwd=HERE).returncode == 0:
                return "restart"
        elif key == "q":
            if not isinstance(state, str) and any(s["torque"] for s in state.values()):
                print("  The arm is still locked. It stays so until you release it.")
            return False
        elif key:
            print("  Unknown key")
        return True


def main(port):
    menu = Menu(port)
    while True:
        try:
            go_on = menu.once()
        except (KeyboardInterrupt, EOFError):
            print("\nMenu closed. A locked arm stays locked: ./demo.sh release")
            return 0
        if go_on == "restart":
            os.execv(str(HERE / "demo.sh"), [str(HERE / "demo.sh"), "menu"])
        if not go_on:
            return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1]))
