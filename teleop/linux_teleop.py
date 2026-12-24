"""Calibrate and run a supervised D455 → XM430 / Arduino bench demo."""

import argparse
from collections import deque
from contextlib import ExitStack
import json
from pathlib import Path
import sys
import time

import arm_model
import arm_side
import cable_limits
from xm430_arm_demo import (
    ArmBus, DemoError, JOINTS, MAX_DEMO_TRAVEL, START_TOLERANCE,
    TRACKING_TOLERANCE, require_near,
)

HERE = Path(__file__).resolve().parent
VISION = HERE / "vision"
AXES = ("x+", "x-", "y+", "y-", "z+", "z-")
TEACH_M = 0.020
GAIN = 0.25
INTERVAL = 0.10
MAX_GAP = 0.35
MAX_AXIS_STEP = 3


class LocalMapping:
    """Interpolate in the six taught directions around the neutral robot pose."""

    def __init__(self, poses, limits):
        import numpy as np

        if not isinstance(poses, dict) or set(poses) != {"neutral", *AXES}:
            raise DemoError("Calibration needs the neutral pose and all six direction poses")
        for name, pose in poses.items():
            if not isinstance(pose, dict) or set(pose) != {str(motor) for motor in JOINTS}:
                raise DemoError(f"Invalid motor IDs in pose {name}")
            for motor, (low, high) in limits.items():
                value = pose[str(motor)]
                if type(value) is not int or not low <= value <= high:
                    raise DemoError(f"{name}: ID {motor:03} is outside its configured limits")
        self.np = np
        self.neutral = {motor: poses["neutral"][str(motor)] for motor in JOINTS}
        center = np.array(list(self.neutral.values()), dtype=float)
        self.offsets = np.array([[poses[name][str(motor)] for motor in JOINTS]
                                 for name in AXES], dtype=float) - center
        excursions = np.max(np.abs(self.offsets), axis=1)
        if np.any(excursions <= START_TOLERANCE) or np.any(excursions > MAX_DEMO_TRAVEL):
            raise DemoError("Each direction must move at least one joint by >6 and all by <=114 counts")
        positive, negative = self.offsets[::2], self.offsets[1::2]
        if np.any(np.sum(positive * negative, axis=1) >= 0):
            raise DemoError("Each positive/negative pair must move in opposing directions")
        if np.linalg.svd(positive - negative, compute_uv=False)[-1] < 8:
            raise DemoError("The three taught directions are too similar to control independently")

    def project(self, offset):
        offset = self.np.asarray(offset, dtype=float)
        return offset / max(1.0, self.np.abs(offset).sum() / TEACH_M)

    def goal(self, offset):
        scaled = self.project(offset) / TEACH_M
        weights = self.np.maximum(0, self.np.column_stack((scaled, -scaled)).ravel())
        return {motor: round(self.neutral[motor] + value)
                for motor, value in zip(JOINTS, weights @ self.offsets)}

    def step(self, offset, desired, previous):
        current = self.goal(offset)
        if previous != current:
            # The physical start can differ from the taught neutral by a few counts.
            goal = {motor: value + max(-MAX_AXIS_STEP, min(MAX_AXIS_STEP, current[motor] - value))
                    for motor, value in previous.items()}
            return offset, goal
        delta = desired - offset
        distance = self.np.abs(delta).sum()
        # The steepest taught segment bounds the encoder change in every direction.
        step_m = (MAX_AXIS_STEP - 1) * TEACH_M / MAX_DEMO_TRAVEL
        offset = offset + delta / max(1.0, distance / step_m)
        return offset, self.goal(offset)


def teach(bus, limits, path):
    if path.exists():
        raise DemoError(f"{path} already exists; choose a new path")
    prompts = (
        ("neutral", "supported neutral pose"),
        ("x+", "20 mm to camera image-right"), ("x-", "20 mm to camera image-left"),
        ("y+", "20 mm down"), ("y-", "20 mm up"),
        ("z+", "20 mm away from D455"), ("z-", "20 mm toward D455"),
    )
    poses = {}
    for name, prompt in prompts:
        input(f"Keep torque off; place tool at {prompt}. Press Enter when steady: ")
        pose = bus.capture(limits)
        poses[name] = {str(motor): value for motor, value in pose.items()}
        print(f"{name}: {pose}")
    LocalMapping(poses, limits)
    # Verify the arm is back at the neutral pose before handing off to the live demo.
    input("Support the arm at the original neutral pose, then press Enter: ")
    require_near({int(k): v for k, v in poses["neutral"].items()}, bus.capture(limits),
                 START_TOLERANCE, "Return to the taught neutral pose")
    with path.open("x", encoding="utf-8") as out:
        json.dump({"version": 1, "poses": poses}, out, indent=2)
        out.write("\n")
    print(f"Saved {path}")


class LiveControl:
    def __init__(self, bus, limits, mapping, hand):
        self.bus, self.limits, self.mapping, self.hand = bus, limits, mapping, hand
        self.samples = deque(maxlen=12)
        self.active = False
        self.last_frame = self.last_send = None
        self.last_color_number = None
        self.last_digits = [180] * 5  # Operator confirms the firmware has initialized to open.
        self.origin = self.offset = self.reference = self.goal = None
        if mapping is not None:
            self.offset = mapping.np.zeros(3)
        self.status = "PAUSED | G engage, S pause, Q exit"

    def pause(self, reason):
        self.active = False
        self.samples.clear()
        self.status = f"PAUSED: {reason} | G to engage"

    def palm(self, frame):
        depth = frame.get("depth", {})
        number = depth.get("color_frame_number")
        duplicate = number is None or self.last_color_number == number
        self.last_color_number = number
        point = depth.get("points", {}).get("Palm", {})
        if duplicate or not frame.get("tracked") or not point.get("valid"):
            return None
        xyz = self.mapping.np.array([point.get(k) for k in ("X_m", "Y_m", "Z_m")], dtype=float)
        if not self.mapping.np.isfinite(xyz).all() or not .55 <= xyz[2] <= 1.2:
            return None
        return xyz

    def frame(self, frame, key, captured, now):
        gap = self.last_frame is not None and not 0 < captured - self.last_frame <= MAX_GAP
        self.last_frame = captured
        if key in (ord("s"), ord("S"), ord("o"), ord("O"), ord("f"), ord("F"), ord("r"), ord("R")):
            self.pause("operator input")
            return
        if gap or now - captured > MAX_GAP:
            self.pause("camera or processing gap")
            return
        fingers = frame.get("targets", {}).get("fingers", {})
        digits = fingers.get("targets_0_180") if fingers.get("valid") else None
        if self.hand is not None and (not isinstance(digits, list) or len(digits) != 5
                                      or not all(0 <= angle <= 180 for angle in digits)):
            self.pause("hold tracked hand; calibrate O/F for fingers")
            return
        if self.bus is not None:
            palm = self.palm(frame)
            if palm is None:
                self.pause("palm depth lost")
                return
            np = self.mapping.np
            if self.samples and np.linalg.norm(palm - self.samples[-1][1]) > .045:
                self.pause("depth jump")
                return
            self.samples.append((captured, palm))
        if key in (ord("g"), ord("G")) and not self.active:
            if self.bus is not None:
                if len(self.samples) < 6 or self.samples[-1][0] - self.samples[0][0] < .16:
                    self.status = "PAUSED: hold the palm still, then press G"
                    return
                samples = np.array([sample for _, sample in self.samples])
                if np.max(np.ptp(samples, axis=0)) > .025:
                    self.status = "PAUSED: hold the palm still, then press G"
                    return
                if self.goal is None:
                    self.goal = self.bus.enable(self.mapping.neutral, self.limits)
                    # Use the captured encoder position as the initial goal, then slew
                    # the few permissible counts toward the calibrated neutral.
                require_near(self.goal, self.bus.positions(), TRACKING_TOLERANCE, "Resume position check failed")
                self.origin = np.median(samples, axis=0)
                self.reference = self.offset.copy()
            self.last_send = now
            self.active = True
            self.status = "LIVE | S pause, Q exit and hold"
            return
        if not self.active or now - self.last_send < INTERVAL:
            return
        if self.bus is not None:
            require_near(self.goal, self.bus.positions(), TRACKING_TOLERANCE, "Position tracking failed")
            desired = self.mapping.project(self.reference + GAIN * (palm - self.origin))
            self.offset, next_goal = self.mapping.step(self.offset, desired, self.goal)
            if next_goal != self.goal:
                self.bus.send_pose(next_goal)
                self.goal = next_goal
        if self.hand is not None:
            if self.hand.in_waiting:
                self.hand.read(self.hand.in_waiting)
            self.last_digits = [last + max(-8, min(8, round(target) - last))
                                for last, target in zip(self.last_digits, digits)]
            packet = (",".join(map(str, self.last_digits)) + "\n").encode("ascii")
            if self.hand.write(packet) != len(packet):
                raise DemoError("Arduino serial write incomplete")
        self.last_send = now


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    zero = commands.add_parser("zero", help="Record the robot's straight-arm reference pose")
    zero.add_argument("--arm-port", required=True)
    zero.add_argument("--output", type=Path, default=HERE / "calibration" / "robot_zero.json")
    cable = commands.add_parser("cable-limits", help="Measure how far each joint may turn before a cable pulls")
    cable.add_argument("--arm-port", required=True)
    cable.add_argument("--joints", default=",".join(map(str, cable_limits.REQUIRED)),
                       help="IDs to measure (default: the base only); the others keep what they had")
    lock = commands.add_parser("lock-pose", help="Set the pose joint by joint: turn one by hand, Enter locks it")
    lock.add_argument("--arm-port", required=True)
    lock.add_argument("--order", default="1,2,3,4", help="All four IDs in the order to lock them")
    guided = commands.add_parser("calibrate", help="After mounting the arm: leaning side, base range, start pose")
    guided.add_argument("--arm-port", required=True)
    fit = commands.add_parser("measure-model", help="Measure the arm model: two to four lengths, then touch the table")
    fit.add_argument("--arm-port", required=True)
    go = commands.add_parser("go-pose", help="The arm moves slowly by itself to the start pose and stays there")
    go.add_argument("--arm-port", required=True)
    for name in ("teach", "release"):
        sub = commands.add_parser(name)
        sub.add_argument("--arm-port", required=True)
        if name == "teach":
            sub.add_argument("--calibration", type=Path, required=True)
    mirror = commands.add_parser("mirror", help="Copy right-arm joint angles to the arm; no teaching")
    mirror.add_argument("--arm-port", required=True)
    mirror.add_argument("--joints", default="1,2,3,4", help="Motor IDs to move, e.g. 1 or 1,2 (others hold)")
    mirror.add_argument("--signs", help="Direction per ID 1-4: 1 or -1 (default 1,1,1,1; 1,1,-1,-1 when the arm "
                                        "works over the top)")
    mirror.add_argument("--gains", default="1,1,1,1", help="Robot degrees per human degree, per ID 1-4")
    mirror.add_argument("--range-deg",
                        help="Max travel each way from the start pose: one value, or four for IDs 1-4 "
                             "(e.g. 90,45,60,45). Default 120; 45 for the base until it is measured "
                             "with ./demo.sh cable-limits. Measured limits always apply as well")
    mirror.add_argument("--auto-start", action="store_true",
                        help="The arm moves by itself to the start pose (calibration/start_pose.json or the "
                             "built-in one) and mirroring starts from there; no hands needed on the arm")
    mirror.add_argument("--absolute", action="store_true",
                        help="Copy actual shoulder/elbow/wrist angles using calibration/robot_zero.json. "
                             "Off by default: with this table-mounted arm a hanging upper arm would "
                             "drive the robot's shoulder into the board")
    mirror.add_argument("--speed-deg", type=float, default=150.0, help="Max joint speed in degrees per second")
    mirror.add_argument("--no-record", action="store_true",
                        help="Do not save the annotated camera video (output/mirror-TIME.mp4)")
    mirror.add_argument("--torso-compensation", type=float, default=0.0,
                        help="Fraction of torso yaw removed from ID 001 (0 camera, 1 torso)")
    mirror.add_argument("--depth-guard", action="store_true", help="Screen elbow depth using recent arm lengths")
    mirror.add_argument("--elbow-consensus", action="store_true",
                        help="Experimental: retain consistent D455 depth when the Pose calibration exaggerates a bend")
    mirror.add_argument("--by-joint", action="store_true",
                        help="Arm over the top: copy each joint, as before 2026-12-23 evening, instead of the hand's path")
    mirror.add_argument("--level-hand", action="store_true",
                        help="Never tilt the hand to come nearer to the base (as before 2026-12-24): for a full cup")
    mirror.add_argument("--hand-scale", type=float, default=0.8,
                        help="Arm over the top: robot centimetres per centimetre of your hand (default 0.8)")
    mirror.add_argument("--recover-elbow", action="store_true",
                        help="Experimental short elbow overlap recovery, relative IDs 002 and 003 only")
    mirror.add_argument("--record-depth", action="store_true",
                        help="Also save every D455 depth image (320x240, ~5-10 MB per 15 s) for offline "
                             "analysis; ./demo.sh upload sends them")
    mirror.add_argument("--log-depth-patches", action="store_true", help="Log right shoulder, elbow and wrist Z16 neighborhoods for offline replay")
    mirror.add_argument("--audit-overlap", action="store_true", help="Log overlap estimates without driving motors")
    mirror.add_argument("--shoulder-floor", type=int, help="Minimum relative-mode ID 002 position in encoder counts")
    mirror.add_argument("--adaptive-shoulder", action="store_true",
                        help="Compress downward relative shoulder travel over a 40 degree input span")
    mirror.add_argument("--soft-return", action="store_true",
                        help="Ramp the speed of individual joints after brief tracking loss")
    mirror.add_argument("--shoulder-down-deg", type=float, default=0.0,
                        help="Optional extra limit on shoulder (ID 002) travel downward from the start "
                             "pose (0 = none: only --shoulder-board and --range-deg)")
    mirror.add_argument("--hand-port",
                        help="Arduino hand on the arm (e.g. /dev/ttyACM0): fingers and wrist rotation "
                             "follow your right hand (calibrates itself: open and close the hand a few times)")
    mirror.add_argument("--no-hand-roi", action="store_true",
                        help="With --hand-port: search the whole frame for the hand instead of a zoomed "
                             "crop around the wrist (for comparison)")
    mirror.add_argument("--no-parallel-hand", action="store_true",
                        help="With --hand-port: run the hand model after the pose model instead of beside "
                             "it (to compare speed)")
    mirror.add_argument("--no-wrist", action="store_true",
                        help="With --hand-port: fingers only, the hand's wrist servo stays put")
    mirror.add_argument("--camera-wrist", action="store_true",
                        help="With --hand-port: turn the wrist by the palm's direction relative to the camera "
                             "(as before 2026-12-23 14:30) instead of relative to your elbow")
    mirror.add_argument("--fix-wrist", type=int, nargs="?", const=-1, metavar="VALUE",
                        help="With --hand-port: hold the hand's wrist servo at VALUE (0-180, kept inside the "
                             "measured stops; no value = the measured neutral) instead of following the palm")
    mirror.add_argument("--timed-hand", action=argparse.BooleanOptionalAction, default=True,
                        help="Scale the hand's per-packet step by the real time between packets (up to "
                             "two steps), so the fingers keep ~320 units/s when the camera loop runs "
                             "slower than 20 Hz (default on; --no-timed-hand = fixed 16 per packet)")
    mirror.add_argument("--twist-wrist", type=int, nargs="?", const=90, metavar="VALUE",
                        help="With --fix-wrist: a clear twist of your resting forearm turns the hand to VALUE "
                             "(default 90, sideways) and back; K and J do the same")
    mirror.add_argument("--guide", action="store_true",
                        help="A V sign starts the arm, and again after every pause; a simple window leads through one "
                             "grasp. Needs --hand-port and the arm over the top")
    mirror.add_argument("--wrist-sign", type=int, choices=(1, -1), default=1,
                        help="-1 swaps which wrist stop the robot uses for 'palm to camera'")
    mirror.add_argument("--wrist-gain", type=float, default=1.0,
                        help="Hand wrist servo degrees per degree of palm twist (0-3)")
    mirror.add_argument("--no-base-depth", action="store_true",
                        help="Base rotation from the skeleton alone with a 15 deg band (as before 2026-12-22)")
    mirror.add_argument("--base-band-deg", type=float,
                        help="Base ignores upper-arm heading changes smaller than this (default 5; "
                             "15 with --no-base-depth). Raise it if the base jitters")
    mirror.add_argument("--shoulder-board", type=int, default=850,
                        help="Lowest ID 002 goal in encoder counts; the upper arm meets the board "
                             "at about 817-825 (0 = off)")
    run = commands.add_parser("run")
    run.add_argument("--arm-port")
    run.add_argument("--calibration", type=Path)
    run.add_argument("--hand-port")
    args = parser.parse_args()
    if args.command == "cable-limits":
        try:
            args.joints = tuple(dict.fromkeys(int(v) for v in args.joints.split(",")))
        except ValueError:
            parser.error("--joints takes IDs, e.g. 1,3")
        if not set(args.joints) <= set(JOINTS):
            parser.error("--joints uses IDs 1-4")
    if args.command == "lock-pose":
        try:
            args.order = tuple(int(v) for v in args.order.split(","))
        except ValueError:
            parser.error("--order takes IDs, e.g. 4,3,2,1")
        if sorted(args.order) != sorted(JOINTS):
            parser.error("--order needs each of the IDs 1-4 once")
    if args.command == "mirror":
        try:
            args.joints = tuple(int(v) for v in args.joints.split(","))
            args.signs = (tuple(int(v) for v in args.signs.split(",")) if args.signs
                          else arm_side.signs(arm_side.current()))
            args.gains = tuple(float(v) for v in args.gains.split(","))
            if args.range_deg is not None:
                ranges = tuple(float(v) for v in args.range_deg.split(","))
                args.range_deg = ranges * 4 if len(ranges) == 1 else ranges
        except ValueError:
            parser.error("--joints, --signs and --gains take comma-separated numbers")
        if not set(args.joints) <= set(JOINTS) or len(args.signs) != 4 or len(args.gains) != 4:
            parser.error("--joints uses IDs 1-4; --signs and --gains need four values")
        if any(v not in (1, -1) for v in args.signs) or any(not 0 < g <= 2 for g in args.gains):
            parser.error("--signs must be 1 or -1; --gains must be in (0, 2]")
        if args.range_deg is not None and (len(args.range_deg) != 4
                                           or not all(0 < r <= 120 for r in args.range_deg)):
            parser.error("--range-deg takes one or four values in (0, 120]")
        if not 0 <= args.torso_compensation <= 1 or (args.torso_compensation and 1 not in args.joints):
            parser.error("--torso-compensation needs ID 001 and a weight in [0, 1]")
        if args.recover_elbow and (args.absolute or not {2, 3}.issubset(args.joints)):
            parser.error("--recover-elbow requires relative mode with both IDs 002 and 003")
        if args.shoulder_floor is not None and (args.absolute or 2 not in args.joints
                                                or not 0 <= args.shoulder_floor <= 4095):
            parser.error("--shoulder-floor requires relative ID 002 and a value in [0, 4095]")
        if not 0.2 <= args.hand_scale <= 1:
            parser.error("--hand-scale must be in [0.2, 1]")
        if not 0 <= args.shoulder_down_deg <= 120:
            parser.error("--shoulder-down-deg takes a value in [0, 120] (0 = no extra limit)")
        if not 0 <= args.shoulder_board <= 4095:
            parser.error("--shoulder-board takes encoder counts in [0, 4095] (0 = off)")
        if args.base_band_deg is not None and not 0 <= args.base_band_deg <= 45:
            parser.error("--base-band-deg must be in [0, 45]")
        if not 5 <= args.speed_deg <= 180:
            parser.error("--speed-deg must be in [5, 180]")
    if args.command == "run":
        if not (args.arm_port or args.hand_port) or bool(args.arm_port) != bool(args.calibration):
            parser.error("run needs --hand-port and/or --arm-port with --calibration")
        if args.arm_port and args.hand_port and Path(args.arm_port).resolve() == Path(args.hand_port).resolve():
            parser.error("Use different serial devices for the arm and hand")
    if args.command == "mirror" and args.hand_port:
        if Path(args.arm_port).resolve() == Path(args.hand_port).resolve():
            parser.error("Use different serial devices for the arm and hand")
        if not 0 < args.wrist_gain <= 3:
            parser.error("--wrist-gain must be in (0, 3]")
    if args.command == "mirror" and args.fix_wrist is not None:
        if not args.hand_port or args.no_wrist:
            parser.error("--fix-wrist needs --hand-port and cannot be combined with --no-wrist")
        if not -1 <= args.fix_wrist <= 180:
            parser.error("--fix-wrist takes a value from 0 to 180")
    if args.command == "mirror" and args.guide and (args.hand_port is None or args.by_joint or args.absolute):
        parser.error("--guide needs --hand-port, and neither --by-joint nor --absolute")
    if args.command == "mirror" and args.twist_wrist is not None:
        if args.fix_wrist is None or not 0 <= args.twist_wrist <= 180:
            parser.error("--twist-wrist takes a value from 0 to 180 and needs --fix-wrist")
    return args


def main():
    args = arguments()
    try:
        with ExitStack() as stack:
            bus = limits = mapping = hand = None
            if args.arm_port:
                import dynamixel_sdk

                bus = ArmBus(dynamixel_sdk, args.arm_port)
                stack.callback(bus.close)
                limits = bus.inspect()
            if args.command == "teach":
                teach(bus, limits, args.calibration)
                return 0
            if args.command == "mirror":
                return run_mirror(bus, limits, args, stack)
            if args.command == "cable-limits":
                cable_limits.measure(bus, limits, args.joints)
                return 0
            if args.command == "lock-pose":
                import lock_pose

                stack.callback(report_hold, bus, args.arm_port)
                return lock_pose.run(bus, limits, args.order)
            if args.command == "measure-model":
                import fit_model

                return fit_model.run(bus, limits)
            if args.command == "calibrate":
                import calibrate

                stack.callback(report_hold, bus, args.arm_port)
                return calibrate.run(bus, limits)
            if args.command == "go-pose":
                import go_pose
                import lock_pose

                target, cable = go_pose.load(), cable_limits.load()
                cable_limits.check_start(target, cable_limits.tighten(limits, cable), cable, inside=25)
                stack.callback(report_hold, bus, args.arm_port)
                goals = go_pose.go(bus, limits, target, cable)
                return lock_pose.run(bus, limits, goals=goals)
            if args.command == "zero":
                return record_zero(bus, limits, args.output)
            if args.command == "release":
                input("Support the arm against gravity, then press Enter to release it (Ctrl+C cancels): ")
                bus.release()
                print("Torque released.")
                return 0
            if args.calibration:
                calibration = json.loads(args.calibration.read_text(encoding="utf-8"))
                if not isinstance(calibration, dict) or calibration.get("version") != 1:
                    raise DemoError("Unknown calibration file format")
                mapping = LocalMapping(calibration.get("poses"), limits)
                bus.capture(limits)
            input("Clear the tool path, keep the arm supported until torque is enabled, have the power "
                  "cutoff ready, then press Enter (Ctrl+C cancels): ")
            if args.hand_port:
                import serial

                hand = stack.enter_context(serial.Serial(args.hand_port, 115200, timeout=0,
                                                         write_timeout=.15, exclusive=True))
                time.sleep(2)  # USB serial may reset the Uno and move fingers open.
                input("Check that all five fingers are open, then press Enter (Ctrl+C cancels): ")
            if bus is not None:
                stack.callback(report_hold, bus, args.arm_port)
            sys.path.insert(0, str(VISION))
            from main import parse_args, run

            vision_args = ["--realsense", "--no-trails"]
            if hand is not None:
                vision_args.append("--unified-preview")
            run(parse_args(vision_args), live=LiveControl(bus, limits, mapping, hand))
    except KeyboardInterrupt:
        return 130
    except (RuntimeError, OSError, ValueError, EOFError, ImportError) as exc:
        print(f"Stopped: {exc}", file=sys.stderr)
        return 1
    return 0


def record_zero(bus, limits, path):
    """Save the encoder readings of the robot's reference pose for absolute mirroring."""
    print("Reference pose, with torque off (support the arm):\n"
          "  002 shoulder: upper arm horizontal, pointing forward\n"
          "  003 elbow:    straight (forearm in line with the upper arm)\n"
          "  004 wrist:    straight (in line with the forearm)\n"
          "  001 base:     any; the base stays relative to where mirroring starts")
    input("Hold the arm still in that pose, then press Enter (Ctrl+C cancels): ")
    pose = bus.capture(limits, tolerance=12)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"version": 1, "pose": {str(m): v for m, v in pose.items()}}, indent=2) + "\n",
                    encoding="utf-8")
    print(f"Saved {path}: {pose}\nMirror now copies your actual shoulder, elbow and wrist angles.")
    return 0


def usb_latency_ms(port):
    """The FTDI latency timer behind a /dev/ttyUSB* port (Linux), or None."""
    try:
        name = Path(port).resolve().name
        return int(Path(f"/sys/bus/usb-serial/devices/{name}/latency_timer").read_text())
    except (OSError, ValueError):
        return None


def run_mirror(bus, limits, args, stack):
    from datetime import datetime
    from arm_mirror import MirrorControl
    from xm430_arm_demo import PROFILE_ACCELERATION, PROFILE_VELOCITY

    cable = cable_limits.load()
    motor_limits, limits = limits, cable_limits.tighten(limits, cable)
    if bus.over:
        if not arm_model.ArmModel.load().measured:
            raise DemoError(f"Not started: {arm_model.NOT_MEASURED}")
        if args.absolute:
            raise DemoError("--absolute does not work with the arm over the top")
        limits[2] = (limits[2][0], min(limits[2][1], arm_side.SHOULDER_TOP))
    if args.range_deg is None:
        args.range_deg = cable_limits.default_ranges(cable)
    held = False
    if args.auto_start:
        import go_pose

        held = go_pose.locked(bus)    # e.g. straight from go-pose or the last run: go on from there
    elif any(bus.read(motor, 64) for motor in JOINTS):  # TORQUE_ENABLE
        raise DemoError("Motors are still locked from the last run. Support the arm, run "
                        "./demo.sh release (press Enter), then start again")
    # Prove the camera delivers frames before locking the motors, so a missing or stuck
    # D455 never leaves them on.
    sys.path.insert(0, str(VISION))
    from realsense_source import RealSenseSource
    try:
        camera = RealSenseSource(frame_timeout_ms=5000)
        try:
            if not camera.read()[0]:
                raise RuntimeError("no frame")
        finally:
            camera.release()
    except (RuntimeError, OSError) as exc:
        raise DemoError(f"D455 not delivering frames ({exc}). Unplug it for 5 s, replug into a "
                        "USB 3 port, close other camera programs, then check ./demo.sh probe") from exc
    latency = usb_latency_ms(args.arm_port)
    if latency is not None and latency > 2:
        print(f"Note: USB latency timer for {args.arm_port} is {latency} ms, which slows control a lot.\n"
              "      Run ./demo.sh fast-usb once (asks for the computer password), then start again.")
    zero_path = HERE / "calibration" / "robot_zero.json"
    robot_zero = None
    if args.absolute:
        if not zero_path.exists():
            raise DemoError("--absolute needs calibration/robot_zero.json: run ./demo.sh zero first")
        try:
            robot_zero = {int(k): int(v) for k, v in
                          json.loads(zero_path.read_text(encoding="utf-8"))["pose"].items()}
        except (ValueError, KeyError, TypeError) as exc:
            raise DemoError(f"{zero_path} is unreadable ({exc}); run ./demo.sh zero again") from exc
        # The straight pose is only a reference; it may lie outside the cable limits.
        if not all(m in robot_zero and motor_limits[m][0] <= robot_zero[m] <= motor_limits[m][1]
                   for m in (2, 3, 4)):
            raise DemoError(f"{zero_path} lacks valid poses for IDs 2-4; run ./demo.sh zero again")
        print(f"Absolute mode ({zero_path.name}): shoulder, elbow and wrist copy your actual angles\n"
              "(limits -60..90 / 0..140 / +-80 deg; --range-deg then applies to the base only).\n"
              "After you hold still the robot first moves slowly (30 deg/s) to your pose.")
    else:
        print("Relative mode: each joint copies your changes from the start pose.")
    hand_port = None
    if args.hand_port:
        import serial
        from hand_link import PLACES_APART, HandLink, MirrorWithHand, load_wrist

        wrist_cal, measured = load_wrist()
        wrist_on = not args.no_wrist and measured
        if args.fix_wrist is not None and not measured:
            raise DemoError("--fix-wrist needs the wrist stops: run ./demo.sh wrist-limits first")
        wrist_fixed = wrist_cal["neutral"] if args.fix_wrist == -1 else args.fix_wrist
        if args.twist_wrist is not None:         # before anything moves
            low, high = sorted((wrist_cal["palm"], wrist_cal["back"]))
            places = [max(low, min(high, v)) for v in (wrist_fixed, args.twist_wrist)]
            if abs(places[0] - places[1]) < PLACES_APART:
                raise DemoError(f"--twist-wrist: the hand's two positions {places} are too close together inside its "
                                "stops. Check them with ./demo.sh wrist-limits, or use 2 in the menu")
        hand_port = stack.enter_context(serial.Serial(args.hand_port, 115200, timeout=0,
                                                      write_timeout=.15, exclusive=True))
        time.sleep(2)  # Opening the port resets the Uno: fingers open, wrist centred.
        hello = hand_port.read(hand_port.in_waiting or 1)
        print(f"Hand on {args.hand_port}: {'READY' if b'READY' in hello else 'connected (no READY seen)'}. "
              "No keys needed: the fingers follow as soon as the arm is LIVE. Open and close your right "
              "hand fully a few times; they then use your own range.\n"
              + ("" if args.no_wrist else f"The wrist is held at {wrist_fixed}. " if wrist_fixed is not None
                 else "The wrist turns with your forearm rotation"
                 + (" (palm to camera = one stop, sideways = middle). " if args.camera_wrist else
                    " relative to the elbow. Bend the elbow once to start it. "))
              + "If the hand is not tracked, step a little closer.")
    if held:
        stack.callback(report_hold, bus, args.arm_port)
        bus.torque_may_be_on = True
    else:
        bus.capture(motor_limits, tolerance=25)  # torque off and the arm roughly still
    bus.fast_positions()
    volts = [x["voltage_v"] for x in (bus.telemetry or {}).values()]
    if volts:
        print(f"Motor supply: {min(volts):.1f} V")
        if min(volts) < (10.6 if held else 11.0):    # a locked arm already draws current
            raise DemoError(f"Motor supply is only {min(volts):.1f} V: charge the Kobuki battery "
                            "or check the power cable. Mirror cancelled.")
        if min(volts) < 11.6:
            print("That is low without load: the battery may be nearly empty. Expect pauses.")
    for m in JOINTS:
        print(f"ID {m:03} {JOINTS[m]}: " + (f"cable limits {limits[m][0]}..{limits[m][1]}" if m in cable else
              ("NO CABLE LIMIT MEASURED, " if m in cable_limits.REQUIRED else "no cable limit, ")
              + f"+-{args.range_deg[m - 1]:g} deg from the start only"))
    if not set(cable_limits.REQUIRED) <= set(cable):
        print("Watch the cables. Run ./demo.sh cable-limits once: it measures how far the base may turn.")
    print("Mirror mode v2 (MediaPipe 3D skeleton).\n"
          f"Moving IDs {args.joints}, signs {args.signs}, gains {args.gains}, "
          f"+-{'/'.join(f'{r:g}' for r in args.range_deg)} deg from the start pose "
          f"(shoulder >= {args.shoulder_board or 'no board limit'}"
          f"{f', down <= {args.shoulder_down_deg:g}' if args.shoulder_down_deg else ''}), "
          f"<= {args.speed_deg:g} deg/s. R recalibrates for a new operator.")
    if args.auto_start:
        pose = go_pose.load()
    else:
        input("Clear the arm's path, keep the power cutoff ready, hold the arm still in a raised\n"
              "start pose, then press Enter to lock the motors there (Ctrl+C cancels): ")
        # ~2 degrees: the operator is holding the arm by hand at this moment.
        pose = bus.positions()
    if not held:
        stack.callback(report_hold, bus, args.arm_port)
    if arm_side.wrong_way(pose[2]):
        raise DemoError(f"ID 002 shoulder is at {pose[2]}: {arm_side.WRONG_WAY}. Mirror cancelled.")
    # enable() accepts 25 counts of drift after this reading: stay that far inside.
    cable_limits.check_start(pose, limits, cable, inside=25)
    floor = args.shoulder_floor
    if floor is not None:
        floor = max(floor, limits[2][0])
    if (args.shoulder_board and not args.absolute and 2 in args.joints
            and pose[2] < args.shoulder_board):
        raise DemoError(f"Shoulder ID 002 reads {pose[2]}, below the board line {args.shoulder_board}: "
                        "raise the upper arm (about 1050-1200) and start again. Mirror cancelled.")
    if floor is not None and not limits[2][0] <= floor <= min(pose[2], limits[2][1]):
        raise DemoError("Shoulder floor outside limits or above current position. Mirror cancelled.")
    goal = (go_pose.go(bus, motor_limits, pose, cable) if args.auto_start
            else bus.enable(pose, motor_limits, tolerance=25))
    if args.absolute:
        # Absolute targets do not use the range around the start; keep it for unmeasured joints.
        limits = cable_limits.fallback(limits, cable, goal, args.range_deg)
    if args.shoulder_board and 2 in args.joints and goal[2] < args.shoulder_board:
        raise DemoError("Locked shoulder below board line. Mirror cancelled.")
    if floor is not None and goal[2] < floor:
        raise DemoError("Locked shoulder below configured floor. Mirror cancelled.")
    # Profile velocity unit is 0.229 rpm (1.374 deg/s), rounded down so the hardware cap
    # never exceeds --speed-deg. It also bounds any goal that arrives after a lost write.
    velocity = max(4, min(131, int(args.speed_deg / 1.374)))
    for motor in JOINTS:
        bus.write(motor, PROFILE_VELOCITY, velocity, 4)
        # Unit 214.577 rev/min^2 (about 21.5 deg/s^2): 45 reaches 150 deg/s in about 0.16 s.
        bus.write(motor, PROFILE_ACCELERATION, 45, 4)

    out_dir = VISION / "output"
    out_dir.mkdir(exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    log_path = out_dir / f"mirror-{stamp}.jsonl"
    log_file = stack.enter_context(log_path.open("x", encoding="utf-8"))
    log_file.write(json.dumps(dict(kind="settings", version=2, side="over" if bus.over else "under", joints=args.joints, signs=args.signs,
                                   gains=args.gains, range_deg=args.range_deg, speed_deg=args.speed_deg,
                                   robot_zero=robot_zero, shoulder_down_deg=args.shoulder_down_deg,
                                   shoulder_board=args.shoulder_board or None,
                                   elbow_consensus=args.elbow_consensus,
                                   base_depth=not args.no_base_depth, base_band_deg=args.base_band_deg,
                                   torso_compensation=args.torso_compensation,
                                   by_joint=args.by_joint, hand_scale=args.hand_scale, level_hand=args.level_hand, depth_guard=args.depth_guard, audit_overlap=args.audit_overlap, recover_elbow=args.recover_elbow,
                                   shoulder_floor=floor, adaptive_shoulder=args.adaptive_shoulder, soft_return=args.soft_return,
                                   start_goal=goal, limits=limits, cable_limits=cable,
                                   hand=None if not args.hand_port else dict(
                                       port=args.hand_port, wrist=wrist_on, wrist_cal=wrist_cal, timed_slew=args.timed_hand,
                                       wrist_sign=args.wrist_sign, wrist_gain=args.wrist_gain,
                                       hand_roi=not args.no_hand_roi, steady=True, wrist_fixed=wrist_fixed, wrist_side=args.twist_wrist,
                                       wrist_ref="camera" if args.camera_wrist else "elbow"))) + "\n")
    print("Motors locked; you can let go. " + (
        "Sit down in view and show a V sign: the arm waits for it." if args.guide else
        "Walk ~1.5 m back within 5 s and hold your right arm still;\nmirroring starts by itself.") + f" Log: {log_path}")
    from main import parse_args, run

    def hold_on_exit():
        # Whatever ends the run (Q, camera timeout, error): command the motors to stay
        # where they are instead of finishing a queued move.
        try:
            live._hold_here()
            bus.send_pose(live.goal)    # again, even if unchanged: writes are not acknowledged
            bus.verify_hold(live.goal)
            end["hold"] = "confirmed"
        except Exception as exc:  # noqa: BLE001
            end["hold"] = f"NOT CONFIRMED: {exc}"
            print(f"Could not confirm the hold command on exit: {exc}", file=sys.stderr)
        end["motors"] = bus.health()
        limp = [m for m, v in end["motors"].items() if isinstance(v, dict) and not v["torque"]]
        if limp:
            end["hold"] = f"NOT HOLDING: torque off on ID {limp}"
            print(f"SUPPORT THE ARM: torque is OFF on ID {limp}. Then ./demo.sh reboot-motors", file=sys.stderr)
    # Registered first, so it runs after the motor hold. "running" stays in the file if the
    # program was killed or the computer lost power.
    end_path = out_dir / f"mirror-{stamp}.end.json"
    end = dict(reason="running")

    def save_end():
        write_end(end_path, **end)
        print(f"Run ended: {end}", file=sys.stderr)
    stack.callback(save_end)
    stack.callback(hold_on_exit)
    write_end(end_path, **end)

    # One joint alone (the menu's t) and the arm under its base are still copied joint by joint.
    by_hand = bus.over and set(args.joints) == set(JOINTS) and not args.by_joint and not args.recover_elbow
    if args.guide and not by_hand:
        print("The V sign and its window need all joints and the arm over the top: starting without them.")
        args.guide = False
    if by_hand:
        print(f"The robot's palm copies the path of your hand, {args.hand_scale:g} cm per cm, and stays level. "
              "--by-joint copies each joint instead.")
    live = MirrorControl(bus, limits, sorted(args.joints) if by_hand else args.joints, args.signs, args.gains, args.range_deg,
                         args.speed_deg, goal=goal, log=lambda line: log_file.write(line + "\n"),
                         start_delay=0.0 if args.guide else 5.0, robot_zero=robot_zero,
                         shoulder_down_deg=args.shoulder_down_deg or None,
                         shoulder_board=args.shoulder_board or None,
                         elbow_consensus=args.elbow_consensus,
                         base_depth=not args.no_base_depth, base_band_deg=args.base_band_deg,
                         torso_compensation=args.torso_compensation,
                         depth_guard=args.depth_guard, audit_overlap=args.audit_overlap, recover_elbow=args.recover_elbow,
                         shoulder_floor=floor, adaptive_shoulder=args.adaptive_shoulder, soft_return=args.soft_return,
                         model=arm_model.ArmModel.load() if bus.over else None,
                         follow_hand=args.hand_scale if by_hand else None, level_hand=args.level_hand)
    vision = ["--realsense", "--no-trails", "--arm-tracking", "--right-arm-only"]
    if hand_port is None:
        vision.append("--no-hands")
    else:
        vision += ["--hand-targets"] + (["--camera-wrist"] if args.camera_wrist else []) + ([] if args.no_hand_roi else ["--hand-roi"])
    controller = live
    if hand_port is not None:
        # Own file: the arm log's tools expect one arm row per line.
        hand_log = stack.enter_context((out_dir / f"hand-{stamp}.jsonl").open("x", encoding="utf-8"))
        if not args.no_wrist and not measured:
            print("Hand wrist stays OFF: no calibration/hand_wrist.json yet. Measure the stops with "
                  "./demo.sh wrist-limits; fingers still follow.")
        elif wrist_on:
            print(f"Hand wrist stops {wrist_cal}; it goes straight to {wrist_fixed} (kept inside the stops) when the "
                  "arm is LIVE and stays there. Before that you can turn it there by hand." if wrist_fixed is not None
                  else f"Hand wrist stops {wrist_cal}; initial command starts near neutral {wrist_cal['neutral']}.")
        hand = HandLink(hand_port, wrist=wrist_on, wrist_sign=args.wrist_sign, timed_slew=args.timed_hand,
                        wrist_gain=args.wrist_gain, wrist_cal=wrist_cal, wrist_fixed=wrist_fixed,
                        wrist_side=args.twist_wrist,
                        log=lambda entry: hand_log.write(json.dumps(entry, default=str) + "\n"))
        # J and K turn the fixed wrist; the menu starts with that angle the next time.
        from menu import save_wrist
        controller = MirrorWithHand(live, hand, save_wrist)
        if args.guide:
            from guide import Guide
            controller.guide = Guide(live, hand)
    if args.log_depth_patches:
        vision.append("--log-depth-patches")
    if args.no_parallel_hand:
        vision.append("--no-parallel-hand")
    if args.record_depth:
        vision.append("--record-depth")
    if not args.no_record:
        # Same timestamp as the log; ./demo.sh upload sends it to the private bench repository.
        video = out_dir / f"mirror-{stamp}.mp4"
        vision += ["--record", str(video)]
        print(f"Video: {video}")
    run_logged(lambda: run(parse_args(vision), live=controller), live, end)
    if hand_port is not None:
        print(f"Hand packets sent: {hand.sent}")
    print(f"Mirror log saved: {log_path}. Upload with ./demo.sh upload")
    return 0


def write_end(path, **entry):
    """Why the run ended, next to its log (./demo.sh upload sends it). Never raises."""
    try:
        path.write_text(json.dumps(entry, default=str) + "\n", encoding="utf-8")
    except (OSError, ValueError) as exc:
        print(f"Could not save the end reason: {exc}", file=sys.stderr)


def run_logged(call, live, end):
    """Run the camera loop and note in `end` how it finished; errors still propagate."""
    started = time.monotonic()
    try:
        end["reason"] = call() or "unknown"
    except BaseException as exc:  # Ctrl+C too
        end.update(reason="error", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        end.update(after_s=round(time.monotonic() - started, 1), state=live.state, state_reason=live.reason,
                   goal=live.goal, present=live.present, telemetry=live.telemetry, fault=live.fault)


def report_hold(bus, dev):
    if bus.torque_may_be_on:
        print(f"Arm torque may still be on. Support it before using the release command on {dev}.",
              file=sys.stderr)


if __name__ == "__main__":
    raise SystemExit(main())
