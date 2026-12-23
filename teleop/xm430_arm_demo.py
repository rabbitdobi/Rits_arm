"""Run a supervised A-to-B-to-A demo on the four XM430-W350 arm motors."""

import argparse
import sys
import time

import arm_side


JOINTS = {1: "base", 2: "shoulder", 3: "elbow", 4: "wrist pitch"}
MODEL_NUMBER = 1020
BAUDRATE = 1_000_000
DRIVE_MODE = 10
OPERATING_MODE = 11
SECONDARY_ID = 12
MAX_POSITION = 48
MIN_POSITION = 52
TORQUE_ENABLE = 64
STATUS_RETURN_LEVEL = 68
HARDWARE_ERROR = 70
ERROR_BITS = {0x01: "input voltage", 0x04: "overheating", 0x08: "encoder", 0x10: "electrical shock",
              0x20: "overload"}
ALERT = 0x80  # set in every reply while the motor has a hardware error; the reply is still valid
PROFILE_ACCELERATION = 108
PROFILE_VELOCITY = 112
GOAL_POSITION = 116
PRESENT_CURRENT = 126
PRESENT_POSITION = 132
PRESENT_VOLTAGE = 144
PRESENT_TEMPERATURE = 146

MAX_DEMO_TRAVEL = 114  # Encoder counts, approximately 10 degrees per axis.
START_TOLERANCE = 6
TRACKING_TOLERANCE = 24
INTERVAL = 0.1
SEGMENT_STEPS = 40


class DemoError(RuntimeError):
    pass


class ArmBus:
    over = False    # the arm leans over the top: the shoulder count is turned around, see arm_side

    def __init__(self, sdk, device):
        self.sdk = sdk
        self.port = sdk.PortHandler(device)
        self.packet = sdk.PacketHandler(2.0)
        if not self.port.openPort():
            raise DemoError(f"Cannot open {device}")
        try:
            if not self.port.setBaudRate(BAUDRATE):
                raise DemoError(f"Cannot set {device} to {BAUDRATE} bps")
        except BaseException:
            self.close()
            raise
        self.torque_may_be_on = False
        self.over = arm_side.current() == "over"

    def _turn(self, motor, address, value):
        """Shoulder position between the motor and this program; the same both ways."""
        if self.over and motor == arm_side.SHOULDER and address in (GOAL_POSITION, PRESENT_POSITION):
            value = value - (1 << 32) if value >= 1 << 31 else value
            return (4095 - value) & 0xFFFFFFFF
        return value

    def close(self):
        self.port.closePort()

    def check(self, motor, operation, result, error):
        device = "Arm bus" if motor is None else f"ID {motor:03}"
        if result != self.sdk.COMM_SUCCESS:
            raise DemoError(f"{device}: {operation}: {self.packet.getTxRxResult(result)}")
        if error:
            raise DemoError(f"{device}: {operation}: {self.packet.getRxPacketError(error)}")

    def read_any(self, motor, address, size=1):
        """read() that also works while the motor reports a hardware error."""
        reader = self.packet.read1ByteTxRx if size == 1 else self.packet.read4ByteTxRx
        value, result, error = reader(self.port, motor, address)
        self.check(motor, f"read address {address}", result, error & ~ALERT)
        return self._turn(motor, address, value)

    def check_hardware(self, motor):
        code = self.read_any(motor, HARDWARE_ERROR)
        if code:
            names = ", ".join(n for bit, n in ERROR_BITS.items() if code & bit) or "unknown"
            raise DemoError(f"ID {motor:03} reports a hardware error 0x{code:02x} ({names})")

    def health(self):
        """{motor: {"error": code, "torque": 0/1}} for the end report; never raises."""
        out = {}
        for motor in JOINTS:
            try:
                out[motor] = dict(error=self.read_any(motor, HARDWARE_ERROR),
                                  torque=self.read_any(motor, TORQUE_ENABLE))
            except Exception as exc:  # noqa: BLE001
                out[motor] = str(exc)
        return out

    def read(self, motor, address, size=1):
        reader = self.packet.read1ByteTxRx if size == 1 else self.packet.read4ByteTxRx
        value, result, error = reader(self.port, motor, address)
        self.check(motor, f"read address {address}", result, error)
        return self._turn(motor, address, value)

    def write(self, motor, address, value, size=1):
        writer = self.packet.write1ByteTxRx if size == 1 else self.packet.write4ByteTxRx
        result, error = writer(self.port, motor, address, self._turn(motor, address, value))
        self.check(motor, f"write address {address}", result, error)

    def positions(self):
        readings = {}
        for motor in JOINTS:
            self.check_hardware(motor)
            value = self.read(motor, PRESENT_POSITION, 4)
            readings[motor] = value - (1 << 32) if value >= 1 << 31 else value  # signed
        return readings

    def fast_positions(self, error_check_s=1.0):
        """All four present positions in one Sync Read; hardware errors checked once a second.

        positions() costs eight serial round trips; on Linux each can wait for the USB
        adapter's latency timer (16 ms by default), which capped live control at ~6 fps.
        """
        self.telemetry = None
        # XM430-W350 RAM, one contiguous group read including the position.
        length = PRESENT_TEMPERATURE + 1 - PRESENT_CURRENT
        if not hasattr(self, "_sync_read"):
            self._sync_read = self.sdk.GroupSyncRead(self.port, self.packet, PRESENT_CURRENT, length)
            for motor in JOINTS:
                if not self._sync_read.addParam(motor):
                    raise DemoError(f"Could not add ID {motor:03} to the position sync read")
            self._last_error_check = 0.0
        now = time.monotonic()
        if now - self._last_error_check >= error_check_s:
            for motor in JOINTS:
                self.check_hardware(motor)
            self._last_error_check = now
        self.check(None, "sync read positions", self._sync_read.txRxPacket(), 0)
        readings, telemetry = {}, {}
        for motor in JOINTS:
            if not self._sync_read.isAvailable(motor, PRESENT_CURRENT, length):
                raise DemoError(f"ID {motor:03}: incomplete sync read")
            current = self._sync_read.getData(motor, PRESENT_CURRENT, 2)
            if current >= 1 << 15:
                current -= 1 << 16
            if self.over and motor == arm_side.SHOULDER:
                current = -current
            telemetry[motor] = dict(
                current_ma=round(current * 2.69, 2),
                voltage_v=self._sync_read.getData(motor, PRESENT_VOLTAGE, 2) / 10,
                temperature_c=self._sync_read.getData(motor, PRESENT_TEMPERATURE, 1))
            value = self._turn(motor, PRESENT_POSITION, self._sync_read.getData(motor, PRESENT_POSITION, 4))
            readings[motor] = value - (1 << 32) if value >= 1 << 31 else value
        self.telemetry = telemetry
        return readings

    def reboot_all(self):
        """Reboot each motor: torque turns off and Present Position returns to 0..4095."""
        errors = []
        for motor in JOINTS:  # try every motor even if one fails
            try:
                self.check(motor, "reboot", *self.packet.reboot(self.port, motor))
            except DemoError as error:
                errors.append(str(error))
        time.sleep(1.0)
        if errors:
            raise DemoError("; ".join(errors))

    def inspect(self):
        limits = {}
        for motor, joint in JOINTS.items():
            model, result, error = self.packet.ping(self.port, motor)
            self.check(motor, "ping", result, error)
            if model != MODEL_NUMBER:
                raise DemoError(f"ID {motor:03}: expected XM430-W350, got model {model}")
            mode = self.read(motor, OPERATING_MODE)
            drive = self.read(motor, DRIVE_MODE)
            torque = self.read(motor, TORQUE_ENABLE)
            low = self.read(motor, MIN_POSITION, 4)
            high = self.read(motor, MAX_POSITION, 4)
            if self.over and motor == arm_side.SHOULDER:
                low, high = 4095 - high, 4095 - low
            limits[motor] = (low, high)
            print(f"{motor:03} {joint}: mode={mode}, drive={drive}, torque={torque}, limits={low}..{high}",
                  flush=True)
            if mode != 3 or drive & 0x0C:
                raise DemoError(f"ID {motor:03}: needs Position Control, velocity-based profile and goal auto-torque off")
            if not 0 <= low < high <= 4095:
                raise DemoError(f"ID {motor:03}: unexpected single-turn limits {low}..{high}")
            if self.read(motor, SECONDARY_ID) <= 252:
                raise DemoError(f"ID {motor:03}: Secondary ID is set; disable it (255) in Wizard")
        return limits

    def capture(self, limits, tolerance=START_TOLERANCE, joints=tuple(JOINTS)):
        """All four positions with torque off; only `joints` must be still and within limits."""
        if any(self.read(motor, TORQUE_ENABLE) for motor in JOINTS):
            raise DemoError("Torque must be off on all four motors during teaching")
        pose = self.positions()
        time.sleep(INTERVAL)
        again = self.positions()
        require_near({m: pose[m] for m in joints}, {m: again[m] for m in joints}, tolerance,
                     "Hold the arm still while capturing")
        for motor in joints:
            value, (low, high) = pose[motor], limits[motor]
            if not low <= value <= high:
                raise DemoError(f"ID {motor:03} reads {value}, outside {low}..{high}: it was turned past its "
                                "0/4095 mark while loose. Run ./demo.sh reboot-motors to reset the count, "
                                "then start again")
        return pose

    def enable(self, start, limits, tolerance=START_TOLERANCE):
        """Turn torque on and hold the present pose. A larger tolerance suits a hand-held arm."""
        current = self.capture(limits, tolerance)
        require_near(start, current, tolerance, "Return to pose A before enabling torque")
        for motor in JOINTS:
            if self.read(motor, STATUS_RETURN_LEVEL) != 2:
                raise DemoError(f"ID {motor:03}: status return level must acknowledge writes")
        for motor in JOINTS:
            self.write(motor, PROFILE_VELOCITY, 6, 4)
            self.write(motor, PROFILE_ACCELERATION, 1, 4)
        # Re-read right before writing goals so a small hand drift is not mistaken for motion.
        latest = self.positions()
        require_near(current, latest, tolerance, "Arm moved before torque enable")
        for motor, value in latest.items():
            self.write(motor, GOAL_POSITION, value, 4)
        self.torque_may_be_on = True
        for motor in JOINTS:
            self.write(motor, TORQUE_ENABLE, 1)
        held = self.positions()
        require_near(latest, held, tolerance, "Arm moved when torque was enabled")
        # Enabling torque can reload Goal Position from Present Position, which may have
        # sagged a few counts under gravity. Accept that, then hold where the arm is now.
        goals = {motor: self.read(motor, GOAL_POSITION, 4) for motor in JOINTS}
        require_near(latest, goals, tolerance, "Starting goal changed during enable")
        self.send_pose(held)
        return held

    def send_pose(self, pose):
        writer = self.sdk.GroupSyncWrite(self.port, self.packet, GOAL_POSITION, 4)
        for motor, value in pose.items():
            if not writer.addParam(motor, list((self._turn(motor, GOAL_POSITION, int(value)) & 0xFFFFFFFF)
                                                .to_bytes(4, "little"))):
                raise DemoError(f"Could not queue position for ID {motor:03}")
        self.check(None, "send positions", writer.txPacket(), 0)

    def verify_hold(self, pose):
        """Check goal registers after an unacknowledged stop, not physical settling."""
        for motor, goal in pose.items():
            if self.read_any(motor, GOAL_POSITION, 4) != goal:
                # Do not chase an old position if this motor was still moving.
                raise DemoError(f"ID {motor:03}: hold goal unconfirmed, check the arm immediately")

    def release(self):
        errors = []
        for motor in JOINTS:
            try:
                self.write(motor, TORQUE_ENABLE, 0)
            except DemoError as error:
                errors.append(str(error))
        if errors:
            raise DemoError("; ".join(errors))
        self.torque_may_be_on = False


def require_near(expected, actual, tolerance, context):
    for motor, position in expected.items():
        if abs(actual[motor] - position) > tolerance:
            raise DemoError(f"{context}: ID {motor:03}, expected {position}, read {actual[motor]}")


def sweep(bus, start, end):
    previous = start
    for step in range(1, SEGMENT_STEPS + 1):
        require_near(previous, bus.positions(), TRACKING_TOLERANCE, "Position tracking failed")
        phase = step / SEGMENT_STEPS
        fraction = phase * phase * (3 - 2 * phase)
        goal = {motor: round(value + fraction * (end[motor] - value)) for motor, value in start.items()}
        if goal != previous:
            bus.send_pose(goal)
            previous = goal
        time.sleep(INTERVAL)
    for _ in range(20):
        actual = bus.positions()
        if all(abs(actual[motor] - end[motor]) <= START_TOLERANCE for motor in JOINTS):
            return
        time.sleep(INTERVAL)
    raise DemoError(f"Arm did not settle at the endpoint. Last read: {actual}")


def run_demo(bus, limits):
    input("With torque off, support the arm in pose A. Press Enter to capture: ")
    start = bus.capture(limits)
    print(f"A: {start}")
    input("Teach nearby pose B along a clear path (up to 10 degrees per axis). Press Enter: ")
    end = bus.capture(limits)
    print(f"B: {end}")
    travel = max(abs(end[motor] - start[motor]) for motor in JOINTS)
    if not START_TOLERANCE < travel <= MAX_DEMO_TRAVEL:
        raise DemoError(f"Teach a distinct, nearby B (largest joint change: {travel} counts)")
    confirmation = input("Return to A and keep the path clear. Type MOVE to replay A -> B -> A: ")
    if confirmation != "MOVE":
        print("Cancelled.")
        return
    current = bus.enable(start, limits)
    require_near(end, current, MAX_DEMO_TRAVEL + START_TOLERANCE, "Starting pose is too far from B")
    sweep(bus, current, end)
    sweep(bus, end, start)
    input("Demo finished at A. Support the arm, then press Enter to release torque: ")
    bus.release()
    print("Torque released.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", default="/dev/ttyUSB0", help="Serial adapter device")
    parser.add_argument("--move", action="store_true", help="Teach and replay two positions; default is read-only")
    args = parser.parse_args()
    try:
        import dynamixel_sdk
    except ImportError:
        parser.exit(1, "Install the ROBOTIS Python SDK: python3 -m pip install dynamixel-sdk\n")

    bus = None
    try:
        bus = ArmBus(dynamixel_sdk, args.port)
        limits = bus.inspect()
        print(f"Present positions: {bus.positions()}", flush=True)
        if args.move:
            run_demo(bus, limits)
    except (DemoError, OSError, EOFError, KeyboardInterrupt) as error:
        print(f"Stopped: {error or 'operator interrupted'}", file=sys.stderr)
        return 1
    finally:
        if bus is not None:
            if bus.torque_may_be_on:
                print("Torque may still be on. Support the arm before disabling torque in Wizard.", file=sys.stderr)
            bus.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
