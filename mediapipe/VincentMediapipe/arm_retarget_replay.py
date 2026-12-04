"""Preview robot joint angles from a recorded D455 human-arm JSONL file."""

import argparse
import json
import math
from pathlib import Path

from arm_simulation import ArmModel

ARM_JOINTS = ("base", "shoulder", "elbow", "wrist_pitch")
MOTOR_IDS = dict(zip(ARM_JOINTS, (1, 2, 3, 4)))
DEFAULT_GAIN = 0.15
# Matches linux_teleop.MAX_GAP: keep the last target through brief depth holes only.
DEFAULT_HOLD_MS = 350.0
# About the 95th percentile of joint speed in steady D455 tracking (Nov 20/25 recordings).
DEFAULT_MAX_SPEED_DEG_S = 120.0
# Longest time step the limiter credits, so a long gap cannot unlock a large jump.
MAX_LIMIT_STEP_S = 0.1
# A shoulder-to-wrist span outside this range means a bad depth sample, not an arm.
SHOULDER_WRIST_RANGE_M = (0.1, 1.3)


def _xyz(point):
    if not isinstance(point, dict) or point.get("valid") is not True:
        return None
    xyz = [point.get(axis) for axis in ("X_m", "Y_m", "Z_m")]
    if not all(type(value) in (int, float) and math.isfinite(value) for value in xyz):
        return None
    return xyz


class WristRetargetPreview:
    def __init__(self, side="Right", use_filtered=False, gain=DEFAULT_GAIN, config=None,
                 hold_ms=DEFAULT_HOLD_MS, max_speed_deg_s=DEFAULT_MAX_SPEED_DEG_S):
        if not math.isfinite(gain) or gain <= 0:
            raise ValueError("Preview gain must be positive and finite")
        if not math.isfinite(hold_ms) or hold_ms < 0:
            raise ValueError("Hold time must be finite and non-negative")
        if not math.isfinite(max_speed_deg_s) or max_speed_deg_s < 0:
            raise ValueError("Maximum joint speed must be finite and non-negative (0 disables)")
        self.hold_ms = hold_ms
        self.max_speed_rad_s = math.radians(max_speed_deg_s)
        # The commanded pose survives recentering and gaps: the robot stays where it is.
        self.commanded = None
        self.commanded_ms = None
        self.model = ArmModel(config)
        self.side = side
        self.use_filtered = use_filtered
        self.gain = gain
        self.timestamp_ms = None
        self.recenter()

    def recenter(self):
        self.neutral_wrist = None
        self.previous_joints = None
        self.last_solved = None

    def update(self, frame):
        timestamp = frame["timestamp_ms"]
        if not math.isfinite(timestamp) or (
            self.timestamp_ms is not None and timestamp <= self.timestamp_ms
        ):
            raise ValueError("Expected finite, increasing capture timestamps")
        self.timestamp_ms = timestamp
        result = {
            "timestamp_ms": timestamp,
            "simulation_only": True,
            "geometry_verified": False,
            "hardware_enabled": False,
            "reason": "depth_unavailable",
            "translation_gain": self.gain,
            "robot_target_m": None,
            "preview_joint_angles_rad": None,
            "preview_motor_angles_rad": None,
            "target_source": None,
            "held_ms": None,
            "solved_joint_angles_rad": None,
            "speed_limited": False,
        }
        if frame.get("units") != "m" or frame.get("coordinate_frame") != "d455_color_optical":
            self.last_solved = None
            return dict(result, reason="unsupported_coordinate_frame")
        wrist, target_source, reason = self._wrist(frame)
        if wrist is None:
            return self._hold(result, reason)
        if self.neutral_wrist is None:
            self.neutral_wrist = wrist.copy()

        delta = [current - neutral for current, neutral in zip(wrist, self.neutral_wrist)]
        config = self.model.config
        target = [
            origin + self.gain * sum(axis * motion for axis, motion in zip(row, delta))
            for origin, row in zip(
                config["origin_target_m"],
                config["camera_delta_to_robot"],
            )
        ]
        if not all(math.isfinite(value) for value in target):
            return dict(result, reason="invalid_target")
        solution = self.model.solve(target, self.previous_joints)
        angles = solution["joints_rad"]
        motor_angles = None
        if solution["valid"]:
            self.previous_joints = angles
            angles = dict(zip(ARM_JOINTS, angles))
            motor_angles = {f"{MOTOR_IDS[joint]:03d}": angle for joint, angle in angles.items()}
        output = dict(
            result,
            reason=solution["reason"],
            robot_target_m=target,
            preview_joint_angles_rad=angles,
            preview_motor_angles_rad=motor_angles,
            target_source=target_source,
        )
        # Only a solved target is worth holding; an unreachable one is not.
        self.last_solved = output if solution["valid"] else None
        return self._limit(output) if solution["valid"] else output

    def _limit(self, output):
        """Move each commanded joint toward the solved pose at no more than the speed limit."""
        solved = output["preview_joint_angles_rad"]
        timestamp = output["timestamp_ms"]
        commanded = dict(solved)
        limited = False
        if self.max_speed_rad_s > 0 and self.commanded is not None:
            dt = min(MAX_LIMIT_STEP_S, (timestamp - self.commanded_ms) / 1000)
            step = self.max_speed_rad_s * dt
            for joint, goal in solved.items():
                previous = self.commanded[joint]
                commanded[joint] = previous + max(-step, min(step, goal - previous))
                limited |= abs(commanded[joint] - goal) > 1e-12
        self.commanded, self.commanded_ms = commanded, timestamp
        motors = {f"{MOTOR_IDS[joint]:03d}": angle for joint, angle in commanded.items()}
        return dict(output, preview_joint_angles_rad=commanded, preview_motor_angles_rad=motors,
                    solved_joint_angles_rad=solved, speed_limited=limited)

    def _wrist(self, frame):
        """Return (wrist relative to shoulder, source, failure reason)."""
        raw = frame.get("arms", {}).get(self.side, {})
        if raw.get("valid") is True:
            source = raw
            if self.use_filtered:
                source = frame.get("stabilized", {}).get("arms", {}).get(self.side, {})
                if source.get("valid") is not True:
                    return None, None, "filtered_geometry_unavailable"
            wrist = source.get("wrist_relative_shoulder_m")
            if not isinstance(wrist, list) or len(wrist) != 3 or not all(
                type(value) in (int, float) and math.isfinite(value) for value in wrist
            ):
                return None, None, "invalid_wrist_position"
            return wrist, "arm", None
        # The target needs only shoulder and wrist. When just the elbow lacks depth,
        # use them directly; other failures (e.g. implausible segments) stay rejected.
        if raw.get("reason") != "joint_depth_unavailable":
            return None, None, "depth_unavailable"
        raw_points = frame.get("points", {})
        names = (f"{self.side}_Shoulder", f"{self.side}_Wrist")
        if any(_xyz(raw_points.get(name)) is None for name in names):
            return None, None, "depth_unavailable"
        points = raw_points
        if self.use_filtered:
            points = frame.get("stabilized", {}).get("points", {})
        shoulder, wrist = (_xyz(points.get(name)) for name in names)
        if shoulder is None or wrist is None:
            return None, None, "filtered_geometry_unavailable"
        wrist = [w - s for w, s in zip(wrist, shoulder)]
        low, high = SHOULDER_WRIST_RANGE_M
        if not low <= math.hypot(*wrist) <= high:
            return None, None, "depth_unavailable"
        return wrist, "shoulder_wrist", None

    def _hold(self, result, reason):
        last = self.last_solved
        if last is not None:
            held = result["timestamp_ms"] - last["timestamp_ms"]
            if held <= self.hold_ms:
                return self._limit(dict(last, timestamp_ms=result["timestamp_ms"], reason="held",
                                        target_source="held", held_ms=held))
        self.last_solved = None
        return dict(result, reason=reason)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recording", type=Path, help="Path to a .human-arm.jsonl recording")
    parser.add_argument("--side", choices=("Right", "Left"), default="Right")
    parser.add_argument("--filtered", action="store_true", help="Use recorded stabilized arm geometry")
    parser.add_argument("--gain", type=float, default=DEFAULT_GAIN, help="Scale wrist displacement in the preview")
    parser.add_argument("--hold-ms", type=float, default=DEFAULT_HOLD_MS,
                        help="Keep the last solved target through depth gaps up to this long (0 disables)")
    parser.add_argument("--max-speed-deg-s", type=float, default=DEFAULT_MAX_SPEED_DEG_S,
                        help="Limit each previewed joint to this speed (0 disables)")
    args = parser.parse_args()
    try:
        preview = WristRetargetPreview(args.side, args.filtered, args.gain, hold_ms=args.hold_ms,
                                       max_speed_deg_s=args.max_speed_deg_s)
    except ValueError as exc:
        parser.error(str(exc))
    with args.recording.open() as recording:
        for line_number, line in enumerate(recording, start=1):
            if not line.strip():
                continue
            try:
                result = preview.update(json.loads(line))
            except (ValueError, KeyError, TypeError, AttributeError) as exc:
                parser.error(f"{args.recording}:{line_number}: {exc}")
            print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()
