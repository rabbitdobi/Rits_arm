import math
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from arm_retarget_replay import WristRetargetPreview
from main import parse_args


def frame(timestamp, wrist):
    return {
        "timestamp_ms": timestamp,
        "units": "m",
        "coordinate_frame": "d455_color_optical",
        "arms": {"Right": {"valid": wrist is not None, "wrist_relative_shoulder_m": wrist}},
    }


def with_points(base, shoulder, wrist):
    def point(xyz):
        if xyz is None:
            return {"valid": False, "X_m": None, "Y_m": None, "Z_m": None}
        return {"valid": True, "X_m": xyz[0], "Y_m": xyz[1], "Z_m": xyz[2]}

    base["arms"]["Right"]["reason"] = "joint_depth_unavailable"
    base["points"] = {
        "Right_Shoulder": point(shoulder),
        "Right_Elbow": point(None),
        "Right_Wrist": point(wrist),
    }
    return base


class ArmRetargetTests(unittest.TestCase):
    def test_four_axes_solve_wrist_displacement_and_recenter(self):
        preview = WristRetargetPreview()
        neutral = preview.update(frame(0, [0, 0, 0]))
        moved = preview.update(frame(40, [0.02, 0.04, -0.06]))
        self.assertEqual(moved["reason"], "ok")
        motor_angles = moved["preview_motor_angles_rad"]
        self.assertEqual(list(motor_angles), ["001", "002", "003", "004"])
        self.assertEqual(list(motor_angles.values()), list(moved["preview_joint_angles_rad"].values()))
        self.assertNotEqual(motor_angles, neutral["preview_motor_angles_rad"])
        end = preview.model.forward(list(motor_angles.values()))[-1]
        self.assertLess(math.dist(end, moved["robot_target_m"]), 1e-7)
        preview.recenter()
        centered = preview.update(frame(80, [0.02, 0.04, -0.06]))
        self.assertEqual(centered["robot_target_m"], neutral["robot_target_m"])

    def test_raw_depth_loss_clears_preview_outputs_even_with_filtered_geometry(self):
        preview = WristRetargetPreview(use_filtered=True, hold_ms=0)
        valid = frame(0, [0, 0, 0])
        valid["stabilized"] = {"arms": valid["arms"]}
        self.assertEqual(preview.update(valid)["reason"], "ok")
        missing = frame(40, None)
        missing["stabilized"] = valid["stabilized"]
        result = preview.update(missing)
        self.assertEqual(result["reason"], "depth_unavailable")
        self.assertIsNone(result["robot_target_m"])
        self.assertIsNone(result["preview_motor_angles_rad"])
        self.assertFalse(result["hardware_enabled"])

    def test_short_depth_gap_holds_last_target_then_expires(self):
        preview = WristRetargetPreview(hold_ms=100)
        preview.update(frame(0, [0, 0, 0]))
        solved = preview.update(frame(40, [0.02, 0.0, 0.0]))
        held = preview.update(frame(100, None))
        self.assertEqual(held["reason"], "held")
        self.assertEqual(held["target_source"], "held")
        self.assertEqual(held["held_ms"], 60)
        self.assertEqual(held["timestamp_ms"], 100)
        self.assertEqual(held["preview_motor_angles_rad"], solved["preview_motor_angles_rad"])
        self.assertFalse(held["hardware_enabled"])
        expired = preview.update(frame(141, None))
        self.assertEqual(expired["reason"], "depth_unavailable")
        self.assertIsNone(expired["preview_motor_angles_rad"])
        # Once expired, a later gap is not bridged by the stale target.
        self.assertEqual(preview.update(frame(150, None))["reason"], "depth_unavailable")

    def test_unreachable_target_is_not_held(self):
        preview = WristRetargetPreview(gain=1.0)
        preview.update(frame(0, [0, 0, 0]))
        far = preview.update(frame(40, [5.0, 5.0, 5.0]))
        self.assertNotEqual(far["reason"], "ok")
        self.assertEqual(preview.update(frame(80, None))["reason"], "depth_unavailable")

    def test_elbow_depth_hole_uses_shoulder_and_wrist(self):
        preview = WristRetargetPreview(hold_ms=0)
        expected = preview.update(frame(0, [0.0, 0.3, 0.1]))
        fallback = with_points(frame(40, None), shoulder=[0.1, -0.2, 0.8], wrist=[0.1, 0.1, 0.9])
        result = preview.update(fallback)
        self.assertEqual(result["reason"], "ok")
        self.assertEqual(result["target_source"], "shoulder_wrist")
        for got, want in zip(result["robot_target_m"], expected["robot_target_m"]):
            self.assertAlmostEqual(got, want)

    def test_fallback_rejects_missing_wrist_and_implausible_geometry(self):
        preview = WristRetargetPreview(hold_ms=0)
        preview.update(frame(0, [0.0, 0.3, 0.1]))
        missing = with_points(frame(40, None), shoulder=[0.1, -0.2, 0.8], wrist=None)
        self.assertEqual(preview.update(missing)["reason"], "depth_unavailable")
        too_far = with_points(frame(80, None), shoulder=[0.1, -0.2, 0.8], wrist=[0.1, 0.1, 2.5])
        self.assertEqual(preview.update(too_far)["reason"], "depth_unavailable")
        bad_segments = with_points(frame(120, None), shoulder=[0.1, -0.2, 0.8], wrist=[0.1, 0.1, 0.9])
        bad_segments["arms"]["Right"]["reason"] = "implausible_segment_length"
        self.assertEqual(preview.update(bad_segments)["reason"], "depth_unavailable")

    def test_speed_limit_bounds_each_joint_and_converges(self):
        preview = WristRetargetPreview(max_speed_deg_s=90)
        start = preview.update(frame(0, [0, 0, 0]))["preview_joint_angles_rad"]
        big = [0.2, 0.3, -0.3]
        first = preview.update(frame(40, big))
        self.assertTrue(first["speed_limited"])
        for joint, angle in first["preview_joint_angles_rad"].items():
            self.assertLessEqual(abs(math.degrees(angle - start[joint])), 90 * 0.04 + 1e-9)
        self.assertEqual(list(first["preview_motor_angles_rad"].values()),
                         list(first["preview_joint_angles_rad"].values()))
        solved = first["solved_joint_angles_rad"]
        result = first
        for step in range(2, 60):
            result = preview.update(frame(40 * step, big))
        self.assertFalse(result["speed_limited"])
        for joint, angle in result["preview_joint_angles_rad"].items():
            self.assertAlmostEqual(angle, solved[joint])

    def test_speed_limit_does_not_credit_long_gaps(self):
        preview = WristRetargetPreview(max_speed_deg_s=90, hold_ms=0)
        start = preview.update(frame(0, [0, 0, 0]))["preview_joint_angles_rad"]
        preview.update(frame(40, None))
        resumed = preview.update(frame(5000, [0.2, 0.3, -0.3]))
        self.assertTrue(resumed["speed_limited"])
        for joint, angle in resumed["preview_joint_angles_rad"].items():
            self.assertLessEqual(abs(math.degrees(angle - start[joint])), 90 * 0.1 + 1e-9)

    def test_held_frames_keep_moving_toward_held_target(self):
        preview = WristRetargetPreview(max_speed_deg_s=30)
        preview.update(frame(0, [0, 0, 0]))
        moving = preview.update(frame(40, [0.2, 0.3, -0.3]))
        held = preview.update(frame(80, None))
        self.assertEqual(held["reason"], "held")
        self.assertEqual(held["solved_joint_angles_rad"], moving["solved_joint_angles_rad"])
        self.assertNotEqual(held["preview_joint_angles_rad"], moving["preview_joint_angles_rad"])

    def test_zero_speed_disables_limit(self):
        preview = WristRetargetPreview(max_speed_deg_s=0)
        preview.update(frame(0, [0, 0, 0]))
        result = preview.update(frame(40, [0.2, 0.3, -0.3]))
        self.assertFalse(result["speed_limited"])
        self.assertEqual(result["preview_joint_angles_rad"], result["solved_joint_angles_rad"])

    def test_live_flag_enables_body_tracking(self):
        options = parse_args(["--realsense", "--arm-retarget"])
        self.assertTrue(options.arm_tracking)
        self.assertTrue(options.arm_retarget)
