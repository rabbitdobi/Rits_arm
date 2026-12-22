import math
import unittest
from test_arm_mirror import Rig, world, COUNTS_PER_DEG as C
from torso_heading import torso_yaw


def pose(body, local=0, hip=None):
    f = world(60, raise_deg=-20, yaw_deg=body + local)
    p = f["human_arm"]["world_points"]
    for joint, width, yaw in [
        ("Shoulder", 0.33, body),
        ("Hip", 0.2, body if hip is None else hip),
    ]:
        origin = p.setdefault("Right_" + joint, dict(x=0, z=0, visibility=1))
        a = math.radians(yaw)
        p["Left_" + joint] = dict(
            x=origin["x"] + width * math.cos(a),
            z=origin["z"] + width * math.sin(a),
            visibility=1,
        )
    return f


class TorsoTests(unittest.TestCase):
    def rig(self, weight):
        return Rig(
            joints=(1, 3), torso_compensation=weight, range_deg=60, speed_deg=90
        ).run([pose(-15)] * 18)

    def test_rotating_chair(self):
        for weight in (0, 0.5, 1):
            r = self.rig(weight)
            for yaw in range(-15, 26):
                r.run([pose(yaw)])
            r.run([pose(25)] * 90)
            self.assertAlmostEqual((r.state[1] - 2048) / C, 40 * (1 - weight), delta=1)

    def test_local_turn(self):
        for direction in (-1, 1):
            r = self.rig(1)
            for i in range(31):
                r.run([pose(-15 + i, direction * i)])
            r.run([pose(15, direction * 30)] * 90)
            self.assertAlmostEqual((r.state[1] - 2048) / C, 30 * direction, delta=1)

    def test_missing_hip_holds_base(self):
        r = self.rig(1)
        lost = world(25, raise_deg=-20, yaw_deg=40)
        r.run([lost] * 28)
        self.assertEqual(r.state[1], 2048)
        self.assertNotEqual(r.state[3], 2048)
        self.assertEqual(r.c.state, "LIVE")
        r.run([pose(25, 0)] * 30)
        self.assertEqual(r.state[1], 2048)

    def test_malformed(self):
        for angle in [-160, 135, float("nan")]:
            self.assertIsNone(torso_yaw(pose(angle)["human_arm"]["world_points"]))
        self.assertIsNone(torso_yaw(pose(-20, hip=25)["human_arm"]["world_points"]))
        p = pose(30)["human_arm"]["world_points"]
        p["Left_Hip"]["visibility"] = 0.1
        self.assertIsNone(torso_yaw(p))

    def test_invalid_weight(self):
        for w in [-1, 1.1, float("nan")]:
            with self.assertRaises(ValueError):
                self.rig(w)
        with self.assertRaises(ValueError):
            Rig(joints=(3,), torso_compensation=1)

    def test_first_reliable_torso_becomes_neutral(self):
        r = Rig(joints=(1, 3), torso_compensation=0.5).run([world(60)] * 18)
        self.assertEqual(r.c.state, "LIVE")
        self.assertIsNone(r.c.zero["base"])
        r.run([pose(35, 15)] * 24)
        self.assertAlmostEqual(r.c.zero["base"], 32.5)
        self.assertEqual(r.state[1], 2048)

    def test_default_camera_mode_and_logging(self):
        import json

        f = pose(30, 10)
        for w in (0, 0.5, 1):
            r = Rig(joints=(1, 3), torso_compensation=w).run([f] * 18)
            record = json.loads(r.lines[-1])
            self.assertEqual(record["skeleton"]["base"], 40)
            self.assertEqual(record["raw"]["base"], 40 - 30 * w)
            self.assertEqual("torso_yaw" in record, bool(w))

    def test_tracker_rejects_stale_and_ambiguous(self):
        from torso_heading import TorsoTracker

        tracker = TorsoTracker()
        self.assertAlmostEqual(
            tracker.update(pose(20)["human_arm"]["world_points"], 0), 20
        )
        self.assertIsNone(tracker.update({}, 0.05))
        self.assertAlmostEqual(
            tracker.update(pose(-35)["human_arm"]["world_points"], 0.5), -35
        )

    def test_cli_validation(self):
        from linux_teleop import arguments
        from unittest.mock import patch
        import contextlib, io

        for v in ("nan", "-1", "1.01", "0.5"):
            with patch(
                "sys.argv",
                ["demo", "mirror", "--arm-port", "fake", "--torso-compensation", v],
            ), contextlib.redirect_stderr(io.StringIO()):
                if v == "0.5":
                    self.assertEqual(arguments().torso_compensation, 0.5)
                else:
                    with self.assertRaises(SystemExit):
                        arguments()
