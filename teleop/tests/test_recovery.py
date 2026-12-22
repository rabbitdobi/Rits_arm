import json
import unittest
from test_arm_mirror import IdentityElbow, Rig, world, hide_wrist, COUNTS_PER_DEG
from elbow_recovery import ElbowRecovery, reach_angle


def overlap(angle=68):
    frame = world(angle)
    pts = frame["human_arm"]["points"]
    pts["Left_Shoulder"] = {}
    for name, x in zip(
        ("Right_Shoulder", "Left_Shoulder", "Right_Elbow", "Right_Wrist"),
        (0.3, 0.7, 0.1, 0.11),
    ):
        pts[name].update(image_x=x, image_y=0.4)
    return frame


class RecoveryTests(IdentityElbow):
    def rig(self, active=True):
        return Rig(
            joints=(2, 3), speed_deg=90, recover_elbow=active, audit_overlap=True
        ).run([world(60)] * 35, dt=0.05)

    def test_evidence_and_timeout(self):
        r = self.rig()
        last = r.c.joint_good["elbow"]
        r.run([overlap()], dt=0.05)
        self.assertIsNone(r.c.recovered)
        r.run([overlap()], dt=0.05)
        self.assertIsNotNone(r.c.recovered)
        self.assertGreater(r.state[3], 2048)
        self.assertLessEqual(r.state[3] - 2048, 30 * 0.05 * COUNTS_PER_DEG)
        event = json.loads(r.lines[-1])
        self.assertIsNone(event["raw"]["elbow"])
        self.assertEqual(event["verdict"]["elbow"], "overlap_estimate")
        r.run([overlap()] * 8, dt=0.05)
        self.assertIsNone(r.c.recovered)
        self.assertEqual(last, r.c.joint_good["elbow"])
        self.assertAlmostEqual(r.c.filters["elbow"].value, 60)
        r.run([world(60)] * 10, dt=0.05)
        self.assertEqual(r.state[3], 2048)

    def test_audit_only(self):
        r = self.rig(False).run([overlap()] * 3, dt=0.05)
        self.assertIsNotNone(r.c.recovered)
        self.assertEqual(r.state[3], 2048)

    def test_missing_depth_and_large_changes(self):
        f = overlap()
        f["human_arm"]["points"]["Right_Wrist"]["valid"] = False
        for bad in (f, hide_wrist(overlap()), overlap(120)):
            r = self.rig().run([bad] * 4, dt=0.05)
            self.assertIsNone(r.c.recovered)
            self.assertEqual(r.state[3], 2048)

    def test_invalid_mode(self):
        for kw in (
            dict(joints=(3,)),
            dict(joints=(2, 3), robot_zero={2: 2048, 3: 2048, 4: 2048}),
        ):
            with self.assertRaises(ValueError):
                Rig(recover_elbow=True, **kw)

    def test_geometry(self):
        p = world(60)["human_arm"]["points"]
        self.assertAlmostEqual(reach_angle([(0.28, 0.25)] * 20, p), 60)
        self.assertIsNone(reach_angle([(0.1, 0.1)] * 20, p))
        self.assertIsNone(reach_angle([], p))
        q = ElbowRecovery()
        q.observe(0, 12, world(12)["human_arm"]["points"])
        self.assertIsNone(q.near_extension(p, 12, 12, 12))
        self.assertEqual(
            q.near_extension(world(13)["human_arm"]["points"], 12, 13, 14), 13
        )
