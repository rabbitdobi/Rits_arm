import unittest
from test_arm_mirror import Rig, world, hide_wrist
from mirror_depth_quality import BoneQuality, damp_elbow


class QualityTests(unittest.TestCase):
    def test_learn_only_when_allowed(self):
        q = BoneQuality()
        points = world(60)["human_arm"]["points"]
        for _ in range(30):
            self.assertEqual(q.inspect(points, False), "warming")
        self.assertFalse(q.history)
        for _ in range(20):
            q.inspect(points, True)
        self.assertEqual(q.inspect(points, False), "ok")
        points["Right_Wrist"]["X_m"] += 0.26
        self.assertEqual(q.inspect(points, False), "length")
        self.assertEqual(len(q.history), 20)

    def test_bad_inputs(self):
        for key, val, reason in [
            ("X_m", float("nan"), "invalid_xyz"),
            ("valid_fraction", 0.2, "depth_edge"),
            ("spread_m", None, "depth_edge"),
            ("visible", False, "invisible"),
            ("valid", False, "no_depth"),
        ]:
            points = world(50)["human_arm"]["points"]
            points["Right_Wrist"][key] = val
            q = BoneQuality()
            self.assertEqual(q.inspect(points, True), reason)
            self.assertFalse(q.history)

    def test_damping(self):
        self.assertAlmostEqual(damp_elbow(10, 30, 0.05, "length"), 25)
        self.assertEqual(damp_elbow(10, 30, 0.05, "ok"), 30)
        self.assertEqual(damp_elbow(10, 30, 0.2, "length"), 30)
        self.assertEqual(damp_elbow(None, 30, 0.05, "length"), 30)

    def test_shadow_never_commands(self):
        r = Rig(joints=(2, 3), audit_overlap=True).run([world(60)] * 30)
        self.assertEqual(r.c.state, "LIVE")
        f = world(60)
        pts = f["human_arm"]["points"]
        pts["Left_Shoulder"] = {}
        for n, x in [
            ("Right_Shoulder", 0.3),
            ("Left_Shoulder", 0.7),
            ("Right_Elbow", 0.1),
            ("Right_Wrist", 0.11),
        ]:
            pts[n].update(image_x=x, image_y=0.4)
        before = r.state[3]
        r.run([f] * 5)
        self.assertIsNotNone(r.c.shadow_elbow)
        self.assertEqual(r.state[3], before)
        self.assertNotIn("elbow", r.c.source)
        r.run([hide_wrist(f)])
        self.assertIsNone(r.c.shadow_elbow)

    def test_step_response(self):
        def response(guard, suspect):
            r = Rig(depth_guard=guard).run([world(45)] * 30, dt=0.05)
            start = r.c.filters["elbow"].value
            frame = world(65)
            if suspect:
                frame["human_arm"]["points"]["Right_Wrist"]["spread_m"] = 0.06
            values = []
            for _ in range(30):
                r.run([frame], dt=0.05)
                values.append(r.c.filters["elbow"].value)
            return [
                next(
                    i
                    for i, v in enumerate(values)
                    if v >= start + (values[-1] - start) * fraction
                )
                for fraction in (0.5, 0.9)
            ]

        self.assertEqual(response(True, False), response(False, False))
        for baseline, guarded in zip(response(False, True), response(True, True)):
            self.assertLessEqual(guarded, baseline + 2)   # 0.1 s at this 20 fps
