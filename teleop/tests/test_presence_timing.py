import copy
import sys
import unittest
from pathlib import Path

from test_arm_mirror import world
from test_hand_link import FakePort, frame, HandLink

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "vision"))
from elbow_presence import PresenceAudit, JOINTS


def sample(t, degrees=80, weak=False):
    arm = world(degrees, yaw_deg=60)["human_arm"]
    arm["timestamp_ms"] = t
    pts = arm["points"]
    pts["Left_Shoulder"] = dict(predicted_image_x=.2, predicted_image_y=.4)
    for name, x, y in zip(JOINTS, (.5, .68, .75), (.4, .4, .18)):
        pts[name].update(predicted_image_x=x, predicted_image_y=y, image_issue="ok",
                         valid_fraction=1, spread_m=.005, visibility=.95, presence=.9)
    if weak:
        pts["Right_Elbow"].update(visible=False, valid=False, image_issue="low_presence",
                                  presence=.5, X_m=None, Y_m=None, Z_m=None)
    return arm


class AuditTests(unittest.TestCase):
    def setUp(self):
        self.audit = PresenceAudit()
        for t in range(0, 1000, 100):
            self.audit.update(sample(t))

    def test_hidden_elbow_never_reseeds_itself(self):
        before = list(self.audit.history)
        for t in (1000, 1100, 1200):
            result = self.audit.update(sample(t, 86, True))
            self.assertEqual(result["reason"], "candidate")
            self.assertAlmostEqual(result["degrees"], 83)
        self.assertEqual(self.audit.update(sample(1300, 86, True))["reason"], "expired")
        self.assertEqual(list(self.audit.history), before)

    def test_shadow_cannot_read_held_out_measurement_or_change_input(self):
        arm = sample(1000, 83, True)
        arm["weak_elbow_depth"] = dict(valid=True, X_m=12, Y_m=4, Z_m=15)
        saved = copy.deepcopy(arm)
        self.assertAlmostEqual(self.audit.update(arm)["degrees"], 81.5)
        self.assertEqual(arm, saved)

    def test_sensor_probe_goes_only_to_log_and_rejects_holes(self):
        import numpy as np

        arm = sample(1000, 84, True)
        raw = np.full((100, 100), 1000, dtype=np.uint16)
        def deproject(pixel, z):
            return [0, 0, z]
        good = self.audit.log_frame(arm, raw, .001, deproject)
        self.assertEqual(good["weak_elbow_depth"]["Z_m"], 1)
        self.assertNotIn("weak_elbow_depth", arm)
        self.assertNotIn("presence_audit", arm)
        self.assertFalse(arm["points"]["Right_Elbow"]["valid"])
        raw[40, 68] = 0
        bad = self.audit.log_frame(arm, raw, .001, deproject)
        self.assertEqual(bad["weak_elbow_depth"]["reason"], "center_hole")
        self.assertEqual(good["presence_audit"], bad["presence_audit"])

    def test_overlap_missing_depth_and_visibility_reject(self):
        for key, change in [("Right_Elbow", dict(predicted_image_x=.51)),
                            ("Right_Wrist", dict(valid=False)), ("Right_Shoulder", dict(spread_m=.2)),
                            ("Right_Elbow", dict(visibility=.5)), ("Right_Elbow", dict(presence=.2))]:
            self.audit.update(sample(900))
            arm = sample(1000, weak=True)
            arm["points"][key].update(change)
            self.assertNotIn("degrees", self.audit.update(arm))

    def test_reject_sudden_pose_change_with_still_endpoints(self):
        arm = sample(1000, 80, True)
        arm["world_points"] = sample(1000, 130)["world_points"]
        self.assertEqual(self.audit.update(arm)["reason"], "disagreement")


class TimedTests(unittest.TestCase):
    def setUp(self):
        self.hand = HandLink(FakePort(), timed_slew=True, steady=False,
                             wrist_cal=dict(palm=0, neutral=90, back=180))

    def move(self, i, t, digits=(0,) * 5, wrist=180, pause=False):
        self.hand.update(frame(i, digits, wrist), t, paused=pause)
        return self.hand.fingers[0], self.hand.wrist_value

    def test_bounded_rate_and_reacquisition(self):
        self.assertEqual(self.move(1, 0), (164, 96))
        self.assertEqual(self.move(2, .075), (140, 105))
        self.assertEqual(self.move(3, .275), (108, 117))
        self.assertEqual(self.move(4, .6), (92, 123))
        self.assertEqual(self.move(5, .7, pause=True), (92, 123))
        self.assertEqual(self.move(6, .8), (76, 129))

    def test_missing_channel_has_no_time_credit(self):
        self.move(1, 0)
        self.assertEqual(self.move(2, .1, digits=None), (164, 108))
        self.assertEqual(self.move(3, .2, wrist=None), (148, 108))
        self.assertEqual(self.move(4, .3), (116, 114))

    def test_stale_capture_and_old_frame_are_rejected(self):
        self.move(10, 0)
        self.move(9, .1)
        self.move(10, .2)
        self.assertEqual(self.hand.sent, 1)
        self.assertEqual(self.move(11, .3), (148, 102))

    def test_confirm_reversal_on_affected_finger_only(self):
        self.move(1, 0)
        self.move(2, .1)
        self.move(3, .2, (180, 0, 0, 0, 0))
        self.assertEqual(self.hand.fingers[:2], [132, 100])
        self.move(4, .3, (180, 0, 0, 0, 0))
        self.assertEqual(self.hand.fingers[:2], [164, 68])

    def test_step_response_with_94ms_packets(self):
        def response(timed):
            hand = HandLink(FakePort(), timed_slew=timed, steady=False,
                            wrist_cal=dict(palm=0, back=180, neutral=90))
            hand.update(frame(0, (180,) * 5, 90), 0.)
            times = []
            for n in range(1, 30):
                hand.update(frame(n * 94, (0,) * 5, 180), n * .094)
                times.append((n * 94, hand.fingers[0], hand.wrist_value))
            return next(t for t, f, w in times if f <= 18), next(t for t, f, w in times if w >= 171)

        self.assertEqual(response(False), (1034, 1316))
        self.assertEqual(response(True), (564, 752))
