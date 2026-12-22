import copy
import math
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from elbow_geometry import ElbowGeometry, circle_point, measured
from elbow_presence import angle, JOINTS
from replay_geometry import audit


def points(hidden=False, wrist=(.30, .25, 1.2)):
    result = {}
    for key, (x, y, z) in zip(JOINTS, ((0, 0, 1.2), (.30, 0, 1.2), wrist)):
        result[key] = dict(visible=True, valid=True, valid_fraction=1., spread_m=.001,
                           X_m=x, Y_m=y, Z_m=z, image_x=x + .4, image_y=y + .4,
                           image_issue="ok")
    result["Left_Shoulder"] = dict(image_x=.1, image_y=.4)
    if hidden:
        del result["Right_Elbow"]
    return result


class GeometryTests(unittest.TestCase):
    def setUp(self):
        self.estimator = ElbowGeometry()
        for i in range(21):
            observed = self.estimator.update(i * 50, points())
        self.assertEqual(observed["reason"], "measured")

    def test_two_sphere_intersection_uses_prior_side(self):
        for sign in (-1, 1):
            e = circle_point((0, 0, 1), (.4, 0, 1), .25, .25, (0, sign * .2, 0))
            self.assertAlmostEqual(e[0], .2)
            self.assertAlmostEqual(e[1], sign * .15)
            self.assertEqual(e[2], 1)
        for reach in (0, .5, .7):
            self.assertIsNone(circle_point((0, 0, 1), (reach, 0, 1), .25, .25, (0, .1, 0)))
        self.assertIsNone(circle_point((0, 0, 1), (.4, 0, 1), .25, .25, (.2, 0, 0)))

    def test_moving_wrist_respects_lengths_angle_and_no_feedback(self):
        before = list(self.estimator.quality.history)
        pts = points(hidden=True, wrist=(.32, .25, 1.2))
        saved = copy.deepcopy(pts)
        s, _, w = measured(pts)
        for t in (1100, 1200, 1350):
            r = self.estimator.update(t, pts)
            self.assertEqual(r["reason"], "candidate")
            self.assertEqual(r["age_ms"], t - 1000)
            self.assertAlmostEqual(math.dist(s, r["xyz_m"]), .30 * r["scale"])
            self.assertAlmostEqual(math.dist(w, r["xyz_m"]), .25 * r["scale"])
            self.assertAlmostEqual(angle((s, r["xyz_m"], w)), r["degrees"])
            self.assertLess(r["degrees"], 90)
        self.assertEqual(self.estimator.update(1351, pts)["reason"], "expired")
        self.assertEqual(list(self.estimator.quality.history), before)
        self.assertEqual(saved, pts)

    def test_overlapping_depth_cannot_choose_the_elbow(self):
        pts = points()
        pts["Right_Elbow"].update(image_y=.65, Z_m=.1)
        r = self.estimator.update(1050, pts)
        self.assertEqual(r["reason"], "candidate")
        self.assertAlmostEqual(r["degrees"], 90)
        self.assertAlmostEqual(r["xyz_m"][2], 1.2)

    def test_no_estimate_after_missing_endpoint_clock_reset_or_jump(self):
        self.assertEqual(self.estimator.update(1050, points(True, (.9, 0, 1)))["reason"], "motion")
        pts = points(True)
        pts["Right_Wrist"]["Z_m"] = math.nan
        self.assertEqual(self.estimator.update(1100, pts)["reason"], "endpoints")
        self.assertEqual(self.estimator.update(1150, points(True))["reason"], "no_anchor")
        self.assertEqual(self.estimator.update(1150, points())["reason"], "clock_gap")
        self.assertFalse(self.estimator.quality.history)
        with self.assertRaises(ValueError):
            self.estimator.update(math.nan, points())

    def test_hidden_measurement_changes_reference_only(self):
        rows = [dict(timestamp_ms=i * 50, points=points()) for i in range(33)]
        _, _, errors = audit(rows)
        self.assertEqual(len(errors), 3)
        changed = copy.deepcopy(rows)
        changed[30]["points"]["Right_Elbow"]["X_m"] += .05
        _, _, after = audit(changed)
        self.assertAlmostEqual(after[0]["geometry_mm"], 50)
        self.assertAlmostEqual(errors[0]["geometry_mm"], 0)
        self.assertEqual(after[1:], errors[1:])
