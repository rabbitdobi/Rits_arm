import io
import json
import random
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import arm_model
import fit_model as fm
from test_lock_pose import LIMITS, Bus
from xm430_arm_demo import DemoError

# An arm that differs from every guess in the program.
TRUE = dict(upper=.137, fore=.128, hand=.238, shoulder=.131, elbow_radius=.032, wrist_radius=.034,
            level=2.5, straight=-6.0, wrist=1.0)
V = [TRUE[n] for n in fm.NAMES]
ELBOW_WRIST = {"tips": [(1500, 3950), (1700, 3700), (1950, 3900), (2200, 3500), (2400, 3200), (2600, 3050)],
               "wrist": [(1900, 2900), (2400, 2700)]}


def touching(part, elbow, wrist):
    """Lower the shoulder until the part touches the table."""
    low, high = 700, 2100
    while high - low > .01:
        middle = (low + high) / 2
        low, high = (low, middle) if fm.height(V, part, {2: middle, 3: elbow, 4: wrist}) > 0 else (middle, high)
    return {1: 1450, 2: round(high), 3: elbow, 4: wrist}


def touches(noise=3, seed=0):
    rng = random.Random(seed)
    return [(part, {m: v + rng.randint(-noise, noise) for m, v in touching(part, e, w).items()})
            for part, poses in ELBOW_WRIST.items() for e, w in poses]


def ruler(error=.002):
    return {n: TRUE[n] + (error if i % 2 else -error) for i, n in enumerate(fm.RULER)}


class FitTests(unittest.TestCase):
    def test_finds_an_unknown_arm(self):
        for seed in range(5):
            ok, values, lines = fm.verdict(touches(seed=seed), ruler())
            self.assertTrue(ok, "\n".join(lines))
            model = arm_model.ArmModel(**values)
            truth = arm_model.ArmModel(**TRUE)
            for pose in ({2: 1480, 3: 2480, 4: 3000}, {2: 1700, 3: 2300, 4: 3400}, {2: 1950, 3: 2300, 4: 3600}):
                self.assertAlmostEqual(model.height(pose), truth.height(pose), delta=.008)
                self.assertAlmostEqual(model.points(pose)["palm"][0], truth.points(pose)["palm"][0], delta=.012)

    def test_the_guesses_were_not_good_enough_for_it(self):
        pose = {2: 1480, 3: 2480, 4: 3000}
        self.assertGreater(abs(arm_model.ArmModel().height(pose) - arm_model.ArmModel(**TRUE).height(pose)), .012)

    def test_fit_and_model_use_the_same_geometry(self):
        m = arm_model.ArmModel(**TRUE)
        for part, pose in touches(noise=0):
            at = m.points(pose)[part][1] - (TRUE["wrist_radius"] if part == "wrist" else 0)
            self.assertAlmostEqual(at, 0, delta=.002)

    def test_two_lengths_are_enough_for_the_height(self):
        for seed in range(5):
            r = {n: v for n, v in ruler().items() if n in fm.NEEDED}
            ok, values, lines = fm.verdict(touches(seed=seed), r)
            self.assertTrue(ok, "\n".join(lines))
            for pose in ({2: 1480, 3: 2480, 4: 3000}, {2: 1700, 3: 2300, 4: 3400}):
                self.assertAlmostEqual(arm_model.ArmModel(**values).height(pose), arm_model.ArmModel(**TRUE).height(pose),
                                       delta=.010)

    def test_a_wrong_touch_or_length_is_noticed(self):
        wrong = touches()
        part, pose = wrong[2]
        wrong[2] = part, {**pose, 2: pose[2] + 150}          # 13 deg up: not on the table
        self.assertFalse(fm.verdict(wrong, ruler())[0])
        for name in ("upper", "fore"):
            ok, _, lines = fm.verdict(touches(), {**ruler(0), name: TRUE[name] - .04})
            self.assertFalse(ok)
            self.assertIn("contradict the ruler", "\n".join(lines))

    def session(self, keys, lengths=("23.8", "", "25.4", "23,8", "23.7", "13.7", "13.6", "13.1", "13.0", "")):
        bus, made = Bus(), touches()
        bus.over = True
        lengths = iter(lengths)              # a slip, then 23.8 and 25.4 differ: both again; forearm skipped

        def key(_):
            k = next(keys)
            if isinstance(k, int):
                bus.pose = dict(made[k][1])
                return None
            return k
        out = io.StringIO()
        with tempfile.TemporaryDirectory() as d, redirect_stdout(out):
            path = Path(d) / "c" / "arm_model.json"
            try:
                result = fm.run(bus, LIMITS, lambda _: next(lengths), key, path, bench=None)
            except StopIteration:
                result = None
            return result, out.getvalue(), arm_model.ArmModel.load(path)

    def test_guided_session(self):
        keys = [k for i in range(8) for k in (i, "t" if i < 6 else "w")]
        result, text, model = self.session(iter(["f", *keys, "f"]))
        self.assertEqual(result, 0, text)
        self.assertIn("8 touches are needed", text)
        self.assertIn("differ too much", text)
        self.assertTrue(model.measured)
        self.assertAlmostEqual(model.hand, TRUE["hand"], delta=.005)

    def test_bad_session_saves_nothing(self):
        keys = [k for i in range(8) for k in (i, "t" if i < 6 else "w")]
        keys[-1] = "t"                                       # wrist touch called fingertips
        result, text, model = self.session(iter([*keys, 7, "w", "f"]))
        self.assertIsNone(result)
        self.assertIn("NOT good enough", text)
        self.assertFalse(model.measured)

    def test_lab_measurement(self):
        data = json.loads(arm_model.BENCH.read_text())
        parts = [(t["part"], {int(m): v for m, v in t["pose"].items()}) for t in data["touches"]]
        model = arm_model.ArmModel(**data["values"])
        for part, pose in parts:
            self.assertAlmostEqual(model.height(pose), 0, delta=.003, msg=(part, pose))
        ok, values, lines = fm.verdict(parts, data["ruler"])        # the tool itself accepts these touches
        self.assertTrue(ok, "\n".join(lines))
        for pose in ({2: 1700, 3: 2450, 4: 3400}, {2: 1950, 3: 2350, 4: 3600}):
            self.assertAlmostEqual(arm_model.ArmModel(**values).height(pose), model.height(pose), delta=.008)
        self.assertGreater(model.height({2: 1666, 3: 2059, 4: 3968}), .008)     # 17:07, just before the touch
        self.assertLess(model.height({2: 1879, 3: 2342, 4: 4047}), -.02)        # 17:01, pressed, fingers bent

    def test_use_the_lab_measurement(self):
        bus = Bus()
        bus.over = True
        with tempfile.TemporaryDirectory() as d, redirect_stdout(io.StringIO()):
            path = Path(d) / "arm_model.json"
            self.assertEqual(fm.run(bus, LIMITS, lambda _: "1", path=path), 0)
            model = arm_model.ArmModel.load(path)
        self.assertTrue(model.measured)
        self.assertAlmostEqual(model.hand, .2624, places=3)

    def test_needs_a_loose_arm_over_the_top(self):
        bus = Bus()
        with self.assertRaisesRegex(DemoError, "over the top"):
            bus.over = False
            fm.run(bus, LIMITS)
        bus.over, bus.torque[2] = True, 1
        with self.assertRaisesRegex(DemoError, "still locked"):
            fm.run(bus, LIMITS)


if __name__ == "__main__":
    unittest.main()
