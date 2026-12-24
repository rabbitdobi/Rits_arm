import io
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import menu
from xm430_arm_demo import HARDWARE_ERROR, PRESENT_POSITION, PRESENT_VOLTAGE, TORQUE_ENABLE

CABLE = {1: (1521, 2384), 3: (1500, 4095)}


def state(error=None, locked=False, volts=12.0, **pos):
    now = {1: 2000, 2: 834, 3: 1003, 4: 170, **{int(k[1:]): v for k, v in pos.items()}}
    return {m: dict(pos=p, error=0x20 if m == error else 0, torque=int(locked), volts=volts) for m, p in now.items()}


class MenuTests(unittest.TestCase):
    def use(self, keys, states):
        """Press keys; `states` is what the arm shows at each look (the last one repeats)."""
        keys, left, ran = iter(keys), list(states), []

        def look(_):
            return left.pop(0) if len(left) > 1 else left[0]
        out = io.StringIO()
        with tempfile.TemporaryDirectory() as d, redirect_stdout(out), \
                patch.object(menu.cable_limits, "load", return_value=CABLE):
            m = menu.Menu("p", lambda _: next(keys), lambda *a: ran.append(a) or 0, look, Path(d) / "c" / "menu.json")
            while m.once():
                pass
            self.saved = menu.load_wrist(m.settings)
        return ran, out.getvalue()

    def test_resting_arm_is_ready_although_the_elbow_is_outside_its_limit(self):
        ran, text = self.use(["1", "q"], [state()])
        self.assertEqual(ran, [("go-pose",)])
        self.assertIn("READY", text)

    def test_mirror_choices_and_saved_wrist(self):
        ran, _ = self.use(["2", "w", "180", "2", "3", "w", "abc", "q"], [state()])
        self.assertEqual(ran, [("mirror-hand", "--auto-start", "--fix-wrist", "0", "--guide"),
                               ("mirror-hand", "--auto-start", "--fix-wrist", "180", "--guide"),
                               ("mirror-hand", "--auto-start", "--fix-wrist", "10", "--twist-wrist", "90")])
        self.assertEqual(self.saved, 180)

    def test_error_and_lock_are_cleared_before_a_start(self):
        bad = state(error=2, locked=True)
        ran, _ = self.use(["1", "q"], [bad, bad, state(), state()])
        self.assertEqual(ran, [("reboot-motors",), ("go-pose",)])

    def test_locked_arm_goes_on_without_release(self):
        ran, text = self.use(["2", "1", "q"], [state(locked=True, volts=10.8)])
        self.assertEqual([r[0] for r in ran], ["mirror-hand", "go-pose"])
        self.assertIn("HOLDING", text)
        ran, _ = self.use(["4", "q"], [state(locked=True)] * 3 + [state()])
        self.assertEqual([r[0] for r in ran], ["release", "lock-pose"])     # by hand needs a loose arm
        part = state()
        part[2]["torque"] = 1
        ran, _ = self.use(["1", "q"], [part, part, part, state()])
        self.assertEqual([r[0] for r in ran], ["release", "go-pose"])

    def test_mirroring_chosen_while_holding(self):
        for code, options in ((12, ("--fix-wrist", "0", "--guide")), (13, ("--fix-wrist", "10", "--twist-wrist", "90"))):
            ran = []
            with redirect_stdout(io.StringIO()), patch.object(menu.cable_limits, "load", return_value=CABLE):
                m = menu.Menu("p", lambda _: "1", lambda *a: ran.append(a) or (code if a[0] == "go-pose" else 0),
                              lambda _: state(), Path("/nonexistent/x.json"))
                m.once()
            self.assertEqual(ran, [("go-pose",), ("mirror-hand", "--auto-start", *options)])

    def test_no_start_while_a_problem_remains(self):
        for s, word in ((state(j4=-64), "0/4095"), (state(j1=2600), "cable limits"), (state(volts=10.4), "charge"),
                        ("no port", "no port")):
            with self.subTest(word=word):
                ran, text = self.use(["1", "2", "q"], [s])
                self.assertEqual(ran, [])
                self.assertIn(word, text)

    def test_setting_by_hand_is_allowed_from_a_wrong_position(self):
        ran, _ = self.use(["4", "q"], [state(j1=2600, j4=-64)])
        self.assertEqual(ran, [("lock-pose",)])
        self.assertEqual(self.use(["4", "q"], ["no port"])[0], [])

    def test_calibrate_and_one_joint_test(self):
        ran, _ = self.use(["c", "t", "2", "t", "9", "q"], [state(j1=2600)])
        self.assertEqual(ran, [("calibrate",)])             # by hand: allowed; moving: base out of range
        ran, _ = self.use(["t", "2", "t", "9", "q"], [state()])
        self.assertEqual(ran, [("mirror", "--auto-start", "--joints", "2")])

    def test_remounted_arm_only_calibrates(self):
        ran, text = self.use(["1", "2", "c", "q"], [state(j2=2794)])
        self.assertEqual(ran, [("calibrate",)])
        self.assertIn("leans to the other side", text)

    def test_a_failed_release_does_not_go_on(self):
        with redirect_stdout(io.StringIO()):
            m = menu.Menu("p", None, lambda *a: 1, lambda _: state(locked=True), Path("/nonexistent/x.json"))
            self.assertFalse(m.prepare(CABLE, by_hand=True))

    def test_plain_steps_and_quit_note(self):
        ran, text = self.use(["r", "b", "u", "", "x", "q"], [state(locked=True)])
        self.assertEqual(ran, [("release",), ("reboot-motors",), ("upload",)])
        self.assertIn("still locked", text)

    def test_state_is_read_from_a_motor_with_an_error(self):
        class Bus:
            def read_any(self, m, address, size=1):
                return {PRESENT_POSITION: (1 << 32) - 64, HARDWARE_ERROR: 0x20, TORQUE_ENABLE: 0,
                        PRESENT_VOLTAGE: 0x2F230077}[address]
        self.assertEqual(menu.read_state(Bus())[2], dict(pos=-64, error=0x20, torque=0, volts=11.9))

    def test_ctrl_c_ends_the_step_but_not_the_menu(self):
        class Process:
            calls = 0

            def wait(self):
                Process.calls += 1
                if Process.calls == 1:
                    raise KeyboardInterrupt
                return 130
        with patch.object(menu.subprocess, "Popen", return_value=Process()), redirect_stdout(io.StringIO()):
            self.assertEqual(menu.Menu.step("go-pose"), 130)


if __name__ == "__main__":
    unittest.main()
