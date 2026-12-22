import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
import linux_teleop as lt


class EndReasonTests(unittest.TestCase):
    live = SimpleNamespace(state="LIVE", reason="engaged", goal={2: 900}, present={2: 880},
                           telemetry={2: {"current_ma": 500}}, fault=None)

    def test_normal_end(self):
        end = {"reason": "running"}
        lt.run_logged(lambda: "window_closed", self.live, end)
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "mirror-x.end.json"
            lt.write_end(path, **end)
            saved = json.loads(path.read_text())
        self.assertEqual((saved["reason"], saved["state"], saved["present"]), ("window_closed", "LIVE", {"2": 880}))

    def test_errors_are_kept_and_still_raised(self):
        for exc in (RuntimeError("ID 002 reports a hardware error"), KeyboardInterrupt()):
            def fail():
                raise exc
            end = {}
            with self.assertRaises(type(exc)):
                lt.run_logged(fail, self.live, end)
            self.assertEqual(end["reason"], "error")
            self.assertIn(type(exc).__name__, end["error"])

    def test_unwritable_file_does_not_raise(self):
        lt.write_end(Path("/nonexistent/x.json"), reason="user_exit")


if __name__ == "__main__":
    unittest.main()
