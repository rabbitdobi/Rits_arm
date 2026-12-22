import json
import math
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hand_link import HandLink, MirrorWithHand, load_wrist


class FakePort:
    def __init__(self, reply=b""):
        self.written, self.reply = [], reply

    @property
    def in_waiting(self):
        return len(self.reply)

    def read(self, n):
        out, self.reply = self.reply[:n], self.reply[n:]
        return out

    def write(self, data):
        self.written.append(data.decode())
        return len(data)


def frame(t, digits=(90,) * 5, twist_deg=None, reason="ok"):
    fingers = dict(valid=digits is not None, reason=reason if digits is None else "ok",
                   targets_0_180=None if digits is None else list(digits))
    wrist = (dict(valid=False, reason="neutral_required") if twist_deg is None
             else dict(valid=True, twist_rad=math.radians(twist_deg)))
    return dict(targets=dict(timestamp_ms=t, fingers=fingers, wrist=wrist, message=""))


CAL = dict(palm=20, back=170, neutral=95)


class HandLinkTest(unittest.TestCase):
    def run_frames(self, link, frames, dt=0.06):
        return [link.update(f, i * dt) for i, f in enumerate(frames)]

    def test_fingers_slew_and_six_values(self):
        port = FakePort()
        link = HandLink(port, wrist_cal=CAL)
        self.run_frames(link, [frame(1, (0,) * 5)])
        self.assertEqual(port.written[-1], "164,164,164,164,164,95\n")  # wrist starts at neutral

    def test_no_hand_sends_nothing(self):
        port = FakePort()
        link = HandLink(port, wrist_cal=CAL)
        self.run_frames(link, [frame(i, None, reason="hand_unavailable") for i in range(1, 5)])
        self.assertEqual(port.written, [])
        self.assertIn("not seen", link.status)

    def test_rate_limit_and_stale_frames(self):
        port = FakePort()
        link = HandLink(port, wrist_cal=CAL)
        link.update(frame(1), 0.0)
        link.update(frame(2), 0.01)   # too soon
        link.update(frame(2), 0.2)    # same camera frame
        self.assertEqual(len(port.written), 1)

    def test_wrist_maps_palm_and_back_to_the_stops(self):
        link = HandLink(FakePort(), wrist_cal=CAL)
        t = [0]

        def hold(deg):
            for _ in range(40):
                t[0] += 1
                link.update(frame(t[0], twist_deg=deg), t[0] * 0.06)
            return link.wrist_value
        self.assertEqual(hold(180), 170)   # back to camera
        self.assertEqual(hold(0), 20)      # palm to camera
        self.assertEqual(hold(-30), 20)    # the unnatural way round: stays at the palm stop
        self.assertEqual(hold(-170), 170)  # just past 180: stays at the back stop
        swapped = HandLink(FakePort(), wrist_cal=CAL, wrist_sign=-1)
        self.run_frames(swapped, [frame(i, twist_deg=180) for i in range(1, 40)])
        self.assertEqual(swapped.wrist_value, 20)

    def test_palm_sideways_is_the_middle(self):
        link = HandLink(FakePort(), wrist_cal=CAL)
        self.run_frames(link, [frame(i, twist_deg=90) for i in range(1, 10)])
        self.assertEqual(link.wrist_value, 95)

    def test_no_wrist_sends_five(self):
        port = FakePort()
        HandLink(port, wrist=False).update(frame(1, twist_deg=30), 0)
        self.assertEqual(port.written[-1].count(","), 4)

    def test_old_firmware_detected(self):
        link = HandLink(FakePort(b"OK servo=30,30,30,30,30\n"), wrist_cal=CAL)
        link.update(frame(1), 0)
        link.update(frame(2), 0.1)
        self.assertTrue(link.old_firmware)
        self.assertIn("OLD FIRMWARE", link.status)

    def test_paused_holds(self):
        port = FakePort()
        HandLink(port).update(frame(1), 0, paused=True)
        self.assertEqual(port.written, [])

    def test_wrapper_moves_hand_only_while_arm_live(self):
        class Arm:
            state, joints, calls = "STOPPED", (1, 2), 0

            def frame(self, *a):
                Arm.calls += 1
        port = FakePort()
        arm = Arm()
        live = MirrorWithHand(arm, HandLink(port))
        for t, state in enumerate(("STOPPED", "WAIT"), start=1):
            arm.state = state
            live.frame(frame(t), -1, 0, t)
        self.assertEqual((Arm.calls, live.joints, port.written), (2, (1, 2), []))
        self.assertIn("not LIVE", live.hand_status)
        arm.state = "LIVE"
        live.frame(frame(3), -1, 0, 3)
        self.assertEqual(len(port.written), 1)

    def test_load_wrist(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "w.json"
            self.assertEqual(load_wrist(path), (dict(palm=45, back=135, neutral=90), False))
            path.write_text(json.dumps(CAL))
            self.assertEqual(load_wrist(path), (CAL, True))
            path.write_text(json.dumps(dict(palm=20, back=170, neutral=180)))
            with self.assertRaises(ValueError):
                load_wrist(path)


if __name__ == "__main__":
    unittest.main()
