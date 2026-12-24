import json
import math
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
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

    def track(self, link, degs, digits=(150,) * 5, start=[0]):
        out = []
        for deg in degs:
            start[0] += 1
            link.update(frame(start[0], digits, twist_deg=deg), start[0] * 0.06)
            out.append(link.wrist_value)
        return out

    def test_palm_past_the_stop_does_not_cross_the_whole_travel(self):
        for sign, palm, back in ((1, 20, 170), (-1, 170, 20)):
            link = HandLink(FakePort(), wrist_cal=CAL, wrist_sign=sign)
            self.track(link, [0] * 40)
            self.assertEqual(set(self.track(link, [-80, -89, -91, -100, -88, -120] * 10)), {palm})
            self.track(link, [180] * 40)
            self.assertEqual(set(self.track(link, [-170, -100, -89, -60, -95] * 10)), {back})

    def test_short_wrist_jump_is_ignored_a_lasting_one_followed(self):
        link = HandLink(FakePort(), wrist_cal=CAL)
        self.track(link, [30] * 40)
        still = link.wrist_value
        self.assertEqual(set(self.track(link, [150, 150, 150, 30, 30] * 4)), {still})
        self.track(link, [150] * 40)
        self.assertEqual(link.wrist_value, 145)

    def test_contradicting_or_interrupted_jumps_do_not_count(self):
        link = HandLink(FakePort(), wrist_cal=CAL)
        self.track(link, [90] * 20)
        self.assertEqual(set(self.track(link, [180, 0] * 20)), {95})
        self.track(link, [90, 180])
        for i in range(10):                                        # tracking lost for 0.6 s
            link.update(frame(2000 + i, None, reason="hand_unavailable"), 200 + i * .06)
        link.update(frame(2100, (150,) * 5, 180), 200.7)
        self.assertEqual(link.wrist_value, 95)

    def test_wrist_waits_until_the_robot_has_let_go(self):
        link = HandLink(FakePort(), wrist_cal=CAL)
        self.track(link, [90] * 20)
        self.track(link, [90] * 20, digits=(0,) * 5)
        for _ in range(20):
            self.track(link, [120])
            if link.wrist_value != 95:
                break
        self.assertGreaterEqual(min(link.fingers), 90)

    def test_thumb_stays_near_half_closed_fingers(self):
        link = HandLink(SimpleNamespace(write=len), steady=True)
        self.assertEqual(link._grip([0, 90, 90, 90, 90])[0], 72)          # not in the way before the grip
        self.assertEqual(link._grip([180, 90, 90, 90, 90])[0], 102)
        self.assertEqual(link._grip([0, 150, 150, 150, 150])[0], 150)
        for own in (0, 90, 180):
            self.assertEqual(link._grip([own, 20, 20, 20, 20])[0], 0)      # a fist: all the way
            self.assertEqual(link._grip([own, 65, 65, 65, 65])[0], 0)
        for own in (0, 90, 180):                                           # and no sudden change on the way
            way = [link._grip([own, v, v, v, v])[0] for v in range(181)]
            self.assertLessEqual(max(abs(b - a) for a, b in zip(way, way[1:])), 7)

    def test_grip_locks_the_wrist_and_closes_the_thumb(self):
        link = HandLink(FakePort(), wrist_cal=CAL)
        self.track(link, [90] * 20)
        self.assertEqual(set(self.track(link, [90, 60, 20, 0] * 10, digits=(56, 30, 10, 10, 14))), {95})
        self.assertEqual(link.fingers[0], 0)
        self.track(link, [60] * 40)                                # open again: follows, thumb is its own
        self.assertEqual((link.wrist_value, link.fingers[0]), (70, 150))
        self.track(link, [60] * 40, digits=(20, 150, 150, 40, 150))
        self.assertFalse(link.gripping)
        self.track(link, [60] * 40, digits=(5, 60, 60, 60, 60))
        self.assertEqual(link.fingers[0], 0)

    def test_fixed_wrist(self):
        port = FakePort()
        link = HandLink(port, wrist_cal=CAL, wrist_fixed=5)
        self.run_frames(link, [frame(i, None, twist_deg=170, reason="hand_unavailable") for i in range(1, 40)])
        self.assertEqual(link.wrist_value, 20)                     # clamped to the stop, without a hand
        self.assertEqual(port.written, ["180,180,180,180,180,20\n"])  # straight there, then silent
        self.assertIn("not seen", link.status)
        self.assertEqual(set(self.track(link, [0, 90, 180] * 5, start=[100])), {20})
        port = FakePort()
        HandLink(port, wrist_cal=CAL, wrist_fixed=95).update(frame(1, None), 0)
        self.assertEqual(port.written, ["180,180,180,180,180,95\n"])  # powers the servo at once

    def twisting(self, plan, digits=(150,) * 5, link=None):
        """plan: (palm degrees, forearm swing in degrees) per frame of 70 ms. Returns the link."""
        link = link or HandLink(FakePort(), wrist_cal=dict(palm=0, back=180, neutral=90), wrist_fixed=10,
                                wrist_side=90, timed_slew=True)
        for deg, swing in plan:
            self.clock = getattr(self, "clock", 0) + .07
            a = math.radians(swing)
            points = {"Right_Shoulder": (0, 0, 1.3), "Right_Elbow": (.28, 0, 1.3),
                      "Right_Wrist": (.28 + .25 * math.sin(a), -.25 * math.cos(a), 1.3)}
            f = frame(self.clock * 1000, digits, deg)
            f["human_arm"] = dict(points={k: dict(zip(("X_m", "Y_m", "Z_m"), v), valid=True) for k, v in points.items()})
            link.update(f, self.clock)
        return link

    def test_a_twist_of_the_resting_arm_turns_the_hand_and_back(self):
        turn = [(min(80, 12 * i), 0) for i in range(20)]
        link = self.twisting([(0, 0)] * 15 + turn)
        self.assertEqual((link.wrist_fixed, link.wrist_value), (90, 90))
        self.assertIn("SIDE", link.status)
        self.twisting([(80, 0)] * 10 + [(max(0, 80 - 12 * i), 0) for i in range(20)], link=link)
        self.assertEqual((link.wrist_fixed, link.wrist_value), (10, 10))

    def test_no_turn_while_the_arm_swings_or_holds_something_or_on_a_flip(self):
        swing = [(min(80, 8 * i), min(60, 6 * i)) for i in range(30)]
        self.assertEqual(self.twisting([(0, 0)] * 15 + swing).wrist_fixed, 10)
        turn = [(min(80, 12 * i), 0) for i in range(20)]
        self.assertEqual(self.twisting([(0, 0)] * 15 + turn, digits=(0,) * 5).wrist_fixed, 10)
        self.assertEqual(self.twisting([(0, 0)] * 15 + [(170, 0)] * 30).wrist_fixed, 10)
        self.assertEqual(self.twisting([(0, 0)] * 15 + [(85, 0)] * 30).wrist_fixed, 10)      # nothing in between
        self.assertEqual(self.twisting([(0, 0)] * 15 + [(25 * (i % 2), 0) for i in range(40)]).wrist_fixed, 10)

    def test_a_grip_stops_a_turn_that_has_begun(self):
        link = self.twisting([(0, 0)] * 5)
        link.wrist_fixed = 90
        self.twisting([(0, 0)] * 3, link=link)
        self.twisting([(0, 0)] * 8, digits=(0,) * 5, link=link)
        held = link.wrist_value
        self.assertTrue(10 < held < 90, held)
        self.twisting([(0, 0)] * 30, digits=(0,) * 5, link=link)
        self.twisting([(0, 0)] * 20, link=link)                         # let go: no turn left over
        self.assertEqual(link.wrist_value, held)
        self.twisting([(min(80, 12 * i), 0) for i in range(20)], link=link)
        self.assertEqual(link.wrist_value, 90)

    def test_wrong_evidence_from_a_review(self):
        for plan in ([(0, 0), (25, 4)] + [(None, a) for a in (12, 21, 32, 21, 12)] + [(75, 4)] * 5,     # swing unseen
                     [(0, 0), (25, 0), (70, 0)] + [(None, 0)] * 5 + [(70, 0)],                         # no dwell
                     [(0, 0), (25, 0)] + [(None, 0)] * 12 + [(85, 0)] * 10,                             # a gap
                     [(0, 0)] * 10 + [(25, 0), (0, 0), (170, 0)] + [(85, 0)] * 10):                    # old way there
            self.assertEqual(self.twisting(plan).wrist_fixed, 10, plan)

    def test_a_missed_turn_does_not_block_the_next(self):
        link = self.twisting([(0, 0)] * 10 + [(80, 0)] * 30)            # jumped there: not believed
        self.assertEqual(link.wrist_fixed, 10)
        self.twisting([(a, 0) for a in (95, 110, 125, 140)] + [(155, 0)] * 15, link=link)
        self.assertEqual(link.wrist_fixed, 90)

    def test_incomplete_landmarks_do_not_stop_the_hand(self):
        link = self.twisting([(0, 0)])
        good = dict(x=0., y=0., z=0., visibility=.9)
        for bad in (None, dict(x=0., y=0., visibility=.9), dict(good, visibility=None), dict(good, x=float("nan"))):
            self.clock += .07
            f = frame(self.clock * 1000, (150,) * 5, 5)
            f["human_arm"] = dict(points={}, world_points={"Right_Shoulder": good, "Right_Elbow": good, "Right_Wrist": bad})
            self.assertIsNotNone(link.update(f, self.clock))

    def test_two_places_must_differ(self):
        with self.assertRaises(ValueError):
            HandLink(FakePort(), wrist_cal=CAL, wrist_fixed=90, wrist_side=90)

    def test_keys_change_the_place_without_a_twist(self):
        link = self.twisting([(0, 0)] * 5)
        both = MirrorWithHand(SimpleNamespace(frame=lambda *a: None, state="LIVE", tracking="LIVE"), link)
        both._turn(10)
        self.assertEqual(link.wrist_fixed, 90)
        both._turn(-10)
        self.assertEqual(link.wrist_fixed, 10)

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
