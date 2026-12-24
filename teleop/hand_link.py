"""Drive the Arduino five-finger hand (and its wrist-rotation servo) next to arm mirroring.

The vision loop (main.py with --hand-targets) adds frame["targets"] from UnifiedController:
  fingers.targets_0_180  five values, 180 = open, 0 = fist (after O and F calibration)
  wrist.twist_rad        palm rotation relative to the camera about the forearm axis

Serial line to the Arduino: "thumb,index,middle,ring,pinky,wrist\n", each 0..180.
The firmware maps fingers to 30..140 and passes the wrist value through as the servo angle;
the wrist's real end stops (palm side, back side) are measured once with
`./demo.sh wrist-limits` and kept here. Older firmware reads only five numbers.

Without fresh targets nothing is sent and the hand holds where it is.
"""

import json
import math
from collections import deque
from pathlib import Path

INTERVAL = 0.05          # seconds between packets (20 Hz)
FINGER_STEP = 16         # max change per 50 ms packet: 320 units/s (8 lagged ~0.5 s behind a fist)
WRIST_STEP = 6           # max change per packet: 120 units/s
JUMP_FRACTION = 1 / 3    # a wrist target this far (of the stop-to-stop travel) from the last one ...
JUMP_SECONDS = 0.3       # ... must last this long: palm landmarks flip for a few frames
GRIP_ON, GRIP_OFF = 70, 90  # finger values: 3 of the 4 fingers below ON = grip, until fewer are below OFF
THUMB_FREE = 30          # the thumb may differ this much from the two middle fingers, half closed; less towards
THUMB_CLOSED, THUMB_OPEN = 70, 120   # ... these finger values: with a fist it closes, with an open hand it opens
MAX_STEP_SECONDS = .10   # never spend more than two ticks of motion on one packet
PLACES_APART = 30        # the two positions of --twist-wrist, inside the stops
WRIST_FILE = Path(__file__).resolve().parent / "calibration" / "hand_wrist.json"
DEFAULT_WRIST = dict(palm=45, back=135, neutral=90)  # safe until measured


def load_wrist(path=WRIST_FILE):
    """Measured wrist servo values {palm, back, neutral}, or the safe default and False."""
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        values = {k: int(data[k]) for k in ("palm", "back", "neutral")}
    except (OSError, ValueError, KeyError, TypeError):
        return dict(DEFAULT_WRIST), False
    lo, hi = sorted((values["palm"], values["back"]))
    if not (0 <= lo < hi <= 180 and lo <= values["neutral"] <= hi):
        raise ValueError(f"{path}: need 0 <= limits <= 180 and neutral between them; "
                         "run ./demo.sh wrist-limits again")
    return values, True


def _clamp(value, lo=0, hi=180):
    return max(lo, min(hi, value))


def _slew(last, target, step):
    return last + max(-step, min(step, target - last))


class HandLink:
    def __init__(self, port, wrist=True, wrist_sign=1, wrist_gain=1.0, log=None, wrist_cal=None,
                 timed_slew=False, wrist_fixed=None, steady=True, wrist_side=None):
        if wrist_sign not in (1, -1):
            raise ValueError("wrist sign must be 1 or -1")
        if not (math.isfinite(wrist_gain) and 0 < wrist_gain <= 3):
            raise ValueError("wrist gain must be in (0, 3]")
        self.port, self.wrist, self.sign, self.gain, self.log = port, wrist, wrist_sign, wrist_gain, log
        # The firmware starts with all fingers open and the wrist centred.
        self.fingers = [180] * 5
        cal = wrist_cal or DEFAULT_WRIST
        self.wrist_lo, self.wrist_hi = sorted((cal["palm"], cal["back"]))
        self.wrist_neutral = cal["neutral"]
        # wrist_sign -1 swaps which robot stop shows the palm to the camera.
        self.wrist_ends = (cal["palm"], cal["back"]) if wrist_sign == 1 else (cal["back"], cal["palm"])
        # The firmware leaves the wrist unpowered until the first six-value line, then slews it
        # there itself; the first value is the measured neutral, inside the stops.
        self.wrist_value = self.wrist_neutral
        # steady: ignore short wrist jumps; a grip locks the wrist and closes the thumb. Off only
        # to replay runs from before 2026-12-23 14:00 and to test the speed limits alone.
        self.steady = steady
        self.fits = None           # fits(fingers, wrist): False where the hand would touch the table
        # A fixed wrist ignores the palm: driven to this value, inside the stops, and held.
        self.wrist_fixed = None if wrist_fixed is None else _clamp(wrist_fixed, self.wrist_lo, self.wrist_hi)
        if self.wrist_fixed is not None:
            self.wrist_value = self.wrist_fixed   # power it where it stays, without a trip to the middle
        # With a second position a clear twist of the forearm changes between the two.
        self.places = self.twist = None
        if self.wrist_fixed is not None and wrist_side is not None:
            from twist import Twist
            self.places = self.wrist_fixed, _clamp(wrist_side, self.wrist_lo, self.wrist_hi)
            if abs(self.places[0] - self.places[1]) < PLACES_APART:
                raise ValueError(f"the two wrist positions {self.places} are too close: choose another --fix-wrist")
            self.twist = Twist()
        self.wrist_seen = None     # last believed wrist target
        self.jump_since = self.jump_to = None
        self.gripping = False
        self.wrist_samples = deque(maxlen=3)
        self.last_send = None
        self.timed_slew = timed_slew
        self.last_digits = self.last_wrist = None
        self.finger_directions = [0] * 5
        self.last_stamp = None
        self.sent = 0
        self.old_firmware = False
        self._rx = b""
        self.status = "HAND | O open hand, F fist, W wrist neutral (hold each pose still)"

    def _read_echo(self):
        waiting = getattr(self.port, "in_waiting", 0)
        if not waiting:
            return
        self._rx = (self._rx + self.port.read(waiting))[-512:]
        *lines, self._rx = self._rx.split(b"\n")
        for line in lines:
            if line.startswith(b"OK servo=") and b"wrist" not in line and self.wrist:
                self.old_firmware = True

    def _wrist_target(self, wrist):
        """Robot wrist value for the palm's rotation: 0 deg (palm to camera) is one stop,
        180 deg (back to camera) the other, 90 deg (palm sideways) the middle."""
        twist = wrist.get("twist_rad") if wrist.get("valid") else None
        if not isinstance(twist, (int, float)) or not math.isfinite(twist):
            return None
        deg = math.degrees(twist)
        start, end = self.wrist_ends
        # The other half turn (-180..0) has no wrist position: stay at the nearer stop, and well
        # past the middle before changing stops. A single border at -90 sent the wrist through its
        # whole travel for 2 deg of palm rotation (97 times in the two 2026-12-23 runs).
        border = -90
        if self.wrist_seen is not None:
            border = -30 if abs(self.wrist_seen - end) < abs(self.wrist_seen - start) else -150
        if deg < border:
            deg += 360
        frac = max(0.0, min(1.0, deg * self.gain / 180))
        return _clamp(round(start + (end - start) * frac), self.wrist_lo, self.wrist_hi)

    def _believe(self, target, now):
        """False while a sudden large change of the wrist target has not lasted long enough."""
        far = JUMP_FRACTION * (self.wrist_hi - self.wrist_lo)
        if self.steady and self.wrist_seen is not None and abs(target - self.wrist_seen) > far:
            if self.jump_since is None or abs(target - self.jump_to) > far:
                self.jump_since = now      # a new jump, or readings that contradict each other
            self.jump_to = target
            if now - self.jump_since < JUMP_SECONDS:
                return False
            self.wrist_samples.clear()
        self.jump_since, self.wrist_seen = None, target
        return True

    def _holding(self):
        return self.gripping or sum(v < GRIP_OFF for v in self.fingers[1:]) >= 3

    def _change_place(self, frame, wrist, digits, now):
        """Turn to the other resting position after a clear twist; never with something in the hand."""
        from twist import arm_points
        twist = wrist.get("twist_rad") if wrist.get("valid") else None
        good = isinstance(twist, (int, float)) and math.isfinite(twist)
        turn = self.twist.update(math.degrees(twist) if good else None, now, arm_points(frame.get("human_arm")),
                                 hold=self._holding() or (digits is not None and sum(v < GRIP_ON for v in digits[1:]) >= 3))
        if turn:
            self.wrist_fixed = self.places[turn * self.sign > 0]

    def _grip(self, digits):
        """Digits with the thumb kept near the two middle fingers.

        The camera hardly sees what the thumb does: its reading told an open hand from a fist in 60-90%
        of the frames (16 runs, 2026-12-21 to 23). On its own it stopped a third open in a fist and held
        nothing, stayed shut in an open hand, and with a half-closed hand it was far more closed than the
        fingers a quarter of the time, which pushes the object away before they are around it."""
        self.gripping = self.steady and sum(v < (GRIP_OFF if self.gripping else GRIP_ON) for v in digits[1:]) >= 3
        if not self.steady:
            return digits
        a, b = sorted(digits[1:])[1:3]
        middle = (a + b) / 2
        # A fist closes the thumb all the way, whatever the camera says of it. For the first tester
        # (2026-12-24) it read an open thumb in 46% of the fists, and 12% were sent with it half shut.
        fist = 1 - max(0.0, min(1.0, (middle - THUMB_CLOSED) / (GRIP_OFF - THUMB_CLOSED)))    # fades, no jump
        part = max(0.0, min(1.0, (middle - THUMB_CLOSED) / (THUMB_OPEN - THUMB_CLOSED)))      # 0 fist, 1 open
        near = max(middle - THUMB_FREE * (1 - part), min(middle + THUMB_FREE * part, digits[0]))
        return [(1 - fist) * near, *digits[1:]]

    def _step(self, base, previous, now):
        if not self.timed_slew or previous is None or now - previous > .25:
            return base
        elapsed = min(MAX_STEP_SECONDS, now - previous)
        return max(base, int(base * elapsed / INTERVAL + 1e-9))

    def _move_digits(self, digits, now):
        step = self._step(FINGER_STEP, self.last_digits, now)
        if self.last_digits is None or now - self.last_digits > .25:
            self.finger_directions = [0] * 5
        for i, value in enumerate(digits):
            last = self.fingers[i]
            target = _clamp(round(value))
            delta = target - last
            # A reversal on the very next sample is often a landmark glitch.
            # Wait one sample on this finger alone. A sustained change can
            # proceed on the next packet, without banking the missed motion.
            if self.timed_slew and delta * self.finger_directions[i] < 0:
                self.finger_directions[i] = 0
                continue
            self.finger_directions[i] = (delta > 0) - (delta < 0)
            self.fingers[i] = _slew(last, target, step)
        self.last_digits = now

    def open_up(self, now):
        """Open the fingers, whatever the camera sees: a sponge still held after a round can be taken out."""
        if not self.sent or min(self.fingers) >= 180 or (self.last_send is not None and now - self.last_send < INTERVAL):
            return
        fingers = [_slew(v, 180, FINGER_STEP) for v in self.fingers]
        if self.fits is not None and not self.fits(fingers, self.wrist_value):
            return
        self.fingers, self.gripping, self.last_digits = fingers, False, None
        values = fingers + ([self.wrist_value] if self.wrist else [])
        packet = (",".join(map(str, values)) + "\n").encode("ascii")
        if self.port.write(packet) != len(packet):
            raise OSError("Arduino serial write incomplete")
        self.last_send = now
        self.sent += 1
        self.status = "HAND | opening"
        if self.log is not None:
            self.log(dict(kind="hand", t=round(now, 3), timestamp_ms=None, values=values, fingers_valid=False,
                          wrist_valid=False, wrist_reason=None, wrist_hold="opening", gripping=False, table=None))

    def update(self, frame, now, paused=False):
        """Send one packet when targets are fresh. Returns the packet sent, or None."""
        self._read_echo()
        targets = frame.get("targets") or {}
        fingers = targets.get("fingers") or {}
        wrist = targets.get("wrist") or {}
        digits = fingers.get("targets_0_180") if fingers.get("valid") else None
        ok = (isinstance(digits, list) and len(digits) == 5
              and all(isinstance(v, (int, float)) and math.isfinite(v) for v in digits))
        wrist_target = self._wrist_target(wrist) if self.wrist else None
        stamp = targets.get("timestamp_ms")
        fresh = (isinstance(stamp, (int, float)) and math.isfinite(stamp)
                 and (self.last_stamp is None or stamp > self.last_stamp))
        if fresh:
            self.last_stamp = stamp
        if paused or not ok or not fresh:
            self.last_digits = None
        if (paused or wrist_target is None or not fresh or
                (self.last_send is not None and now - self.last_send > 0.25)):
            self.wrist_samples.clear()
            self.last_wrist = self.jump_since = None

        if paused:
            self.status = "HAND HOLD | arm not LIVE"
            if self.twist is not None:
                self.twist.reset()
            return None
        if self.twist is not None and fresh:
            self._change_place(frame, wrist, digits if ok else None, now)
        fixed = self.wrist and self.wrist_fixed is not None
        if fixed:  # needs no hand in view, but sends only until the wrist is there
            wrist_target = self.wrist_fixed if ok or not self.sent or self.wrist_value != self.wrist_fixed else None
        if not ok and wrist_target is None:
            reason = fingers.get("reason", "no hand")
            if reason == "hand_unavailable":
                self.status = "HAND HOLD | right hand not seen (step a little closer)"
            else:
                self.status = "HAND | " + (targets.get("message") or reason)
            return None
        if not fresh or (self.last_send is not None and now - self.last_send < INTERVAL):
            return None

        # Fingers and wrist move independently: whichever has no fresh target holds.
        before = list(self.fingers), self.wrist_value
        if ok:
            self._move_digits(self._grip(digits), now)
        values = list(self.fingers)
        hold = None
        if self.wrist:
            if fixed and self.places is not None and self._holding() and self.wrist_value != self.wrist_fixed:
                hold = "grip"      # taken hold of something on the way: stay, until a new twist
                self.wrist_fixed = self.wrist_value
            elif fixed:
                hold = "fixed"
            elif wrist_target is not None and self.steady and self._holding():
                hold = "grip"      # never turn a held object, nor before the robot has let go
            elif wrist_target is not None and not self._believe(wrist_target, now):
                hold = "jump"
            if hold in ("grip", "jump"):
                self.last_wrist = None
            elif wrist_target is not None:
                # Filter in actuator coordinates, after handling the angle wrap.
                if not fixed:
                    self.wrist_samples.append(wrist_target)
                    if len(self.wrist_samples) == 3:
                        wrist_target = sorted(self.wrist_samples)[1]
                step = self._step(WRIST_STEP, self.last_wrist, now)
                self.wrist_value = _slew(self.wrist_value, wrist_target, step)
                self.last_wrist = now
        elif not ok:
            return None
        low = False
        if self.fits is not None and not self.fits(self.fingers, self.wrist_value):
            low, wanted = True, self.wrist_value
            self.wrist_value = before[1]                       # first try without turning ...
            if not self.fits(self.fingers, self.wrist_value):
                fingers, self.fingers, self.wrist_value = self.fingers, before[0], wanted    # ... then without the fingers
                if not self.fits(self.fingers, self.wrist_value):
                    self.wrist_value = before[1]
                for i in (1, 2, 3, 4, 0):                          # ... then each finger that can
                    value = fingers[i]
                    if i == 0:      # alone the thumb would push the object away
                        value = max(value, min(self.fingers[0], min(self.fingers[1:]) - THUMB_FREE))
                    closer = [*self.fingers[:i], value, *self.fingers[i + 1:]]
                    if self.fits(closer, self.wrist_value):
                        self.fingers = closer
            values = list(self.fingers)
        if self.wrist:
            values.append(self.wrist_value)
        packet = (",".join(map(str, values)) + "\n").encode("ascii")
        if self.port.write(packet) != len(packet):
            raise OSError("Arduino serial write incomplete")
        self.last_send = now
        self.sent += 1
        if self.log is not None:
            self.log(dict(kind="hand", t=round(now, 3), timestamp_ms=stamp, values=values, fingers_valid=ok,
                          wrist_valid=wrist_target is not None, wrist_reason=wrist.get("reason"),
                          wrist_hold=hold, gripping=self.gripping, table=low or None))
        finger_text = ",".join(map(str, self.fingers)) if ok else "fingers hold (" + (
            targets.get("message") or fingers.get("reason", "?")) + ")"
        wrist_text = ""
        if self.wrist:
            if self.old_firmware:
                wrist_text = " | wrist: OLD FIRMWARE, upload firmware/arduinohand"
            elif wrist_target is None:
                wrist_text = f" | wrist {self.wrist_value} hold ({wrist.get('reason', '?')})"
            else:
                wrist_text = f" | wrist {self.wrist_value}" + (f" ({hold})" if hold else "")
                if self.places is not None:
                    wrist_text = " | wrist: " + dict(zip(self.places, ("PALM DOWN", "SIDE"))).get(self.wrist_fixed, "HELD")
        self.status = ("HAND LOW, raise your arm " if low else "HAND LIVE ") + finger_text + wrist_text
        return packet


TURN_KEYS = {ord("j"): -10, ord("J"): -10, ord("k"): 10, ord("K"): 10}      # fixed wrist, servo degrees


class MirrorWithHand:
    """Arm mirroring first, then the hand; every other attribute comes from the arm controller."""

    def __init__(self, arm, hand, save_wrist=None):
        """save_wrist(value): called when J or K turned the fixed wrist."""
        self._arm, self.hand, self.save_wrist = arm, hand, save_wrist
        self.guide = None          # guide.Guide in beginner mode
        self.pressed = None        # the key of a button pressed with the mouse
        self.model = getattr(arm, "model", None)
        if self.model is not None:
            hand.fits = self._fits
            # Room for a fist from the first movement on, not only after the first packet to the hand.
            self.model.set_hand(hand.fingers, None)

    def _fits(self, fingers, wrist):
        goal, now = self._arm.goal, self._arm.present or self._arm.goal
        # Also every mix: the joints may still be on their way, one ahead of another.
        poses = [{1: 0, 2: a, 3: b, 4: c} for a in {goal[2], now[2]} for b in {goal[3], now[3]} for c in {goal[4], now[4]}]
        return self.model.hand_fits(poses, fingers, wrist if self.hand.wrist else None)

    def __getattr__(self, name):
        return getattr(self._arm, name)

    @property
    def wrist_fixed(self):
        return self.hand.wrist_fixed if self.hand.wrist else None

    @property
    def hand_status(self):
        return self.hand.status

    def _turn(self, step):
        """Turn the fixed wrist. It moves there at its usual speed, and only while LIVE."""
        hand = self.hand
        if hand.places is not None:           # K: side, J: palm down, as if the forearm had twisted
            if not hand._holding():
                hand.wrist_fixed = hand.places[step > 0]
                hand.twist.reset()
            return
        value = _clamp(hand.wrist_fixed + step, hand.wrist_lo, hand.wrist_hi)
        if value == hand.wrist_fixed:
            return
        hand.wrist_fixed = value
        if self.save_wrist is not None:
            try:
                self.save_wrist(value)
            except OSError as exc:            # not worth stopping the arm for
                print(f"Wrist angle not saved: {exc}")

    def frame(self, frame, key, captured, now):
        self._arm.frame(frame, key, captured, now)
        if key in TURN_KEYS and self.hand.wrist and self.hand.wrist_fixed is not None:
            self._turn(TURN_KEYS[key])
        # LIVE includes a grace period during total loss. Require a fresh arm observation.
        tracking = getattr(self._arm, "tracking", self._arm.state)
        self.hand.update(frame, now, paused=self._arm.state != "LIVE" or tracking not in ("LIVE", "PARTIAL"))
        if self.model is not None and self.hand.sent:      # before that the wrist servo has no power
            self.model.set_hand(self.hand.fingers, self.hand.wrist_value if self.hand.wrist else None)
        if self.guide is not None:
            self.guide.key(key, now)
            self.guide.update(frame, now)
            if self.guide.let_go and self._arm.state == "WAIT":     # back at the start pose, or as near as it got
                self.hand.open_up(now)

    def typed(self, key):
        """vision/main.py: the key for this frame. A button pressed with the mouse is its key."""
        if key == 255 and self.pressed is not None:
            key, self.pressed = self.pressed, None
        return key if self.guide is None else self.guide.typed(key)

    def click(self, x, y):
        """vision/main.py: the mouse button went down here in the window."""
        if self.guide is None or self.guide.view is None:
            return
        from play_view import buttons              # in vision, like all of the window
        from play_welcome import BUTTONS
        page = self.guide.page
        for name, (left, top, width, height) in (BUTTONS[page] if page else buttons(self.guide.view)).items():
            if left <= x < left + width and top <= y < top + height:
                if page:
                    self.guide.choose(name)
                else:
                    self.pressed = ord(name)
                return

    @property
    def guide_view(self):
        return None if self.guide is None else self.guide.view
