"""Drive the Arduino five-finger hand (and its wrist-rotation servo) next to arm mirroring.

The vision loop (main.py with --hand-targets) adds frame["targets"] from UnifiedController:
  fingers.targets_0_180  five values, 180 = open, 0 = fist (after O and F calibration)
  wrist.twist_rad        palm twist about the forearm axis since W was pressed

Serial line to the Arduino: "thumb,index,middle,ring,pinky,wrist\n", each 0..180.
The firmware maps fingers to 30..140 and passes the wrist value through as the servo angle;
the wrist's real end stops (palm side, back side) are measured once with
`./demo.sh wrist-limits` and kept here. Older firmware reads only five numbers.

Without fresh targets nothing is sent and the hand holds where it is.
"""

import json
import math
from pathlib import Path

INTERVAL = 0.05          # seconds between packets (20 Hz)
FINGER_STEP = 8          # max change per packet: 160 units/s
WRIST_STEP = 6           # max change per packet: 120 units/s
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
    def __init__(self, port, wrist=True, wrist_sign=1, wrist_gain=1.0, log=None, wrist_cal=None):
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
        # The firmware leaves the wrist unpowered until the first six-value line, then slews it
        # there itself; the first value is the measured neutral, inside the stops.
        self.wrist_value = self.wrist_neutral
        self.last_send = None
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
        twist = wrist.get("twist_rad") if wrist.get("valid") else None
        if not isinstance(twist, (int, float)) or not math.isfinite(twist):
            return None
        return _clamp(round(self.wrist_neutral + self.sign * self.gain * math.degrees(twist)),
                      self.wrist_lo, self.wrist_hi)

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
        fresh = stamp is not None and stamp != self.last_stamp
        self.last_stamp = stamp

        if paused:
            self.status = "HAND HOLD | arm not LIVE (O/F/W still calibrate)"
        elif not ok:
            reason = fingers.get("reason", "no hand")
            self.status = {"calibration_required": "HAND | show open hand: O, then fist: F (hold still)",
                           "hand_unavailable": "HAND HOLD | right hand not seen (come closer / face palm to camera)",
                           }.get(reason, f"HAND HOLD | {reason}")
            if self.wrist and wrist.get("reason") == "neutral_required" and reason != "hand_unavailable":
                self.status += "; W = wrist neutral"
            message = targets.get("message")
            if message and reason != "hand_unavailable" and not message.startswith("O: open hand"):
                self.status += f" [{message}]"
        if paused or not ok or not fresh:
            return None
        if self.last_send is not None and now - self.last_send < INTERVAL:
            return None

        self.fingers = [_slew(last, _clamp(round(t)), FINGER_STEP) for last, t in zip(self.fingers, digits)]
        values = list(self.fingers)
        if self.wrist:
            if wrist_target is not None:
                self.wrist_value = _slew(self.wrist_value, wrist_target, WRIST_STEP)
            values.append(self.wrist_value)
        packet = (",".join(map(str, values)) + "\n").encode("ascii")
        if self.port.write(packet) != len(packet):
            raise OSError("Arduino serial write incomplete")
        self.last_send = now
        self.sent += 1
        if self.log is not None:
            self.log(dict(kind="hand", t=round(now, 3), values=values,
                          wrist_valid=wrist_target is not None))
        wrist_text = ""
        if self.wrist:
            if self.old_firmware:
                wrist_text = " | wrist: OLD FIRMWARE, upload arduino/arduinohand"
            elif wrist_target is None:
                wrist_text = f" wrist {self.wrist_value} (hold; " + (
                    "press W" if wrist.get("reason") == "neutral_required" else "palm too tilted") + ")"
            else:
                wrist_text = f" wrist {self.wrist_value}"
        self.status = "HAND LIVE " + ",".join(map(str, self.fingers)) + wrist_text
        return packet


class MirrorWithHand:
    """Arm mirroring first, then the hand; every other attribute comes from the arm controller."""

    def __init__(self, arm, hand):
        self._arm, self.hand = arm, hand

    def __getattr__(self, name):
        return getattr(self._arm, name)

    @property
    def hand_status(self):
        return self.hand.status

    def frame(self, frame, key, captured, now):
        self._arm.frame(frame, key, captured, now)
        # The hand moves only while the arm itself is LIVE (not during WAIT, R or S).
        self.hand.update(frame, now, paused=self._arm.state != "LIVE")
