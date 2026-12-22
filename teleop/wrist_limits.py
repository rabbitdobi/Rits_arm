"""Find the hand's wrist-rotation end stops and save them to calibration/hand_wrist.json.

Type a servo value (0-180) and Enter: the wrist turns there slowly, fingers stay open.
  palm     save the current value as one end stop (turn as far as it goes one way)
  back     save the current value as the other end stop
  neutral  optional: the mid pose (palm facing the side, thumb up). Left out, the middle
           of the two stops is used, which is normally that pose
  q        save and quit
Needs the six-value firmware (firmware/arduinohand/arduinohand.ino, WRIST_MIN 0, WRIST_MAX 180).
"""
import argparse
import json
from pathlib import Path
import sys
import time

from hand_link import WRIST_FILE

STEP, PAUSE = 3, 0.04


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--hand-port", required=True)
    parser.add_argument("--output", type=Path, default=WRIST_FILE)
    args = parser.parse_args()
    import serial

    saved = {}  # only values confirmed in this session; the old file stays until all three are set
    with serial.Serial(args.hand_port, 115200, timeout=0, write_timeout=.15, exclusive=True) as port:
        time.sleep(2)  # the Uno resets: fingers open, wrist at 90
        echo = port.read(port.in_waiting or 1)
        print(echo.decode("ascii", "replace").strip() or "(no READY from the Arduino)")
        value = 90         # the first command powers the wrist at this value
        confirmed = None   # the last value the Arduino acknowledged

        def go(target):
            """Step there; only a matching 'wrist=<value>' echo makes the value savable."""
            nonlocal value, confirmed
            confirmed = None
            path = [target] if value == target else []
            v = value
            while v != target:
                v += max(-STEP, min(STEP, target - v))
                path.append(v)
            reply = ""
            for v in path:
                line = f"180,180,180,180,180,{v}\n".encode("ascii")
                if port.write(line) != len(line):
                    raise OSError("serial write incomplete")
                value = v
                time.sleep(PAUSE)
                reply += port.read(port.in_waiting).decode("ascii", "replace")
            time.sleep(0.3)
            reply += port.read(port.in_waiting).decode("ascii", "replace")
            if "READY" in reply:
                print("The Arduino restarted: nothing confirmed. Type the value again.")
            elif (oks := [l.strip() for l in reply.splitlines() if l.startswith("OK servo=")]) and \
                    oks[-1].endswith(f"wrist={value}"):
                confirmed = value
            elif oks and "wrist=" in oks[-1] and "unchanged" not in oks[-1]:
                print(f"The Arduino moved the wrist to {oks[-1].rsplit('wrist=', 1)[1]}, not {value}: it still runs "
                      "the old firmware that squeezes the wrist into 45-135. Upload "
                      "firmware/arduinohand/arduinohand.ino (WRIST_MIN 0, WRIST_MAX 180) and start again.")
            elif "OK servo=" in reply and "wrist=" not in reply:
                print("The Arduino ignores the wrist (old firmware). Upload firmware/arduinohand/arduinohand.ino.")
            else:
                print("No confirmation from the Arduino for this value: it cannot be saved.")

        print(__doc__.split("\n\n", 1)[1])
        print("The wrist powers on at 90 with the first value you type. Start close to 90.")
        while True:
            try:
                text = input(f"wrist={value} > ").strip().lower()
            except EOFError:
                text = "q"
            if text == "q":
                break
            if text in ("palm", "back", "neutral"):
                if confirmed != value:
                    print("Not confirmed by the Arduino: type the value again first.")
                    continue
                saved[text] = value
                print(f"{text} = {value}")
                continue
            try:
                target = int(text)
            except ValueError:
                print("Type a number 0-180, palm, back, neutral or q")
                continue
            if not 0 <= target <= 180:
                print("0-180 only")
                continue
            if abs(target - value) > 30:
                print("Moving slowly; stop with Ctrl+C if it binds or the cable pulls.")
            go(target)
    missing = [k for k in ("palm", "back", "neutral") if k not in saved]
    if "neutral" in missing and {"palm", "back"} <= saved.keys():
        saved["neutral"] = round((saved["palm"] + saved["back"]) / 2)
        missing.remove("neutral")
        print(f"neutral not set: using the middle, {saved['neutral']}")
    if missing:
        print(f"Not saved: still missing {', '.join(missing)}.")
        return 1
    lo, hi = sorted((saved["palm"], saved["back"]))
    if not lo <= saved["neutral"] <= hi or lo == hi:
        print("neutral must lie between palm and back, and the stops must differ. Not saved.")
        return 1
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({k: saved[k] for k in ("palm", "back", "neutral")}, indent=2) + "\n",
                           encoding="utf-8")
    print(f"Saved {args.output}: {saved}. ./demo.sh mirror-hand now keeps the wrist inside {lo}-{hi}.")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("\nStopped (nothing saved).")
        raise SystemExit(130)
