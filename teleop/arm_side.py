"""Which way the arm leans over its base: "under" (as built up to 2026-12-23) or "over".

under: the forearm folds up from a low upper arm. It hardly reaches things on the table.
over:  the base is mounted turned by half a turn and the upper arm leans back over it, so the
       forearm folds down from above. The shoulder motor then lowers the arm when its count
       rises. ArmBus turns that one reading around (4095 - count; the middle, 2047.5, is the
       upright upper arm), so for all other code a higher shoulder count still means "up".

Each side has its own files for cable limits and start pose. calibrate.py is the only way to change
the side, and it always discards that side's old values: a base taken off and put back sits
differently, and so do its cables.
"""
import json
from pathlib import Path

PATH = Path(__file__).resolve().parent / "calibration" / "arm_side.json"
SIDES = ("under", "over")
SHOULDER = 2
UPRIGHT = 2048
SHOULDER_TOP = 2200        # over: mirroring never tips the upper arm past upright by more than this


def current(path=PATH):
    try:
        side = json.loads(path.read_text(encoding="utf-8"))["side"]
    except FileNotFoundError:
        return "under"
    except (OSError, ValueError, KeyError, TypeError):
        side = None
    if side not in SIDES:
        raise RuntimeError(f"{path} is not valid; run ./demo.sh calibrate")
    return side


def store(side, path=PATH):
    if side not in SIDES:
        raise ValueError(side)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(dict(version=1, side=side)) + "\n", encoding="utf-8")


def own(path, side=None):
    """The calibration file of this side: x.json, or x-over.json."""
    return path.with_name(f"{path.stem}-over{path.suffix}") if (side or current()) == "over" else path


def wrong_way(shoulder):
    """True if the upper arm clearly leans to the other side than the one calibrated."""
    return shoulder > SHOULDER_TOP


WRONG_WAY = ("the upper arm leans to the other side than calibrated. If the arm was mounted anew, calibrate "
             "(c in the menu, or ./demo.sh calibrate); else bring it back by hand")


def signs(side):
    """Direction per ID 1-4. Over the top the elbow and wrist work upside down: raising your
    forearm or hand must still raise the robot's."""
    return (1, 1, -1, -1) if side == "over" else (1, 1, 1, 1)
