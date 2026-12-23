"""Measure the arm model by touching the table: which part touches, and the four joint readings.

Every touch says "this part is at height 0". Enough of them, in different poses, give the lengths,
the shoulder height and the zero angles of the joints together. They cannot give the size: an arm
twice as large with the shoulder twice as high touches in the same poses. So at least one length
has to come from a ruler.
"""
import json
import math

import numpy as np

import arm_model
from xm430_arm_demo import JOINTS, TORQUE_ENABLE, DemoError

NAMES = ("upper", "fore", "hand", "shoulder", "elbow_radius", "wrist_radius", "level", "straight", "wrist")
# What is known before: value and how far off it may be. Lengths in metres, angles in degrees.
# Around the lab arm as measured on 2026-12-23 (lab_arm_model.json).
PRIOR = dict(upper=(.142, .02), fore=(.140, .02), hand=(.26, .04), shoulder=(.11, .03), elbow_radius=(.03, .015),
             wrist_radius=(.045, .015), level=(-3, 8), straight=(-3, 8), wrist=(5, 15))
# The first two are needed for the size; the shoulder height follows from the touches.
RULER = dict(hand="wrist axis (ID 004) to the tip of the stretched middle finger", upper="shoulder axis to elbow axis",
             shoulder="table to shoulder axis", fore="elbow axis to wrist axis")
NEEDED = ("hand", "upper")
PARTS = dict(t="tips", w="wrist", e="elbow")
TOUCH_M, RULER_M = .003, .003        # how exact a touch and a ruler are
NEED = 8


def height(v, part, pose):
    u, f, h, z, re, rw, a0, b0, c0 = v
    a = (pose[2] - arm_model.LEVEL) * arm_model.TURN + math.radians(a0)
    b = a - (pose[3] - arm_model.STRAIGHT) * arm_model.TURN - math.radians(b0)
    c = b + (arm_model.WRIST_STRAIGHT - pose[4]) * arm_model.TURN + math.radians(c0)
    elbow = z + u * math.sin(a)
    wrist = elbow + f * math.sin(b)
    return {"elbow": elbow - re, "wrist": wrist - rw, "tips": wrist + h * math.sin(c)}[part]


def solve(touches, ruler):
    """({name: value}, covariance). touches: [(part, pose)]; ruler: {name: metres}."""
    mean = np.array([ruler.get(n, PRIOR[n][0]) for n in NAMES])
    sigma = np.array([RULER_M if n in ruler else PRIOR[n][1] for n in NAMES])

    def rest(v):
        return np.concatenate([[height(v, part, pose) / TOUCH_M for part, pose in touches], (v - mean) / sigma])
    v = mean.copy()
    for _ in range(50):
        r = rest(v)
        step = np.where(np.arange(9) < 6, 1e-6, 1e-4)
        jac = np.column_stack([(rest(v + step * (np.arange(9) == i)) - r) / step[i] for i in range(9)])
        move = np.linalg.lstsq(jac, -r, rcond=None)[0]
        v = v + move
        if np.max(np.abs(move) / sigma) < 1e-6:
            break
    return dict(zip(NAMES, map(float, v))), np.linalg.inv(jac.T @ jac)


def judge(touches, ruler):
    """(values, errors in m of each touch predicted from all the others, sd of the working heights)."""
    values, cov = solve(touches, ruler)
    errors = []
    for i, (part, pose) in enumerate(touches):
        other, _ = solve(touches[:i] + touches[i + 1:], ruler)
        errors.append(height([other[n] for n in NAMES], part, pose))
    v = np.array([values[n] for n in NAMES])
    spread = []
    for part, pose in (("tips", {2: 1480, 3: 2480, 4: 3000}), ("tips", {2: 1400, 3: 2000, 4: 3500}),
                       ("wrist", {2: 1400, 3: 2500, 4: 3000})):
        step = np.where(np.arange(9) < 6, 1e-6, 1e-4)
        g = np.array([(height(v + step * (np.arange(9) == i), part, pose) - height(v, part, pose)) / step[i]
                      for i in range(9)])
        spread.append(math.sqrt(g @ cov @ g))
    return values, errors, max(spread)


# A wrong ruler length spreads over the other values and leaves small touch errors (upper arm 2 cm
# short: 2 mm of touch error, but the height 13 mm off). So each is measured twice, and it counts
# against the fit when the touches pull a length away from the ruler.
PULL_M, TWICE_M = .0025, .005
GOOD_M, GOOD_SPREAD_M = .012, .010   # largest error of a touch predicted from the others; expected height error


def verdict(touches, ruler):
    """(ok, values, lines of text)."""
    values, errors, spread = judge(touches, ruler)
    lines = ["  " + "   ".join(f"{n} {values[n] * 100:.1f} cm" for n in ("upper", "fore", "hand", "shoulder")),
             "  zero angles off by " + ", ".join(f"{n} {values[n]:+.1f}" for n in ("level", "straight", "wrist")) + " deg"]
    for i, ((part, pose), e) in enumerate(zip(touches, errors), 1):
        lines.append(f"  {i:2} {part:<5} {pose[2]:5} {pose[3]:5} {pose[4]:5}   {e * 1000:+5.0f} mm" + (
            "   <-- does not fit the others" if abs(e) > GOOD_M else ""))
    wild = [n for n in NAMES if abs(values[n] - PRIOR[n][0]) > 2.5 * PRIOR[n][1]]
    pulled = [n for n in ruler if abs(values[n] - ruler[n]) > PULL_M]
    ok = max(map(abs, errors)) <= GOOD_M and spread <= GOOD_SPREAD_M and not wild and not pulled
    lines.append(f"  expected error of the height while working: {spread * 1000:.0f} mm")
    if pulled:
        lines.append("  the touches contradict the ruler (one of these is wrong): " + ", ".join(pulled))
    if wild:
        lines.append(f"  implausible: {', '.join(wild)}")
    return ok, values, lines


def ask_lengths(ask):
    print("\nLengths with a ruler, in cm (from the middle of each round orange cover):")
    ruler = {}
    def number(text, skip=False):
        while True:
            answer = ask(text).strip().replace(",", ".")
            if skip and not answer:
                return None
            try:
                value = float(answer) / 100
            except ValueError:
                value = 0
            if .05 <= value <= .30:
                return value
            print("    a number in cm, 5 to 30")
    for name, text in RULER.items():
        while True:
            optional = name not in NEEDED
            one = number(f"  {text}{' (Enter = skip)' if optional else ''}: ", optional)
            if one is None:
                break
            two = number("    measure it again: ")
            if abs(one - two) <= TWICE_M + 1e-9:
                ruler[name] = (one + two) / 2
                break
            print(f"    {one * 100:.1f} and {two * 100:.1f} cm differ too much: measure both again")
    return ruler


def run(bus, limits, ask=input, key=None, path=None, bench=arm_model.BENCH):
    from lock_pose import typed

    key = key or typed
    if not bus.over:
        raise DemoError("The model is for the arm over the top: calibrate that side first (c in the menu)")
    if any(bus.read(m, TORQUE_ENABLE) for m in JOINTS):
        raise DemoError("Some motors are still locked. Support the arm, run ./demo.sh release, then start again")
    if bench is not None and bench.exists():
        old = json.loads(bench.read_text(encoding="utf-8"))
        print(f"\nThe lab arm was measured on {old['measured'][:16].replace('T', ' ')} with {len(old['touches'])} touches.\n"
              "  1  use that: only if base, hand and table are still mounted as they were then\n"
              "  2  measure again")
        while (answer := ask("1 or 2: ").strip()) not in ("1", "2"):
            pass
        if answer == "1":
            arm_model.save(old["values"], [(t["part"], t["pose"]) for t in old["touches"]], old["ruler"], path)
            print("Model saved. Check it: touch the table lightly with the fingertips, then Enter in the menu must show\n"
                  "'lowest point' within 1 cm of 0. Then set the start pose: 4, then s")
            return 0
    print("\nArm model by touch. Motors loose: support the arm all the time, fingers stretched.")
    ruler, touches = ask_lengths(ask), []
    print(f"\nNow touch the TABLE lightly, hold still and type the part that touches, then Enter:\n"
          "  t fingertips (6 times or more)   w wrist housing (2 or more)   e elbow, if it gets there\n"
          "  u undo the last   f fit   Ctrl+C leave without saving\n"
          "Make the poses different: near, middle and far, the hand steep and flat.\n"
          "Only bare table: not the black board, nothing under the hand.")
    while True:
        pose = bus.positions()
        tips = sum(p == "tips" for p, _ in touches)
        print(f"\r\033[Kfingertips {tips}/6  wrist {sum(p == 'wrist' for p, _ in touches)}/2   shoulder {pose[2]} "
              f"elbow {pose[3]} wrist {pose[4]}   t / w / e / u / f: ", end="", flush=True)
        text = key(.2)
        if text is None:
            continue
        print()
        if text in PARTS:
            again = bus.positions()
            if max(abs(again[m] - pose[m]) for m in (2, 3, 4)) > 12:
                print("  NOT taken: the arm moved, hold it still")
                continue
            near = [i for i, (p, q) in enumerate(touches, 1)
                    if p == PARTS[text] and max(abs(q[m] - again[m]) for m in (2, 3, 4)) < 60]
            touches.append((PARTS[text], again))
            print(f"  {len(touches)}: {PARTS[text]} touches" + (f"  (almost the same as {near[0]}: vary more)" if near else ""))
        elif text == "u" and touches:
            print(f"  removed: {touches.pop()[0]}")
        elif text == "f":
            if len(touches) < NEED or sum(p == "wrist" for p, _ in touches) < 2:
                print(f"  {NEED} touches are needed, 2 of them with the wrist")
                continue
            ok, values, lines = verdict(touches, ruler)
            print("\n".join(lines))
            if ok:
                arm_model.save(values, touches, ruler, path)
                print("  GOOD: model saved. Now set the start pose: 4 in the menu, then s")
                return 0
            print("  NOT good enough, nothing saved. Add touches, or u to take back a wrong one; check the ruler lengths")
        elif text:
            print("  t, w, e, u or f")
