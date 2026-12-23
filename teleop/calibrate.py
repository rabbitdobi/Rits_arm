"""Guided calibration after mounting the arm: leaning side, base range, start pose."""
import arm_model
import arm_side
import cable_limits
import go_pose
import lock_pose
from xm430_arm_demo import JOINTS, TORQUE_ENABLE, DemoError


def run(bus, limits, ask=input, key=lock_pose.typed):
    if any(bus.read(m, TORQUE_ENABLE) for m in JOINTS):
        raise DemoError("Some motors are still locked. Support the arm, run ./demo.sh release, then start again")
    print("\nCalibration, motors loose: support the arm all the time.\n\n"
          "1/3  Which way does the arm work?\n"
          "  1  over the top: the forearm comes down from above (base mounted turned by half a turn)\n"
          "  2  as before: the forearm folds up from below")
    while (answer := ask("1 or 2: ").strip()) not in ("1", "2"):
        pass
    side = "over" if answer == "1" else "under"
    was = bus.over
    bus.over = side == "over"
    try:
        while True:
            ask("Hold the upper arm raised, leaning to the side where it will work, press Enter: ")
            shoulder = bus.positions()[arm_side.SHOULDER]
            if 0 <= shoulder <= arm_side.UPRIGHT:
                break
            print(f"  The shoulder reads {shoulder}: the upper arm leans to the other side (or its count is off, "
                  "then Ctrl+C and reboot the motors)")
        print("\n2/3  How far the base may turn")
        # Measured into a new file: nothing of the old limits, of any joint, is carried over.
        path = arm_side.own(cable_limits.PATH, side)
        fresh = path.with_name(path.stem + ".new.json")
        fresh.unlink(missing_ok=True)
        low, high = cable_limits.measure(bus, limits, (1,), fresh, ask)[1]
        if low < 300 or high > 3795:
            print(f"  NOTE: the range {low}..{high} is close to the motor's 0/4095 mark. Turn the base mount so "
                  "that its middle is near 2048")
    except BaseException:
        bus.over = was
        raise
    start = arm_side.own(go_pose.PATH, side)
    for old in (path, start):
        if old.exists():
            old.replace(old.with_name(old.name + ".old"))
            print(f"  Old {old.name} is void (kept as {old.name}.old)")
    fresh.replace(path)
    arm_side.store(side)
    if side == "over":
        # The base sits anew: height and maybe more have changed.
        if arm_model.PATH.exists():
            arm_model.PATH.replace(arm_model.PATH.with_name(arm_model.PATH.name + ".old"))
        print("\n3/3  Next measure the arm model: m in the menu (./demo.sh measure-model), then set the start pose with 4")
        return 0
    print("\n3/3  Start pose. Set the arm as it should start; when all joints are locked, s Enter saves it.")
    # No short cut to mirroring from here: the directions have to be tested first.
    result = lock_pose.run(bus, limits, key=key, menu=False)
    if not start.exists():
        print("\nNO START POSE SAVED yet: 4 in the menu (./demo.sh lock-pose), then s")
    else:
        print("\nCalibrated. Now test one joint at a time: t in the menu (./demo.sh mirror --auto-start --joints 2)")
    return result
