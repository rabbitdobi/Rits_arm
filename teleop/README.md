# Teleoperation

The main program: a D455 depth camera tracks your right arm and hand, and the
robot follows. Start with the [operating guide](../docs/operating-guide.md).

| Path | Contents |
| --- | --- |
| `demo.sh` | Launcher for every step; `./demo.sh help` lists them |
| `linux_teleop.py` | Command line and main control loop |
| `arm_mirror.py` | Human joint angles to robot joint goals, with limits and stops |
| `hand_link.py` | Finger and wrist values to the Arduino |
| `xm430_arm_demo.py` | Dynamixel motor communication |
| `vision/` | Camera input, pose and hand tracking, preview window |
| `models/` | MediaPipe model files |
| `tools/` | Offline replay and log analysis; no motor output |
| `tests/` | Unit tests; no hardware needed |

`calibration/` and `vision/output/` are created on each computer and are not in git.
