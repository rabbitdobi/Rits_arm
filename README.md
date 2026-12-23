# Rits_arm

A robot arm and five-finger hand that copy your right arm and hand, seen by a depth camera.
PBL2 team project.

## How it works

```mermaid
flowchart LR
    A[RealSense D455<br/>color + depth] --> B[MediaPipe<br/>arm and hand tracking]
    B --> C[Python control<br/>mapping and limits]
    C -->|U2D2| D[4 XM430 motors<br/>base, shoulder, elbow, wrist]
    C -->|USB serial| E[Arduino hand<br/>5 fingers + wrist rotation]
```

Everything runs in Python on one Linux laptop. ROS is not used.

## Repository layout

| Folder | Contents |
| --- | --- |
| [teleop](teleop/README.md) | The main program: arm mirroring and hand control |
| [firmware](firmware/arduinohand/arduinohand.ino) | Arduino program for the robot hand |
| [webcam-demo](webcam-demo/README.md) | Hand tracking with an ordinary webcam, with or without the robot hand |
| [docs](docs) | Operating guide, setup notes and experiment records |

## Get the code

```bash
git clone https://github.com/rabbitdobi/Rits_arm.git
cd Rits_arm
```

To update an existing copy, run `git switch main` and then `git pull --ff-only`.

If you used the old `linux-demo` folder, follow
[these steps](docs/operating-guide.md#moving-from-the-old-linux-demo-folder) to keep your calibration.

## Run it

**With a webcam only** (Python 3.10 or newer): follow the
[tracker's quick start](webcam-demo/mediapipe/VincentMediapipe/README.md#quick-start).

**With the robot** (Ubuntu, D455, U2D2 and the powered arm):

```bash
cd teleop
./demo.sh setup          # first time only
./demo.sh check          # read-only motor check, no movement
./demo.sh probe          # camera preview
./demo.sh cable-limits   # once: measure how far the base may turn
./demo.sh mirror --joints 3   # elbow only, for the first test
./demo.sh flash-hand     # once: upload the hand firmware
./demo.sh wrist-limits   # once: measure the hand's wrist stops
./demo.sh mirror-hand    # whole arm and hand
./demo.sh                # every day: a menu with the arm's state and all steps
```

> **Before powering the arm**, read the [operating guide](docs/operating-guide.md).
> Keep the space around the arm clear and the motor power switch within reach.
> Support the arm whenever torque is off, because it will drop.

Chinese installation and wiring notes: [docs/setup-zh.md](docs/setup-zh.md).

## Tests

The tests need no camera or robot. With the dependencies installed, run from the repository root:

```bash
python -m unittest discover -s teleop/tests
python -m unittest discover -s webcam-demo/mediapipe/VincentMediapipe/tests
```

## Team

| Member | Work |
| --- | --- |
| Ayano | MediaPipe hand tracking, finger and wrist angles |
| Shota | Robot hand firmware and the webcam-to-hand bridge |
| Vinny | Depth camera tracking, arm mirroring and system integration |

Videos and test logs are kept in a separate private repository. Do not commit them here.
