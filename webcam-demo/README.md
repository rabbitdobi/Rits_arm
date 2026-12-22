# Webcam demo

Hand tracking with an ordinary webcam. No depth camera or robot arm is needed.

| Folder | Contents |
| --- | --- |
| [bridge](bridge/hand_control.py) | Shota's program: webcam to the Arduino robot hand, fingers and wrist |
| [VincentMediapipe](mediapipe/VincentMediapipe/README.md) | Right-hand tracker with CSV export, by Vinny, with finger and wrist angles by Ayano |
| [AyanoMediapipe](mediapipe/AyanoMediapipe/README.md) | Ayano's original tracker |

Run from the repository root, after installing the
[tracker's dependencies](mediapipe/VincentMediapipe/README.md#quick-start):

```bash
python webcam-demo/bridge/hand_control.py --dry-run
```

To drive the real hand, install `pyserial` and replace `--dry-run` with
`--port <serial port>`. Use the firmware and `hand_control.py` from the same
version of this repository: the 45-135 degree wrist limit is applied in
`hand_control.py`, not in the firmware.
