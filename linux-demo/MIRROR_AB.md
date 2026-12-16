# Mirror control experiments

All three mirror flags are optional and off by default. This branch is for evaluation.

- `--shoulder-floor N` sets an additional lower bound in ID 002 encoder counts for relative tracking. Only use a clearance value independently verified for the setup. The lock must be at or above that floor. A stop still holds the measured pose, including after drift. This software target bound does not guarantee mechanical clearance.
- `--adaptive-shoulder` fits 40 degrees of downward operator movement into available travel, limited by the requested gain. Upward gain stays unchanged. A reduced downward slope trades amplitude for fewer clipped commands.
- `--soft-return` starts the returning joint at up to 30 degrees/s and restores its speed cap over 80 ms after at least 100 ms from first missing observation to accepted recovery. Long losses retain the existing resynchronization logic.

## Offline reproduction

From linux-demo, run `python3 -m pytest -q mediapipe/VincentMediapipe/tests` and
`python3 tools/replay_ab.py /path/to/paired-logs 825 860 > /tmp/comparison.csv`.
The numbers are simulation inputs (contact position and candidate floor), not calibrated hardware settings.
Supply one mirror and one human-arm JSONL per timestamp, optionally gzipped. Keep logs and video out of the public repository.

The replay uses the original 5-second delay, end alignment and simplified velocity/acceleration model. It compares baseline, adaptive only, floor only, both (mapped), and both plus soft return (combined). The simulated board clips shoulder position and removes downward velocity. It omits gravity, load, drivetrain compliance and USB timing. The replay does not reproduce manual keys.

Divide floor_goal by shoulder_live for commanded floor occupancy. Contact frames and below-board commands are separate counts. Elbow returns include intervals of 0.1–1 s between accepted samples with an intervening frame, including outlier rejection. Fast returns exceed a 30 degree/s first-step reference, not a measured speed. Divide elbow_error_sum_deg by live to obtain mean absolute target-to-command difference, not physical angle error. Compare travel too, since compression can hide a loss of motion.
