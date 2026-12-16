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

## P2 depth quality and overlap audit

Both switches are opt-in. Use the same build for baseline and candidate runs.

- `--audit-overlap` writes depth_status and shadow_elbow to the mirror log. Overlap candidates require visible shoulder, elbow and wrist, usable current depth, a learned length reference, and agreement of current depth angle with both calibrated skeleton (15 degrees) and stabilized depth (12 degrees). A candidate never replaces a missing input. Upper-arm overlap remains excluded.
- `--depth-guard` reduces the update weight of accepted depth-fused elbow readings when segment lengths or depth quality are suspect. A rolling median uses up to 90 plausible visible samples, with 20 required before relative length checks. These are surface measurements. At 20 Hz the guard keeps 75% of the usual angle update on flagged frames. It does not reject samples, change the outlier check or synthesize commands during loss.

Run `python3 tools/replay_quality.py /path/to/paired-logs > /tmp/quality.csv` for relative runs with the same simulated board and floor assumptions as above (825 and 860). The script checks identical state and command sequences for audit-only and identical accepted elbow timestamps for the guard. Each run includes the P0/P1 reference, audit only, and audit plus guard.

Across 14 paired logs, 13 reached LIVE. Out of 17,835 consecutive accepted elbow pairs, changes above 15 degrees fell from 348 to 330. Immediate reversals with both steps above 5 degrees fell from 64 to 59. No reduction in held frames was observed. These proxies include genuine rapid motions. There is no independent angle reference. The 354 shadow candidates are unvalidated. The same logs were used during tuning.

The test_step_response synthetic 20 Hz step from 45 to 65 degrees reaches 90% of its filtered change at 150 ms for normal depth with either setting. With a sustained simulated 60 mm wrist depth spread, this changes from 150 to 200 ms. This measures filter response only. Compare against a separate recording with rapid bends and stationary holds before selecting live defaults.
