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

## P3 torso-relative base heading

The mirror option `--torso-compensation 0.5` subtracts half the estimated torso yaw from the upper-arm yaw before neutral calibration. Zero preserves camera coordinates. One uses body-relative yaw. Only ID 001 is remapped. This is a horizontal rotation, with pitch and roll unchanged. Keep the default zero when turning the chair is intentional control input.

Each right-to-left shoulder and hip axis gives a heading in the horizontal x-z plane. The tracker averages both headings, then smooths torso yaw with a 75 ms exponential time constant. Missing or low-visibility landmarks, reversed or short axes and shoulder-hip disagreement above 35 degrees invalidate that base sample. The base can join after a stable window. No camera-frame substitution occurs during dropout. The log keeps camera heading in skeleton.base, corrected heading in raw.base and smoothed torso_yaw in degrees when enabled.

Run `python3 tools/replay_torso.py /path/to/paired-logs` to compare five weights on relative logs with ID 001. The P0–P2 options and simulated board match replay_quality.py. Two elbow-only recordings are skipped, and one of the remaining 12 never entered LIVE. For each category, divide summed absolute changes in commanded base angle by window count. same_dir divided by turn_n gives agreement with the camera upper-arm change, counting zero motion as a miss.

These overlapping 0.92–1 s windows require all five variants to stay LIVE. Endpoint shoulder and hip yaw changes must agree within 12 degrees. The following are proxies without independent intent or motion labels.

- Body turn: torso change at least 15 degrees with relative upper-arm change at most 8 degrees.
- Arm turn: torso change at most 5 degrees and camera upper-arm change between 20 and 90 degrees.
- Elbow bend: skeleton elbow change at least 45 degrees and relative upper-arm change at most 12 degrees.

| Compensation | Body turn (245 windows) | Elbow bend (99) | Arm turn (2104) | Same direction | Base range boundary frames |
|---|---:|---:|---:|---:|---:|
| 0% | 8.95° | 4.89° | 17.77° | 85.74% | 3597 |
| 25% | 8.23° | 4.58° | 17.42° | 85.79% | 3326 |
| 50% | 7.90° | 4.41° | 17.11° | 86.12% | 2700 |
| 75% | 8.06° | 4.36° | 16.89° | 85.50% | 2459 |
| 100% | 8.29° | 4.49° | 16.71° | 85.60% | 2273 |

All weights yielded 22,036 LIVE frames and two exits. At half compensation, frames without a fresh base update rose from 2,218 to 2,262. Pooled body-turn motion decreased, but only four of eleven active recordings improved. For example, 13:24:25 went from 14.56° to 21.13° over 14 windows. The 14:14:50 recording went from 6.10° to 4.88° over 46 windows and had no qualifying elbow-bend windows. These are tuning results, not evidence of physical accuracy.

For independent validation, record separate repeated trials of chair rotation with arm fixed to torso, arm sweep with torso fixed, and elbow flexion with upper arm fixed. Compare zero and half compensation with the same camera angle and neutral pose. Review measured motor positions alongside commands.

## P4 right-arm preview and overlap recovery

The mirror launcher passes `--right-arm-only` to the vision pipeline. The general tracker still supports two arms. Mirror mode omits the left elbow, wrist and fingers from exported joint data and skips left-arm depth sampling and geometry. Left shoulder and hip references remain internal to overlap and torso estimation. MediaPipe still performs full pose inference. Use the renamed mirror_depth_quality.py alongside the original vision arm_quality.py.

The default overlap response is still a hold. Use `--audit-overlap` alone to record both shadow_elbow and the stricter recovered_elbow candidate without moving on predictions. The experimental `--recover-elbow` option enables that candidate for ID 003 in relative mode when ID 002 is also tracking. It requires a measured anchor within 300 ms and two consistent observations within 100 ms. Current depth, learned arm lengths, shoulder-wrist reach, calibrated skeleton and recent velocity provide consistency checks. Near extension, where surface measurements may violate triangle geometry, use local reach continuity and agreement between raw and stabilized depth and the skeleton. No blind extrapolation. Full upper-arm overlap and missing wrist depth remain holds. Estimated angles never refresh tracking timers, become the next anchor, or fill wrist pitch. The ordinary limits still apply, with the recovery speed capped at the lower of configured speed and 30 degrees/s.

Run `python3 tools/replay_overlap.py /path/to/paired-logs` for the four-axis comparisons. Uses the same simulated board and floor as P3, half torso compensation and the P0–P2 options. The script verifies unchanged LIVE state, elbow measurement timing and other motor commands. Across 12 recordings (11 reaching LIVE), 60 of 4,388 held elbow frames produced estimates, 53 differed from the hold command. The final 14:14:50 run yielded five estimates and zero changed commands. Counts include all hold causes and do not measure actual accuracy.

The synthetic test changes the wrist image projection to match the elbow for five frames in clear sequences, keeping world landmarks and depth intact. This tests projection gating only. The reference is unmodified replay, not a measured true joint angle. Over 3,515 masked frames, 1,095 qualified for estimates. Their mean absolute elbow-command difference from reference fell from 4.01 to 3.20 degrees. Across all masked frames it fell from 5.02 to 4.74 degrees. Results are for development data, no independent hardware validation.

## Mirror dashboard

The mirror launcher uses a fixed 1184 x 608 preview and recording layout. D cycles through camera, depth and pose-only views. The selected view is recorded, including any camera footage shown before switching views. V changes the displayed skeleton only. S stops, G requests resumption, and Q or Escape exits.

The panel shows the last completed control tick, normally one frame behind the image. GOAL is the commanded motor position and ACTUAL is the latest position read from the bus, both in degrees relative to the locked starting pose. The central mark is zero. White ticks show goals and colored dots show readings on a +/-90 degree scale. Larger values remain visible numerically. Guard IDs indicate previously detected contact and a retained travel constraint, not continuous contact. The depth counter measures valid sensor samples, so 3/3 can still coincide with a projection overlap and held angles.

## P5 offline shoulder and elbow depth masking

Run `python3 tools/replay_akc.py /path/to/paired-logs` with the matching fingers depth metadata files beside the human-arm logs. The CSV ends with pooled frame-weighted results. No launcher or motor path imports the estimator.

Inspired by [Seeing Through Occlusion](https://arxiv.org/abs/2606.19240), this variant uses calibrated D455 camera rays and wrist-centered forearm geometry. For each joint it considers the previous depth on the current ray and halfway steps toward nearby ray/sphere roots. It ranks combinations by depth drift, bone lengths, shoulder width when available and calibrated pose agreement. Only clear measurements update the 20–90 sample history. A reference expires after 350 ms. Both tests require consecutive proposals within 100 ms agreeing within 8 degrees.

* Real overlap audit, 12 four-axis sessions, 11 reaching LIVE. Of 4,388 held elbow frames, 1,561 had projection overlap. P4 reported 60 candidates. P5 reported 139, including 89 additional frames and two upper-arm overlaps. Ten P4 frames were absent from P5. The final 14:14:50 session yielded 5 and 14 respectively. P5 does not apply all P4 motor eligibility checks. There is no reference angle during actual occlusion.
* Masked audit. Hide right shoulder and elbow XYZ for the first five frames of each 19-frame block. Keep 2D landmarks, wrist measurements and world pose. The unmasked replay supplies LIVE intervals and evaluation eligibility. Compare against raw D455 flexion on clear frames with prior anchors. This isolates missing depth while preserving image cues that can fail during real overlap.
* Across 4,342 scoreable frames, using the last measured angle on rejected frames, mean absolute error fell from 9.506 to 7.736 degrees (all_hold_deg and all_akc_deg). In the latest recording it fell from 7.961 to 6.941 degrees. These are angle errors before motor filtering.
* Other means use the same 1,969 accepted, comparable frames. Holding the angle gave 6.648 degrees, calibrated pose 8.837, previous shoulder and elbow depths on current rays with current wrist 2.820, and P5 2.746. Errors above 20 degrees numbered 165 for hold, 47 for current rays and 42 for P5. Elbow Z error barely changed from 23.605 to 23.601 mm.

Most angle improvement on accepted frames came from current image coordinates and wrist data. The comparison conditions on P5 acceptance and does not establish standalone coverage for the simpler method. Keep this offline pending independent occlusion references and command continuity checks through reacquisition.
