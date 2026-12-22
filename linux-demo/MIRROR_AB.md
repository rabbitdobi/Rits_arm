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

## P6 offline continuity and reacquisition

Run `python3 tools/replay_continuity.py /path/to/paired-logs`. Both streams use clear raw D455 flexion and the same confirmed P5 estimates. The P5 stream holds its last output, including a previous estimate, until the next update. This differs from the P5 masking audit above which falls back to the last measured anchor. P6 can also use current rays with previous Z for up to 180 ms with visible pixels, valid wrist, pose agreement and no upper-arm overlap. Estimates never refresh the depth anchor. P6 limits estimate steps to 360 degrees/s and blends back toward fresh readings at 240 degrees/s or a larger error-dependent step capped at 24 degrees. Elapsed time for these steps is capped at 50 ms. Ordinary uninterrupted measurements pass through unchanged.

12 development recordings, results before motor filtering. A gap qualifies if it contains an overlap (actual) or a scheduled mask (masked). Real update counts exclude 19 overlap frames before initialization. Sustained counts are runs of at least three consecutive scored updates. Return steps use the first clear reading after a gap. Peak steps use the maximum absolute change across the first five consecutive clear readings including the return step. Interrupted windows are excluded from the peak and delay statistics. P95 uses nearest rank.

| Actual overlap metric | P5 stream | P6 stream |
| --- | ---: | ---: |
| Updated frames out of 1,542 | 139 | 228 |
| Sustained runs | 21 | 26 |
| Absolute step P95 during overlap, including holds | 2.11° | 3.76° |
| First return step P95, 322 returns | 88.34° | 24.00° |
| Five-frame peak P95, 122 complete windows | 87.32° | 24.93° |

On those 122 windows P6 differed from the returning raw readings by 6.56° on average. Six never came within 3° in five frames. Among the other 116, P95 time to first enter that band was 193.8 ms. P5 snaps to the reading immediately. This measures smoothing delay, not end-to-end hardware latency. The final 14:14:50 run had 14 vs 20 updates in 90 overlap frames, three sustained runs each and 62.56° vs 24° P95 first steps over 32 returns.

On 4,342 scoreable masked frames P5 and P6 had 1,969 and 2,741 updates, with mean absolute angle errors of 7.278° and 7.066°. A slower initial prototype reached 10.086°. These settings were tuned on the same logs. Larger in-gap steps can reflect either motion or noise. Real occluded angles are unknown. Keep P6 offline until a second viewpoint and actual command traces can confirm motion and lag.

## P7 motion-adaptive angle replay

Run `python3 tools/replay_adaptive.py /path/to/paired-logs`. The P6 replay still produces the same CSV on all 12 logs. The P7 class is offline only. It estimates velocity from prior outputs with a 240°/s clamp and clears motion history on holds or gaps over 100 ms. It uses a one-step forecast only with a current accepted estimate, never moving beyond that estimate. A ray fallback gets less weight than confirmed AKC at low speeds. Larger changes and faster motion raise the weight. On return, two consecutive measurements agreeing within 12° allow faster catch-up. Steps while catching up remain capped at 24°. Once caught up, ordinary measurements pass through, so later steps may exceed that value.

| Real overlap, development logs | P6 | P7 |
| --- | ---: | ---: |
| Updates in 1,542 frames | 228 | 229 |
| In-gap absolute step P95 | 3.755° | 3.420° |
| First step P95 over 322 returns | 24° | 24° |
| Peak step P95 over 122 five-frame windows | 24.932° | 25.101° |
| Mean difference from returning raw readings | 6.558° | 5.793° |
| Time to first reach ±3°, P95 among hits | 193.8 ms | 159.4 ms |
| No hit within five frames | 6 | 1 |
| Outside ±3° at frame five | 7 | 1 |
| Left ±3° after a hit within the window | 3 | 0 |

The final 14:14:50 run had ten complete windows. Time to first hit P95 fell from 111.4 to 55.8 ms, with 20 updates for each method. Its in-gap P95 step increased from 4.987° to 5.098°. A trial that kept smoothing every frame for five frames after return caused 15 real windows to leave the band after a hit and was discarded.

For 4,342 masked frames, MAE changed from 7.066° to 7.029°. Where the previous frame also has a LIVE reference, deltaMAE compares signed frame changes. quietStep measures mean absolute output movement on 1,022 frames with reference changes at most 1° (1.176° to 1.088°). fastMAE uses 967 frames with reference changes at least 5° (12.466° to 12.408°). These are noisy depth proxies. Actual occluded angle accuracy and hardware latency remain unknown. All settings were developed on these logs.

## P8 local depth audit

Run `python3 tools/audit_holds.py /path/to/paired-logs` for P7 holds. In 12 December runs, 1,313 initialized overlap frames had no P7 update. Among these, 829 lacked an accepted anchor within 350 ms, 295 lacked at least one valid shoulder/elbow/wrist XYZ, 283 had local depth failures and 70 had wrist depth failures. Only 27 of the latter also had a recent anchor, visible shoulder and elbow, and pose angle. Categories overlap. P7 already discards shoulder and elbow depth during overlap. Restoring wrist Z alone leaves other gates in place. No raw depth grids were available for these runs.

For future capture, append `--log-depth-patches` to an existing mirror invocation, or run camera only from linux-demo with `python3 mediapipe/VincentMediapipe/main.py --realsense --arm-tracking --right-arm-only --no-hands --log-depth-patches`. Off by default. Each human-arm JSONL row gets right_depth_patch with meters_per_unit and z16le, a map of joint names to Base64 little-endian 17×17 unsigned 16-bit aligned depth arrays. Only visible right shoulder, elbow and wrist points with full neighborhoods are included. No additional RGB is stored. Existing uploads include these logs. The controller receives the original frame. Recording overhead on hardware is unmeasured.

Run `python3 tools/replay_patches.py /path/to/output` with NumPy. Use separate directories for original .depth-samples folders and patch-enabled .human-arm.jsonl or .jsonl.gz files of the same sessions to avoid double counting. The audit rejects sparse, one-sided, mixed-depth and nonplanar neighborhoods. Compare local plane and median predictions against logged center-valid 3×3 medians after removing a square. Six older sessions (Nov 20 and Dec 4) supplied 535 labeled frames and 1,381 valid right-arm references.

| Mask | Accepted | Plane MAE | Median MAE | Median P95 |
| --- | ---: | ---: | ---: | ---: |
| 3×3 | 1,360 | 0.82 mm | 0.58 mm | 2.00 mm |
| 7×7 | 1,262 | 1.44 mm | 1.35 mm | 4.00 mm |

Only 9 of 156 naturally invalid depth points yielded candidates (8 elbows and 1 wrist). Their true depths are unknown. A smooth foreground surface can hide the entire joint. This audit estimates local surface depth at existing pixels and cannot identify a fully hidden joint. No estimates drive motors. Replaying the 535 frames after converting to the compressed JSONL patch format reproduced the original statistics exactly.
