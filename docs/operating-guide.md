# Operating guide

Run every command from the `teleop` directory unless it says otherwise.

## Moving from the old `linux-demo` folder

Only for a computer that ran the demo before the folder was renamed. Calibration files and logs are not in git, so move them once:

```bash
git switch main
git pull --ff-only
cd teleop
./demo.sh migrate
./demo.sh setup
```

Check that `teleop/calibration/` holds your files, then run `./demo.sh check` before moving the arm.

## Shortcut: `./demo.sh`

Get the latest code, then run each step with one word from the `teleop` directory:

```bash
cd ~/Rits_arm_linux && git pull --ff-only && cd teleop && chmod +x demo.sh
```

| Command | What it does |
| --- | --- |
| `./demo.sh setup` | First time only: create `.venv` and install dependencies |
| `./demo.sh check` | Read-only XM430 check; the arm does not move |
| `./demo.sh probe` | D455 color and depth preview |
| `./demo.sh camera` | D455 hand tracking preview; the arm does not move |
| `./demo.sh teach` | Record the neutral pose and six 20 mm offsets to `calibration/bench_<time>.json` |
| `./demo.sh arm` | Live arm mapping with the newest calibration |
| `./demo.sh mirror` | Copy your right arm's joint angles to the robot; no teaching (see below) |
| `./demo.sh mirror-hand` | Mirror plus the Arduino hand on the arm: fingers and wrist rotation follow your right hand (`--fix-wrist 10 --twist-wrist`: the hand turns only on a clear twist) |
| `./demo.sh wrist-limits` | Find and save the hand's wrist-rotation stops (once, before `mirror-hand`) |
| `./demo.sh hand` | Arduino five fingers only |
| `./demo.sh both` | Arm and hand together |
| `./demo.sh release` | Turn off arm torque; support the arm first |

### Mirror mode: your arm drives the robot's joints

| Your right arm | Robot motor |
| --- | --- |
| Upper arm (shoulder→elbow) swinging left/right | 001 base |
| Upper arm raised/lowered | 002 shoulder |
| Elbow bend | 003 elbow |
| Hand bent up/down from the forearm | 004 wrist pitch |

Angles come from two sources checked against each other: MediaPipe's own 3D skeleton (pose world landmarks), which is smooth, and the D455's measured joint depth. For the shoulder and elbow, when the two agree within 15° they are averaged (`[fused]` in the top bar); when depth hits a clothing edge or hole the skeleton alone is used (`[world]`). Mirroring also starts only when the D455 measures your right shoulder 0.7–2.5 m away, so people in the background are ignored.

1. Put the D455 at about chest height, facing the spot where you will stand, 1.2–1.5 m away. Move the terminal aside so the preview window is visible.
2. Run `./demo.sh mirror --joints 3` first: only the elbow moves. Hold the arm still in a raised pose with one hand and press Enter with the other: the motors lock there and you can let go.
3. Within 5 s, walk into place and hold your right arm still. Mirroring starts by itself (top bar shows `LIVE`). No key is needed.
4. Bend your elbow slowly. If the robot bends the wrong way, quit and add `--signs 1,1,-1,1` (one value per motor 1–4; -1 reverses that motor). Repeat with `--joints 2`, `--joints 1`, `--joints 4`, then all four.

**Cable limits (do this before mirroring).** The motors themselves have no useful limits (0..4095). Run `./demo.sh cable-limits` once: with torque off, turn the base (ID 001) by hand to the last position where every cable still has slack, one way and then the other. The result is saved in `calibration/cable_limits.json` on this computer and applies to every mirror run, whatever the start pose; 5° is kept free at both ends, and a start outside the limits is refused. Measure with the other joints where the cable is tightest: the limit does not know about combinations. Measure again after moving a cable or the hand. The shoulder, elbow and wrist have no cable limit, so watch their cables; `--joints 1,3` measures the elbow as well if its cable pulls.

Each motor also stays within ±120° of its pose when the motors locked, except the base, which gets ±45° until its cable limit is measured (set it per joint for IDs 1-4, e.g. `--range-deg 45,45,80,45`) and moves at most 150°/s by default (up to `--speed-deg 180`; at 90°/s it lagged fast arm moves by up to ~40°, bench 2026-12-18) (`--range-deg`, `--speed-deg`; `--gains 1,1,1,0.5` scales a joint). A bad frame is ignored and the arm holds. If you leave the picture for more than 1 s, the robot holds; when you come back and stand still it resumes from where it is, without a jump. **S** stops until you press **G**; The program follows only the person it started with: others in the picture are ignored, and if you are hidden or leave, the arm holds until you are back in about the same place. **R** recalibrates for a new operator (the robot holds, 5 s to walk in, then the new person's steady pose maps to where the robot is now, without a jump; the ±range still counts from the lock; after **S**, R only re-maps and **G** still resumes; ignored with `--absolute`); **Q** exits. After exiting, support the arm and run `./demo.sh release`.

The base follows the direction your **upper arm** points (seen from above); bending only the elbow does not turn it, and it ignores changes under 5° (`--base-band-deg` to change it). While your upper arm hangs straight down it has no direction: mirroring starts without the base, and the base joins, without moving, once you lift the upper arm and hold it still for a moment. The shoulder (ID 002) never goes below 850 counts (`--shoulder-board`; the upper arm meets the board at about 817-825, and pushing there tripped its overload protection on 2026-12-16), so lock it with the upper arm raised (about 1050-1200) to leave room to go down; locking below 850 is refused. `--shoulder-down-deg N` adds a cap of N° below the start. If any motor still lags its goal without moving, mirroring stops pushing it that way for the rest of the run and the top bar shows `ID002 blocked`. If a motor does trip (`Hardware error occurred`), support the arm and run `./demo.sh reboot-motors`. Before a run, check that `./demo.sh check` shows ID 001 near the middle (about 2048); near 0 or 4095 it can turn only one way.

### Hand on the arm: `mirror-hand`

The Arduino hand (`/dev/ttyACM0`, override with `HAND=...`) now sits on the arm. Once:

1. Upload `firmware/arduinohand/arduinohand.ino` with the Arduino IDE. It takes six values (five fingers, then the wrist) and passes the wrist value straight to the servo. The wrist stays unpowered after a reset until the first six-value line, then turns at most about 125°/s. Lines that are not exactly 5 or 6 numbers in 0-180 are ignored. Older firmware ignores the wrist; the dashboard then says `OLD FIRMWARE`.
2. `./demo.sh wrist-limits`: type servo values (start near 90, move in steps of about 10) until the wrist reaches its end stop one way, type `palm`; turn it to the end stop the other way, type `back`; then `q`. The middle of the two stops (palm facing the side, thumb up) becomes the neutral; type `neutral` at another value only if the middle is not that pose. A value can be saved only after the Arduino has confirmed it. This writes `calibration/hand_wrist.json`. Until the file exists, `mirror-hand` leaves the wrist off and moves the fingers only.

**Travel conflict.** If a stall would leave no room between the allowed limits, the panel shows **STOPPED** and the motor ID. The controller requests a hold at the measured positions, checks the goal registers, and stops sending hand packets. G and R cannot clear this fault. This does not disable torque or verify that the arm is stationary. Support the arm and check the load, power and clearance before exiting and re-locking. Do not lower the board limit to clear a conflict.

**Heavy shoulder.** With the hand on the arm, ID 002 rests about 3° below its goal. An upward lag is therefore treated as load, not as an obstacle, and never lowers the upper limit (before 2026-12-22 it did, until the run stopped with a travel conflict). The push is limited instead: the goal stays at most 6° above the shoulder's real position, also while it moves (so it rises more slowly under load), and after 5 s above 700 mA it eases off to 3°. The panel then shows **Heavy**; lower your arm or bend your elbow and it follows again. A real obstacle above the arm is noticed only through this limit, so keep the space above clear. Downward contact (the board) backs off as before. The log field is `lift`.

**Set a pose joint by joint.** `./demo.sh lock-pose` shows the live number of one joint; turn it by hand, press Enter and it locks there, then the next (`b` goes back one). With all four locked the arm holds itself and the readings are printed and saved in `calibration/locked_pose.json`. Then `r` loosens the arm, after you support it, `s` saves the pose as the start pose, `q` leaves it locked, and from the menu `2` or `3` goes straight on to mirroring.

**The menu.** `./demo.sh` without a step shows the arm's positions, supply voltage and problems, and starts the everyday steps by key: start pose, mirroring, release, reboot, upload, update. Before the arm moves it first clears a motor error (reboot), which asks you to support the arm. A locked arm goes on from where it is, without being loosened.

**Two ways to mount the arm.** *Under* (up to 2026-12-23): the forearm folds up from a low upper arm and hardly reaches the table. *Over the top*: the base is mounted turned by half a turn and the forearm comes down from above; it reaches things on the table about 10-38 cm from the base. After changing the mount, `./demo.sh calibrate` (`c` in the menu) asks for the side, measures the base range and sets the start pose. The old limits and start pose are void from then on (kept as `.old`), also when changing back. Until it is calibrated, an arm leaning to the other side is not started. Then test the directions one joint at a time (`t` in the menu) before mirroring with all of them. The shoulder number shown is turned around over the top, so higher always means up.

**Let the arm go to the start pose by itself.** `./demo.sh go-pose` locks the arm where it lies and moves it at about 12° per second, one joint at a time: elbow and shoulder up first, base last. **Enter stops it.** It also stops, still locked, when a joint does not follow. Clear the space around the arm first; it has no sensor for obstacles. `./demo.sh mirror-hand --auto-start` does the same and then starts mirroring. The built-in start pose is 1953/1156/1642/449 (bench 2026-12-23).

**Limits from a model (arm over the top).** `arm_model.py` works out where elbow, wrist, palm and fingertips are and keeps all of them 2 cm above the table, the hand clear of the arm's base, and the palm at most 36 cm from the base axis (at 41 cm the shoulder cannot lift). The arm always stops high enough for a whole fist, however open the hand is: with the palm down that is a palm height of about 10.5 cm. A flat hand therefore stops well above the table. If a sagging arm still leaves the fingers less than 1.5 cm, they wait and the panel says HAND LOW: raise your arm a little and they close. At a limit the hand slides along it and the panel says which one it is. Coming down it moves at 0.2 m/s at most and at 0.04 m/s near the table. The start pose and the whole way to it are checked in the same way. The model knows the table and the arm, but nothing that stands on the table.

The lengths and heights are measured with `./demo.sh measure-model` (`m` in the menu): the hand and the upper arm with a ruler (shoulder height and forearm if you like), then with loose motors at least 6 light touches of the bare table with the fingertips and 2 with the wrist, in different poses. Lengths, shoulder height and joint zero angles are fitted to them, and every touch is checked against the others (12 mm at most). In a simulation this gives the working height to about 5 mm. A good start pose is shoulder 1950, elbow 2500, wrist 3500 (palm 29 cm out, 14 cm high). Without a measured model the arm over the top does not move by itself. The lab arm was measured on 2026-12-23 (`lab_arm_model.json`: upper arm 14.2, forearm 14.2, wrist axis to fingertip 26.2, shoulder 11 cm high; a touch that was not used in the fit was predicted to 3 mm); `m` offers these values as long as the mount is unchanged. With the hand level the palm touches before the fingertips; its thickness is in the model. Fingers bent by pressing gave a touch 25 mm off, so touch lightly. Measure again if the arm, the hand or the height above the table changes; calibrating the base (`c`) voids it.

**The palm follows your hand (arm over the top).** Mirroring with all four joints no longer copies each joint. The robot's palm copies the path of your hand relative to your shoulder, 0.8 cm per cm (`--hand-scale`): up is up, reaching out goes away from the base, sideways turns the base. "Out" is the way your arm points when it starts. The robot's hand stays as level as in the start pose up to a palm height of 16 cm, where it grasps, and points up more and more above that; bending your wrist does nothing. Higher up it also tilts, up to 70°, when you pull your hand in: that is how the palm comes nearer than a level hand allows. The palm can be about 26-36 cm from the base near the table and about 19-36 cm between 30 and 41 cm up; where both cannot be had, height comes first. Pulling in with a cup in the hand tips it: `--level-hand` (`./demo.sh mirror-hand --auto-start --fix-wrist 10 --level-hand`) turns this off. The loaded shoulder is the slowest joint and the others wait for it, so a lift takes 1-2 s. The palm comes about 0.3 s after your hand. Making up for that by running ahead of the hand was tried and taken out: it doubled the shaking. A resting hand is measured about 1 cm to and fro; the palm then stays where it is until the hand has gone about 0.6 cm, and slow movements are followed with that much slack. Going on beyond that does not count, like a mouse at the edge of the screen: turn back and the arm follows at once. So the robot is not always at the same place for the same place of your hand; look at the robot, not at your hand. All joints hold while your wrist is not seen. `--by-joint` gives the old way back; the menu's `t` still tests one joint alone.

**The shoulder under load.** It rests 1-2° below its goal. A lost camera frame used to take that reading as the new goal, and the arm sank a little each time (14° in the 2026-12-23 17:34 run). With the arm model it now keeps its goal unless it was just rising, and the limits are judged with the sag.

**The arm in 3D.** With the arm over the top the live window has a third part, ROBOT: the arm at its motor readings, over the table. The blue line is the goal, the curve on the table is how far out the palm may be, and the upright line shows the lowest point; its colour turns gold within 1 cm of the limit and red beyond it. After a stop it shows the last reading. The base's direction is counted from the start pose. The hand (Hiwonder uHand UNO) is drawn as the Arduino was last told: fingers and wrist servo.

**Turning the hand while mirroring.** With the fixed wrist (menu `2`), J and K turn the hand by 10° each way while LIVE; the angle is kept for the next start. Close to the table it may wait until you raise your arm.

**Turning the hand by a twist (menu `3`).** The robot's hand has two positions: palm down (10, for a sponge) and sideways (90, for a bottle). Hold your arm still and turn your forearm clearly, about a quarter turn: after 0.6-0.9 s the hand turns to the side; turn back the same way and it goes palm down again. Turning while the arm moves does nothing, because every reaching or lifting arm turns by itself. The hand never turns while it holds something; closing it on the way stops the turn (`HELD`), and a new twist after letting go finishes it. K (side) and J (palm down) do the same from the keyboard. In 13 minutes of recorded work without a wish to turn it turned once by mistake, and 9 of 10 simulated quarter turns were recognised; not yet measured on the real hand. The older way, the hand copying the angle of your palm all the time, is still there without `--fix-wrist`: `./demo.sh mirror-hand --auto-start`.

**The hand in the limits.** Bent fingers and the hand's turn count too (`hand_shape.py`, sizes estimated from photos, about 1 cm). With the palm down a half-closed hand reaches about 2 cm lower than an open one, so the fingers stop closing close to the table and the panel says `HAND LOW, raise your arm`; opening is never refused. With the palm sideways the hand closes at any height. Wrist servo value 90 is taken as sideways, 0 and 180 both as palm down. Check once that the hand in the 3D view is turned like the real one: if 90 is not sideways, the limits are wrong for the hand.

**Shoulder load.** The shoulder (ID 002) carries the whole arm, and most of all with the elbow stretched. After 5 s above 700 mA it eases off, and when its average load over about 10 s passes 750 mA the panel shows `TIRED`: the arm then lowers itself in small steps and does not push hard again until it has rested. Lower your arm and bend your elbow. Keep the space under the arm clear. This is there to avoid the motor's own overload trip, which cuts its torque and drops the arm; it does not work after S, so do not leave the arm stretched out there.

**Supply voltage.** The arm runs from the Kobuki's `12V 5A` output, so from its battery. The XM430 needs at least 10 V and reports a hardware error below 9.5 V, which ends the run (12-22 19:35: 8.4 V). Mirroring therefore prints the voltage at the start and refuses below 11.0 V, slows down below 10.5 V, and pauses below 9.8 V until it has been back for 1 s. If it stays low for 5 s, or pauses 3 times in 30 s, the arm stops: charge the battery or check the power cable, then press G. The log fields are `supply_v` and `supply_hold`.

**Why a run ended.** `output/mirror-<time>.end.json` stores the reason (`user_exit`, `window_closed`, or `error` with its message) and the last arm state. `motors` lists each motor's error code (0x01 input voltage, 0x04 overheating, 0x20 overload) and whether its torque is still on. `hold` says whether the final stop command was read back from the motors. `running` means that the program was killed or lost power.

**Tracking.** The log's `state` records engagement. The separate `tracking` field records accepted joint measurements. During LIVE, PARTIAL allows the hand to follow while at least one enabled joint has a fresh reading. HOLD suspends new packets, including when the camera repeats a frame. The wrist uses a trailing median of three valid servo targets before the existing per-packet limit. The window clears on loss or pause.

**Finger range.** The fingers follow from the first LIVE frame, with the usual open and fist readings of 17 runs (21-23 Dec, `START_OPEN` and `START_FIST` in `vision/auto_hand.py`). Each finger changes to the operator's own range once it has clearly opened and closed; the message names the fingers still missing. `R` (new operator) starts from the usual readings again. So start with an **open hand**: a fist at LIVE closes the robot's hand at once. Checked by replay with each day left out in turn: usable at once instead of after up to 43 s, error of the four fingers in the first 45 s 8.7 to 4.4 of 180. The thumb is hard to see for the camera, so it stays near the middle fingers: at most 30 of 180 apart half closed, closed with a fist, open with an open hand (`_grip` in `hand_link.py`). Hands of other sizes were only simulated.

**The main window (menu `2`).** Everything that can be chosen is a button in the window; the key on it does the same.

1. *Who is playing?* `1` participant, `2` team member. A participant types a name (a nickname is fine), reads the notice and agrees; a team member goes straight to the first round. Nobody is filmed before that. On these pages all letters belong to the name; `Esc` leaves the program.
2. The arm goes to its start pose. The practice and each round start with a V sign (two fingers up, held 0.8 s). After the notes a participant sees a 22 s film of a person's arm beside the robot, both from behind; Enter or *I am ready* goes on. The practice then has eight steps. No film runs beside them (it distracts whoever is moving): a big emoji says what to do, and the live arm shows what the robot does. With an empty hand up, **left** close to the face (to the bowl), towards the **camera** (the arm only gets longer), right (to the sponge); then down, fist, lift for 3 s, left to the bowl and open. Who pushes at the camera to get to the bowl is told so. A step that was done stays done; one of the first four that does not work is passed after 12 s, but never sideways with the palm below 17 cm. A hand opened beside the bowl goes back to *down*, twice at most. The robot does not feel the sponge: if it was missed, `N` (*Practise again*) within 8 s. `T` skips all of it. Team members do not get it: choose *participant* to try it.
3. Three rounds of 60 s: the sponge into the bowl. `E` ends a round early. Then *How did it go?*: `2` in the bowl, `1` only lifted (5 cm for 3 s), `0` missed. Without an answer for 20 s it counts as missed. `H` (*Free arm*) helps when the robot is stuck or cannot turn: it forgets what stopped it, rises and goes back to its start, without leaving the program. A running round then does not count and is done again; the rounds before stay. After `S` it needs `G` as well. `C` asks again, `T` takes the last result back or repeats the running round. `A` (or the button at the bottom right) changes how the arm follows, V1 or V2, before a round: see [versions.md](versions.md).
4. **As soon as a round is over, the last one too, the arm goes back by itself:** up, round and down to the start pose, holding what it has, and there it opens its hand. The window says *Hands away, the robot is moving*: reach in only when the arm stands still and the hand is open. Then take the sponge out, put it back in its place, take the hands out and press `P`. The next V sign says anew where the operator's hand is.
5. `R` is the next person.

In the middle of a practice or round the arm goes on by itself as soon as it sees the operator again, and after `S` and `G`: press `G` only when nobody reaches in. After the last round, index and little finger up (rock sign) starts the party on the screen; it moves nothing. Name, role and consent are a line of kind `participant` in the hand log, every round one of kind `trial` (round, level, seconds, first grip, lifted, best hold, losses, stops). `D` twice shows the window with all numbers. Menu `o` works as before 2026-12-24 evening: old window, no sign, the arm starts and goes on by itself. Font and emoji are in `teleop/vision/assets` (SIL Open Font License).

**Move forward.** When the operator slides back towards the left edge of the picture, the arm is lost more and more often. The window then says MOVE FORWARD with an arrow and a line: slide the chair towards the robot until the shoulder is past the line. It only informs, the arm goes on as before.

**Hand timing.** With the body and hand models running the camera loop sends about 8 packets per second, not 20, so a fixed 8 units per packet made a full open-to-fist take ~2.8 s (21 Dec 18:47 run). `mirror-hand` therefore scales each step by the elapsed time between valid packets, capped at 100 ms (32 finger units and 12 wrist degrees). Fingers may move 16 units per nominal 50 ms (320 units/s): about 0.6 s for a full open-to-fist at 8-10 Hz (8 units still lagged visibly in the 21 Dec evening runs; replaying the 21:38 targets, 16 halved the error at the cost of ~8% more small reversals). The first packet after a hold or a gap over 250 ms uses one normal step. Each finger waits one packet before reversing, to skip one-frame landmark glitches. `--no-timed-hand` uses a fixed 16 units per packet.

**Loop timing.** Every run writes `output/fingers-<time>.timing.jsonl`: milliseconds per frame for each stage (`read` = camera, split into `camera.wait` idle / `camera.align` / `camera.copy`; `pose`, `hand`, `hand_depth`, `arm`, `targets`, `logs`, `render`, `show`, `control` = motors and hand). At the end the terminal prints the median/p90 of each stage and the loop rate. Use it to see what limits the ~10 Hz loop before changing models or hardware.

**Display thread.** The dashboard is drawn and recorded in a background thread (since 2026-12-22; it took 20 of the 94 ms per loop on the lab laptop). The picture is one loop behind and may skip frames when the computer is busy; the arm does not wait for it. If the picture stops updating for 2 s or drawing fails, the arm stops by itself and the window says so (press G once it updates again). At the end wait for `Video finished.` before `./demo.sh upload`. Keys, including S, are still read by the main loop every frame. `render` in the timing file is now only the hand-over; `dashboard_ms` is the drawing time in the background.

**Pose and hand together.** While a hand is tracked, the hand model runs beside the pose model instead of after it (since 2026-12-22). The crop then comes from the previous frame's hand anyway, so the results are identical (three bench recordings, byte for byte). When no hand is tracked, the pose runs first as before. `--no-parallel-hand` turns it off. In the timing file, `hand` is the remaining wait, `hand_model_ms` the model's own time and `hand_parallel` whether they ran together. `./demo.sh speed` compares both with the camera only, without arm power.

**Arm filters in seconds.** The filters that were counted in frames (hold through a depth gap 0.22 s, crossing between depth and skeleton, smoothing, jump confirmation, base lock, elbow offset, bias window) now use the real time between frames, with the 15 fps they were tuned at as reference (since 2026-12-22). A faster camera loop no longer means less smoothing; at 15 fps and below nothing changes.

**Depth recording.** Add `--record-depth` (e.g. `./demo.sh mirror-hand --record-depth`) to also save every D455 depth image, halved to 320x240, in `output/fingers-<time>.depthrec-NNN.npz` (150 frames each, about 5-10 MB; written in the background, frames are dropped rather than slowing the arm). After the run, wait for the terminal line `Depth images: N frames in M files` before `./demo.sh upload`, which sends them to the bench repository. Pixels match `human-arm.jsonl` image coordinates at half resolution and are joined by `timestamp_ms`.

**Base rotation from depth.** Since 2026-12-22 the base heading comes from the D455 shoulder and elbow positions, with the skeleton only filling gaps. Over 14 bench runs the skeleton's out-of-plane angle was 16° off a bone-length reference (median), depth 8°; the skeleton also squeezed the left/right swing, so **the base now turns further and sooner than before: clear the space on both sides of the arm for the first run**. If it misbehaves, `--no-base-depth` restores the old behavior (skeleton, 15° band).

**Elbow/shoulder continuity.** The elbow comes from D455 depth when it agrees with the skeleton and from the calibrated skeleton otherwise; the two can differ by 15-40 deg. While LIVE, a depth gap of up to 3 frames (0.35 s) keeps the last depth-based angle, a one-frame depth jump over 35 deg (shoulder 30) is ignored, and a longer switch moves to the other source at most 10 deg (shoulder 6) per frame. The arm log's `continuity` field shows `held` or `blend`. Replaying the 21 Dec 21:38 run, elbow jumps over 20 deg per frame fell from 89 to 5.

**Weak elbows.** RealSense camera logs include `presence_audit` and `weak_elbow_depth` on low-presence frames. The estimate uses recent measured segment lengths, shoulder and wrist depth, and Pose changes for up to 350 ms. It is logged separately and cannot move the arm or hand. Collect evidence without connecting to the motors using `python3 vision/main.py --realsense --arm-tracking --right-arm-only --no-hands`. The audit reports paired errors only for accepted candidates. Its ten masking phases reuse the same recordings.

**Bench analysis.** The mirror log includes per-ID `telemetry` (signed current in mA, voltage in V and temperature in °C) when a motor read occurs. Missing samples are null. The summary tool prints shoulder extremes and the first latched fault. `--elbow-consensus` is experimental and disabled by default. It uses continuous, quality-checked depth when the calibration predicts an excessive bend. Compare two offline runs first.

```bash
python3 tools/mirror_run_summary.py /path/to/mirror-*.jsonl.gz
python3 tools/replay_mirror_hand.py --window 161 161.45 /path/to/mirror-*.jsonl.gz
python3 tools/audit_presence.py --all-phases /path/to/*.human-arm.jsonl.gz
```

The second tool expects matched human-arm and targets logs beside each default relative mirror-hand log. It evaluates the recorded stall events separately from full-length tracking with ideal motor feedback. It does not simulate load or reconstruct physical servo motion.

**Elbow returns, offline only.** Run `python3 tools/replay_return.py /path/to/mirror-*.jsonl.gz` with paired four-axis relative runs and matching `fingers-<stamp>*.human-arm.jsonl.gz` files. Plain JSONL works too. Use `--events` for one JSON line per interruption. The script checks timestamp alignment, replays the current default controller with recorded speed and range, and requires an exact match to its ID 003 goals before comparing alternatives with ideal feedback.

Each event starts from the same held goal after at least one unaccepted elbow frame. An outlier alone can cause an interruption. The comparison selects corrections of at least 12° after projected overlap or at least 350 ms between accepted frames. The ramp takes 80 ms. The guard slows the first 80 ms and conflicting readings for up to 350 ms. The narrower bend_only rule selects sudden flexion above 35° relative to the previous filtered angle, with missing depth or a raw angle over 35° above depth. It caps further unsupported flexion at 30°/s for up to 350 ms and leaves extension and existing slow resync alone.

Displacements are absolute degrees from the held command. `camera_peak5` and `peak700` include brief losses over five camera frames and 700 ms respectively. `peak5` and `lag5` require five consecutive accepted frames. `caught_ms` counts only returns reaching within 4° of the changing target before another loss or one second. Compare counts before times. Windows can overlap and a smaller displacement can also mean slower following. No alternative here sends motor commands.

Each run: `./demo.sh mirror-hand` (same options as `mirror`, e.g. `--joints 3`). Lock the arm as usual and walk back; **no keys are needed**. Once the arm is LIVE, open your right hand fully and make a full fist a few times: after about 5-10 s the fingers calibrate themselves and follow (the status line at the bottom right of the panel shows `HAND LIVE` and the values sent; until then it says which fingers still need a wider movement). The finger range follows slowly if you go on opening and closing the hand, so a badly seen moment does not spoil the rest of the run. The wrist follows the rotation of your forearm relative to your elbow, not to the camera. With the upper arm out to the side and the forearm up, palm forward = about the `palm` stop and back of the hand forward = about the `back` stop; swinging the arm does not turn it. Bend the elbow once at the start: the D455 then measures the elbow's plane, which the program keeps for 5 s when the arm is straight or a joint is hidden. The depth on the palm decides between the readings one picture allows, and the wrist holds while they are still undecided. `--camera-wrist` switches back to the older angle relative to the camera. The hand pauses in HOLD, WAIT and STOPPED and when the camera loses your hand. O and F (keys in the camera window) still set open and fist by hand, if someone is at the keyboard. If the robot shows its back when you show your palm, add `--wrist-sign -1` (swaps which stop is which). For a smaller turn, add `--wrist-gain 0.5`. For lifting a cup, add `--fix-wrist`: the wrist is held at its measured neutral (`--fix-wrist 0` or `--fix-wrist 180` for one of the stops, or any value between; it goes there directly, not through the middle) and only the fingers follow; `--no-wrist` instead leaves the wrist servo unpowered. While at least three fingers are closed, the wrist stays where it is and the thumb closes along with them. A sudden large wrist change counts only after 0.3 s. Running the hand model as well as the body model lowers the frame rate, so the arm lags a little more than with plain `mirror`. From 1.5 m the hand is small in the frame, so the hand model looks at a zoomed crop around your right wrist (taken from the body model, or from the hand's position in the previous frame) instead of the whole picture. While it cannot find the hand there, it scans the whole frame every 5 frames, and it also scans the whole frame once every 30 frames while tracking. The camera view shows the crop as a box: green = hand found in the crop, yellow = found by a whole-frame scan, red = not found. At the end the terminal prints how many frames had the hand. `--no-hand-roi` uses the old whole-frame search, for comparison. Hand packets go to `output/hand-<time>.jsonl`.

**Right elbow geometry, offline only.** Run `python3 tools/replay_geometry.py --all-phases /path/to/*human-arm.jsonl.gz` on full camera logs, including the last camera frame. Plain JSONL works too. The estimator uses no current elbow landmark during a mask. It intersects two spheres around shoulder and wrist, resolving the free rotation from a recent measured elbow. Surface distances can change under clothing. Both segment lengths may scale by up to 8% together to reduce angle sensitivity near extension. Missing endpoints clear the anchor. Predicted elbows never refresh it. A prediction expires at 350 ms.

The December 16–21 bench check used 12 recordings. With three frames hidden every ten frames, phase 0 yielded 1,962 estimates for 3,651 scorable frames. On those paired frames, P90 position error fell from 59.26 to 47.50 mm and P90 flexion error from 8.70° to 6.49° relative to holding the previous measurement. Both P90s improved for all ten offsets of the same recordings. The reference is withheld camera depth. The axial subset uses forearm depth change at least 80% of measured forearm length in either direction. Its phase 0 median position error increased from 25.24 to 27.37 mm across 95 estimates.

Natural gaps are reported separately. Only 19 of 582 projected overlap frames had a candidate. Of the remainder, 185 lacked usable endpoints and 336 lacked a reliable anchor. On December 21 at 18:47, 183 of 438 low-presence frames and 2 of 33 projected overlap frames yielded estimates. The weak-candidate comparison measures availability against the existing camera audit. Neither natural-gap count establishes accuracy. These estimates do not enter the controller.

### Absolute mode (off by default)

By default each joint copies your *changes* from the pose you hold when mirroring starts; that is the mode for seated use. Absolute mode copies your actual angles instead. **With this table-mounted arm it is unsafe as is**: your upper arm usually hangs 26-73° below horizontal, which would drive the robot's shoulder into the board; it needs the base turned 90° and an upside-down shoulder mapping first. To try it, record the robot's straight-arm pose once:

```bash
./demo.sh zero
```

Support the arm (torque is off), put the upper arm horizontal and pointing forward, the elbow straight and the wrist straight, then press Enter. This saves `calibration/robot_zero.json`. Then `./demo.sh mirror --absolute` copies your actual shoulder, elbow and wrist angles (the base stays relative). When it starts, the robot first moves slowly (30°/s) to your pose; the top bar shows `matching your pose`. Limits: shoulder −60…90°, elbow 0…140°, wrist ±80°. Record it again if the motors are rebooted or remounted.

### Share test data

Each mirror run writes `vision/output/mirror-<time>.jsonl` (per-frame angles, decisions and motor goals) and `mirror-<time>.mp4` (the annotated camera view; `--no-record` turns it off) next to the tracker's skeleton and depth logs. `./demo.sh upload` sends everything new to the **private** repository `Rits_arm-bench` (branch `main`, under `runs/<date>_<machine>/`): logs gzipped, videos re-encoded small when `ffmpeg` is installed (`sudo apt install ffmpeg`). Videos never go to this public repository. Your working branch is not changed.

The script activates `.venv` itself and stops if DYNAMIXEL Wizard is still running. Defaults are `ARM=/dev/ttyUSB0` and `HAND=/dev/ttyACM0`; override them for one run, for example `HAND=/dev/ttyACM1 ./demo.sh hand`. Set `CAL=file.json` to use an older calibration. The sections below explain each step.

Run the live arm demo with [`linux_teleop.py run`](#5-run-the-arm-mapping). It uses the D455 to measure your palm position in 3D and maps changes in that position to the four Dynamixel joints using poses taught on the robot. The camera preview in Step 2 checks the D455 before the live test.

## 1. Get the demo code

If the repository is not on the Linux machine yet, open a terminal in your projects folder and run:

```bash
git clone https://github.com/rabbitdobi/Rits_arm.git Rits_arm_linux
cd Rits_arm_linux/teleop
```

If you already cloned the repository run `git switch main && git pull --ff-only` in the existing checkout, then open the `teleop` directory. Run the commands below from that directory.

## 2. Connect the D455 and open the preview

For the first run, create a virtual environment and install the dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r vision/requirements.txt pyrealsense2 dynamixel-sdk
```

If the dependencies are already installed, run `source .venv/bin/activate` in each new terminal.

Connect the D455 directly to the Linux machine using a USB 3 data cable. Then run:

```bash
python vision/main.py --realsense --no-trails
```

When the color and aligned depth views appear, hold your right hand about **65–90 cm** from the camera and check that the palm depth reading is stable. Press **Q** to exit. This command previews the camera and tracking data without moving the arm.

## 3. Scan the arm with DYNAMIXEL Wizard

1. Check that the U2D2 is connected to the Linux machine and that the four motors are powered through the arm's existing power supply.
2. Open **DYNAMIXEL Wizard**, scan, and record the Linux serial port, baud rate, and motor IDs. The demo expects **Protocol 2.0 at 1 Mbps** and IDs **001, 002, 003, and 004**, in order from the base to the wrist pitch joint.
3. Close Wizard after the scan to free the serial port for Python. If the results differ from the expected settings, record them and check the motor configuration before continuing.

To see which devices Linux detected, run:

```bash
lsusb -t
ls -l /dev/serial/by-id/
```

## 4. Check and teach the arm

Use the U2D2 serial port found in Step 3. Replace `/dev/ttyUSB0` below if Wizard showed a different port.

```bash
ARM=/dev/ttyUSB0
python xm430_arm_demo.py --port "$ARM"
```

The command reads the motor configuration and positions. Confirm it reports all four motors and that torque is off on each. Secure the base, clear the arm's path, and support it before teaching.

```bash
python linux_teleop.py teach --arm-port "$ARM" --calibration bench.json
```

Follow the prompts to record the neutral pose and six 20 mm offsets around it, one in each direction along the camera's X, Y, and Z axes. Return the arm to the original neutral pose at the end. The script saves the poses to `bench.json`. Use a new filename if you need to teach again, and use that same filename when you run the demo. See [the full guide](setup-zh.md#3-只读检查并示教机械臂) for the direction conventions.

## 5. Run the arm mapping

With the arm at the taught neutral pose, its path clear, and the motor power cutoff within reach, run:

```bash
python linux_teleop.py run --arm-port "$ARM" --calibration bench.json
```

1. Press Enter when the terminal prompts you (Ctrl+C cancels).
2. Click the camera preview, hold your right palm still at a distance where depth is stable, and press **G**. On the first engagement the program enables motor torque.
3. Move your palm slowly by 2–3 cm. The arm should make a small corresponding movement. **S** pauses and **Q** exits. If palm depth is lost, the demo pauses until you press **G** again.
4. After exiting, support the arm before releasing motor torque. Run the command below and press Enter when prompted.

```bash
python linux_teleop.py release --arm-port "$ARM"
```

If a step fails, copy the full terminal error or capture a screenshot of the D455 preview or the Wizard scan.
