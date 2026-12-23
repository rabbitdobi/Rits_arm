#!/usr/bin/env bash
# Launcher for the Linux arm demo. Run from anywhere: ./demo.sh alone opens the menu, or
#   ./demo.sh check | camera | teach | arm | mirror | mirror-hand | hand | both | release
# Override ports or the calibration file with ARM=..., HAND=..., CAL=... before the command.
set -euo pipefail

cd "$(dirname "$0")"
if [[ -f .venv/bin/activate ]]; then
    # shellcheck disable=SC1091
    source .venv/bin/activate
elif [[ "${1:-}" != setup && "${1:-}" != migrate ]]; then
    echo "No .venv here yet. Run first: ./demo.sh setup" >&2
fi

ARM="${ARM:-/dev/ttyUSB0}"
HAND="${HAND:-/dev/ttyACM0}"
CAL_DIR=calibration
VISION=vision

need_port() {
    if [[ ! -e "$1" ]]; then
        echo "Serial port $1 not found. Plug it in, or check with: ls -l /dev/serial/by-id/" >&2
        exit 1
    fi
    if pgrep -fi "dynamixel.?wizard" >/dev/null 2>&1; then
        echo "DYNAMIXEL Wizard is still running. Click Disconnect and close it first." >&2
        exit 1
    fi
}

latest_cal() {
    if [[ -n "${CAL:-}" ]]; then
        echo "$CAL"
        return
    fi
    local newest
    newest=$(ls -t "$CAL_DIR"/bench_*.json 2>/dev/null | head -n 1 || true)
    if [[ -n "$newest" ]]; then
        echo "$newest"
    elif [[ -f bench.json ]]; then
        echo bench.json
    else
        echo "No calibration yet. Run: ./demo.sh teach" >&2
        exit 1
    fi
}

step="${1:-}"
if [[ -z "$step" ]]; then   # nothing given: the menu, or the list of steps when not in a terminal
    if [[ -t 0 && -f .venv/bin/activate ]]; then step=menu; else step=help; fi
fi
case "$step" in
    menu)
        # State of the arm and all everyday steps in one window.
        export ARM HAND ARM_MENU=1
        python menu.py "$ARM"
        ;;
    migrate)
        # Once, after the folder linux-demo was renamed to teleop: move this computer's own
        # files (calibration, logs, upload record), which git does not track.
        old=../linux-demo
        if [[ ! -d "$old" ]]; then
            echo "No old linux-demo folder here. Nothing to move."
            exit 0
        fi
        # source|destination; check everything first so nothing is moved halfway.
        pairs=("$old/calibration|calibration" "$old/.uploaded|.uploaded" \
               "$old/mediapipe/VincentMediapipe/output|$VISION/output")
        for f in "$old"/bench*.json; do pairs+=("$f|$(basename "$f")"); done
        for pair in "${pairs[@]}"; do
            if [[ -e "${pair%%|*}" && -e "${pair##*|}" ]]; then
                echo "Both ${pair%%|*} and ${pair##*|} exist. Nothing was moved; keep one of them and run this again." >&2
                exit 1
            fi
        done
        for pair in "${pairs[@]}"; do
            [[ -e "${pair%%|*}" ]] || continue
            mv "${pair%%|*}" "${pair##*|}"
            echo "Moved ${pair%%|*} -> teleop/${pair##*|}"
        done
        if [[ -f .uploaded ]]; then   # keep already uploaded logs marked as uploaded
            sed 's#^mediapipe/VincentMediapipe/output/#vision/output/#' .uploaded > .uploaded.new
            mv .uploaded.new .uploaded
        fi
        echo "Done. Next: ./demo.sh setup (a Python environment cannot be moved)."
        echo "Check that calibration/ is complete before deleting the old linux-demo folder."
        ;;
    setup)
        python3 -m venv .venv
        source .venv/bin/activate
        python -m pip install --upgrade pip
        python -m pip install -r "$VISION/requirements.txt" pyrealsense2 dynamixel-sdk pyserial
        python -c 'import cv2, mediapipe, pyrealsense2, dynamixel_sdk, serial; print("Imports OK")'
        ;;
    check)
        need_port "$ARM"
        python xm430_arm_demo.py --port "$ARM"
        ;;
    camera)
        python "$VISION/main.py" --realsense --no-trails
        ;;
    speed)
        # Camera only, no motors, no arm power: loop time with the hand model after the pose
        # model and beside it.
        for mode in --no-parallel-hand --parallel-hand; do
            echo "== $mode: stand 1.2 m away, right hand visible, about 20 s"
            python "$VISION/main.py" --realsense --headless --no-trails --arm-tracking --right-arm-only \
                --hand-targets --hand-roi "$mode" --max-frames 250 2>&1 | grep -E "Timing|Right hand found|rror|No |not "
        done
        echo "Compare the two 'loop' numbers (median/p90 ms). ./demo.sh upload sends the details."
        ;;
    reset-camera)
        python - <<'PY'
import time
import pyrealsense2 as rs
devices = list(rs.context().query_devices())
if not devices:
    raise SystemExit("No RealSense camera found. Check the USB cable: lsusb | grep -i intel")
for device in devices:
    print("Resetting", device.get_info(rs.camera_info.name), "on USB",
          device.get_info(rs.camera_info.usb_type_descriptor))
    device.hardware_reset()
time.sleep(5)
print("Done. Now run: ./demo.sh probe")
PY
        ;;
    reboot-motors)
        # Clears a multi-turn position count (e.g. the base turned past 0 by hand). Torque goes
        # off: support the arm first.
        need_port "$ARM"
        read -r -p "Support the arm (torque turns off), then press Enter: " _
        python - "$ARM" <<'PY'
import sys, dynamixel_sdk
from xm430_arm_demo import ArmBus
bus = ArmBus(dynamixel_sdk, sys.argv[1])
try:
    bus.reboot_all()
    positions = bus.positions()
    print("Positions after reboot:", positions)
    for motor, value in positions.items():
        if value < 500 or value > 3600:
            print(f"Note: ID {motor:03} sits near its 0/4095 mark ({value}); it can turn only a little "
                  "one way. Turn it toward the middle by hand (about 2048) if you need more range.")
finally:
    bus.close()
PY
        ;;
    fast-usb)
        # ROBOTIS-recommended: cut the USB serial latency timer from 16 ms to 1 ms.
        # A udev rule keeps it after replugging or rebooting.
        dev=$(basename "$(readlink -f "$ARM")")
        rule='ACTION=="add", SUBSYSTEM=="usb-serial", DRIVER=="ftdi_sio", ATTR{latency_timer}="1"'
        echo "$rule" | sudo tee /etc/udev/rules.d/99-dynamixel-latency.rules >/dev/null
        sudo udevadm control --reload-rules
        echo 1 | sudo tee "/sys/bus/usb-serial/devices/$dev/latency_timer" >/dev/null
        echo "USB latency timer for $dev: $(cat /sys/bus/usb-serial/devices/$dev/latency_timer) ms (was 16)"
        ;;
    probe)
        python "$VISION/realsense_probe.py" --preview
        ;;
    teach)
        need_port "$ARM"
        mkdir -p "$CAL_DIR"
        out="$CAL_DIR/bench_$(date +%Y%m%d_%H%M).json"
        echo "Saving to $out"
        python linux_teleop.py teach --arm-port "$ARM" --calibration "$out"
        ;;
    cable-limits)
        # How far the base may turn before a cable pulls: moved by hand, torque off.
        need_port "$ARM"
        shift
        python linux_teleop.py cable-limits --arm-port "$ARM" "$@"
        ;;
    lock-pose)
        # Turn one joint by hand, Enter locks it, then the next: the arm then holds itself.
        need_port "$ARM"
        shift
        python linux_teleop.py lock-pose --arm-port "$ARM" "$@"
        ;;
    calibrate)
        # After mounting the arm: which way it leans, how far the base may turn, the start pose.
        need_port "$ARM"
        python linux_teleop.py calibrate --arm-port "$ARM"
        ;;
    measure-model)
        # Two to four lengths with a ruler, then touch the table: fits the model that limits the arm.
        need_port "$ARM"
        python linux_teleop.py measure-model --arm-port "$ARM"
        ;;
    go-pose)
        # The arm moves by itself, slowly, to the start pose and stays locked there.
        need_port "$ARM"
        python linux_teleop.py go-pose --arm-port "$ARM"
        ;;
    zero)
        need_port "$ARM"
        python linux_teleop.py zero --arm-port "$ARM"
        ;;
    arm)
        need_port "$ARM"
        cal=$(latest_cal)
        echo "Using calibration $cal"
        python linux_teleop.py run --arm-port "$ARM" --calibration "$cal"
        ;;
    mirror)
        need_port "$ARM"
        shift
        python linux_teleop.py mirror --arm-port "$ARM" "$@"
        ;;
    mirror-hand)
        # Arm mirroring plus the Arduino hand mounted on it: fingers and wrist rotation.
        need_port "$ARM"
        need_port "$HAND"
        shift
        python linux_teleop.py mirror --arm-port "$ARM" --hand-port "$HAND" "$@"
        ;;
    flash-hand)
        # Compile and upload firmware/arduinohand to the hand's Arduino Uno with arduino-cli.
        need_port "$HAND"
        cli=$(command -v arduino-cli || echo "$HOME/.local/bin/arduino-cli")
        if [[ ! -x "$cli" ]]; then
            echo "arduino-cli is not installed. Install it once (no password needed):" >&2
            echo "  mkdir -p ~/.local/bin && curl -fsSL https://raw.githubusercontent.com/arduino/arduino-cli/master/install.sh | BINDIR=~/.local/bin sh" >&2
            exit 1
        fi
        "$cli" core list 2>/dev/null | grep -q '^arduino:avr' || { "$cli" core update-index && "$cli" core install arduino:avr; }
        "$cli" lib list 2>/dev/null | grep -q '^Servo ' || "$cli" lib install Servo
        sketch=../firmware/arduinohand
        grep -q 'WRIST_MAX = 180' "$sketch/arduinohand.ino" || { echo "Old sketch in $sketch: run git pull first" >&2; exit 1; }
        "$cli" compile --fqbn arduino:avr:uno "$sketch"
        "$cli" upload -p "$HAND" --fqbn arduino:avr:uno "$sketch"
        echo "Uploaded. Next: ./demo.sh wrist-limits"
        ;;
    wrist-limits)
        # Find the hand's wrist-rotation end stops (palm side / back side) by typing values.
        need_port "$HAND"
        python wrist_limits.py --hand-port "$HAND"
        ;;
    upload)
        # Copy new or changed logs (gzipped) and mirror videos to the PRIVATE repository
        # Rits_arm-bench (branch main; this code repository is public, so videos never go
        # there). The branch you run code from is not touched. .uploaded records each file's
        # size and time as uploaded, so a file that grows later is sent again.
        # BENCH_URL=... overrides the target repository.
        origin_url=$(git remote get-url origin)
        bench="${BENCH_URL:-$(echo "$origin_url" | sed -E 's#/Rits_arm(\.git)?$#/Rits_arm-bench.git#')}"
        if [[ "$bench" == "$origin_url" ]]; then
            echo "Could not derive the bench repository from $origin_url; set BENCH_URL=..." >&2
            exit 1
        fi
        manifest=.uploaded
        touch "$manifest"
        list=$(find "$VISION/output" calibration -maxdepth 1 -type f \
               \( -name '*.jsonl' -o -name '*.csv' -o -name '*.json' -o -name 'mirror-*.mp4' -o -name '*.depthrec-*.npz' \) \
               2>/dev/null | sort || true)
        todo=()
        stamps=()
        for f in $list; do
            stamp="$f $(wc -c < "$f" | tr -d ' ') $(date -r "$f" +%s)"
            grep -qxF "$stamp" "$manifest" || { todo+=("$f"); stamps+=("$stamp"); }
        done
        if (( ${#todo[@]} == 0 )); then
            echo "Nothing new to upload."
            exit 0
        fi
        tmp=$(mktemp -d)
        orphan="bench-data-new-$$"
        cleanup() {
            git worktree remove --force "$tmp/wt" >/dev/null 2>&1 || true
            git branch -D "$orphan" >/dev/null 2>&1 || true
            rm -rf "$tmp"
        }
        trap cleanup EXIT
        if git ls-remote --exit-code --heads "$bench" main >/dev/null 2>&1; then
            git fetch -q "$bench" +refs/heads/main:refs/bench/main
            git worktree add -q --detach "$tmp/wt" refs/bench/main
        else
            git worktree add -q --detach "$tmp/wt" HEAD
            (cd "$tmp/wt" && git checkout -q --orphan "$orphan" && git rm -rqf . )
        fi
        dest="$tmp/wt/runs/$(date +%Y-%m-%d)_$(hostname)/$(date +%H%M%S)"
        mkdir -p "$dest"
        sent=()
        skipped=()
        for i in "${!todo[@]}"; do
            f="${todo[$i]}"
            name=$(echo "$f" | sed 's#^\./##; s#/#__#g')
            if [[ "$f" == *.mp4 ]]; then
                # Video does not gzip: re-encode small (H.264, 480p, 15 fps) when ffmpeg exists.
                out="$dest/$name"
                if command -v ffmpeg >/dev/null 2>&1; then
                    ffmpeg -loglevel error -y -i "$f" -an -vf scale=-2:480 -r 15 \
                        -c:v libx264 -preset veryfast -crf 30 -pix_fmt yuv420p "$out" || cp "$f" "$out"
                else
                    cp "$f" "$out"
                fi
            elif [[ "$f" == *.npz ]]; then
                out="$dest/$name"   # already compressed
                cp "$f" "$out"
            else
                out="$dest/$name.gz"
                gzip -c "$f" > "$out"
            fi
            if (( $(wc -c < "$out") > 40000000 )); then
                rm "$out"; skipped+=("$f")
            else
                sent+=("${stamps[$i]}")
            fi
        done
        {
            echo "uploaded: $(date -Iseconds)"
            echo "code: $(git rev-parse --short HEAD) on $(git rev-parse --abbrev-ref HEAD)"
            echo "machine: $(hostname), $(lsb_release -ds 2>/dev/null || uname -sr)"
            for f in ${skipped[@]+"${skipped[@]}"}; do echo "skipped (over 40 MB): $f"; done
        } > "$dest/UPLOAD_INFO.txt"
        (
            cd "$tmp/wt"
            git add runs
            git -c user.name="lab-linux" -c user.email="lab-linux@users.noreply.github.com" \
                commit -q -m "Bench data $(date '+%Y-%m-%d %H:%M') from $(hostname): ${#sent[@]} files"
            if ! git push -q "$bench" HEAD:refs/heads/main; then
                echo "Push to $bench failed. It is a private repository: the GitHub login on this" >&2
                echo "machine needs access to it (gh auth login, or a token with repo access)." >&2
                exit 1
            fi
        )
        if (( ${#sent[@]} )); then printf '%s\n' "${sent[@]}" >> "$manifest"; fi
        echo "Uploaded ${#sent[@]} files to $bench (${#skipped[@]} skipped as oversized)."
        if (( ${#skipped[@]} )) && ! command -v ffmpeg >/dev/null 2>&1; then
            echo "Videos are sent small only with ffmpeg: sudo apt install ffmpeg (asks for the password)."
        fi
        ;;
    hand)
        need_port "$HAND"
        python linux_teleop.py run --hand-port "$HAND"
        ;;
    both)
        need_port "$ARM"
        need_port "$HAND"
        cal=$(latest_cal)
        echo "Using calibration $cal"
        python linux_teleop.py run --arm-port "$ARM" --calibration "$cal" --hand-port "$HAND"
        ;;
    release)
        need_port "$ARM"
        python linux_teleop.py release --arm-port "$ARM"
        ;;
    *)
        cat <<'EOF'
Usage: ./demo.sh           the menu: state of the arm and the everyday steps in one window
       ./demo.sh <step>
  migrate  move calibration and logs from the old linux-demo folder (once)
  setup    create .venv and install dependencies (first time only)
  check    read-only XM430 check (no motion)
  probe    D455 color + depth preview
  speed    measure the camera loop, hand model after vs beside the pose model (no arm needed)
  reset-camera  restart a stuck D455 (no frames), then try probe again
  reboot-motors  reset motor position counts (after "outside 0..4095"; torque turns off)
  fast-usb set the U2D2 USB latency to 1 ms (once per computer; needs password)
  camera   D455 hand tracking preview (no motion)
  teach    record neutral + six 20 mm poses -> calibration/bench_<time>.json
  arm      live arm mapping with the newest calibration
  cable-limits  measure how far the base may turn before a cable pulls (once, torque off;
           again after moving a cable; --joints 1,3 to limit other joints too)
  lock-pose  set the pose joint by joint: turn one by hand, Enter locks it, then the next;
           with all four locked the arm holds itself (e.g. for a photo)
  calibrate  after mounting the arm: leaning side, base range and start pose, step by step
  measure-model  arm over the top: two ruler lengths and 8 touches of the table -> the limits
  go-pose  THE ARM MOVES BY ITSELF, slowly, to the start pose and stays there
           (mirror-hand --auto-start does the same and then starts mirroring)
  zero     record the robot's straight-arm pose once: mirror then copies actual angles
  mirror   copy your right arm's joint angles to the robot (no teach)
           extra options pass through, e.g. ./demo.sh mirror --joints 1 --signs -1,1,1,1
  mirror-hand  mirror + the Arduino hand on the arm: fingers and wrist rotation follow
           your right hand (keys: O open hand, F fist, W wrist neutral). Options as mirror,
           plus --fix-wrist [0-180] (hold the wrist still there, best for a cup), --no-wrist,
           --wrist-sign -1, --wrist-gain 0.5
  flash-hand    upload firmware/arduinohand to the hand's Arduino (needs arduino-cli)
  wrist-limits  find and save the hand's wrist-rotation stops (once, before mirror-hand)
  hand     Arduino five-finger output only
  both     arm + hand together
  release  turn off arm torque (support the arm first)
  upload   push new logs and mirror videos to the private Rits_arm-bench repository
Defaults: ARM=/dev/ttyUSB0  HAND=/dev/ttyACM0  CAL=<newest calibration>
Example:  HAND=/dev/ttyACM1 ./demo.sh both
EOF
        ;;
esac
