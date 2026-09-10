# lend

PX4 offboard test package for the Jetson Orin + Pixhawk 6C + ARK Flow stack.

Everything here keeps the pilot in charge: nodes are engaged by the RC Offboard switch, and
flipping it back aborts the node's commanding immediately. The RC kill switch always wins.

---

## Hardware / software as tested

| Item | Value |
|---|---|
| Jetson user@host | `ark-jetson-orin` @ `10.233.222.37` (check with `hostname -I`) |
| ROS | Jazzy, `px4_msgs` 2.0.1 |
| FCU link | uXRCE-DDS over `/dev/ttyTHS1` @ 921600 |
| Mono cam (downward) | `/dev/video2` — 640x480 YUYV @ 30 fps |
| ZED stereo | `/dev/video0`, `/dev/video1` — **not** the ArUco camera |
| Workspace | `~/Downloads/cam` (build from here) |

`/dev/video0` is the ZED, not the mono cam. Anything pointing at video0 for ArUco is wrong.

---

## Nodes

| Node | What it does |
|---|---|
| `arm_test_node` | Ground test: arms, holds armed (default 10 s), disarms. **Props off.** |
| `hover_node` | Takeoff → `hover_altitude` (1.5 m) → hold `hover_time` (40 s) → land. Holds position against optical flow; `/hover/cmd_vel` moves it. |
| `aruco_pose_node` | Mono cam ArUco detect + `solvePnP` pose on `/aruco/pose`, detection-rate stats, MJPEG stream of the annotated feed. |
| `aruco_detector` | Older/simpler: IDs only on `/aruco/ids`, no pose. |
| `mission_node` | Full FSM: arm → takeoff → hover → detect ArUco → land. |

Camera and flight always live in separate nodes: a blocking `VideoCapture.read()` must never
stall the offboard setpoint stream, because PX4 drops out of Offboard if setpoints stop
arriving at >2 Hz.

---

## SSH procedure (flying with props on)

You are on the laptop; the drone carries the Jetson. Two SSH sessions is the comfortable
minimum — one to run the launch, one to watch topics.

### 1. Connect, with the video port tunnelled

```bash
ssh -L 8080:localhost:8080 ark-jetson-orin@10.233.222.37
```

The `-L` forwards the MJPEG stream so `http://localhost:8080/` on the laptop shows the
drone's downward feed. If the laptop can reach the Jetson's IP directly, you can skip `-L`
and just open `http://10.233.222.37:8080/`.

Do **not** use `ssh -X`. X11 forwarding of a 30 fps video window over wifi is unusable; the
MJPEG stream exists precisely to avoid it.

### 2. Source the workspace (every new shell)

```bash
source /opt/ros/jazzy/setup.bash
source ~/Downloads/cam/install/setup.bash
```

### 3. Survive the SSH session dropping

A dropped wifi link kills your shell and every process in it — including a node mid-flight.
Run the launch inside `tmux` so it survives:

```bash
tmux new -s fly       # start; detach with Ctrl-B then D
tmux attach -t fly    # reconnect after a dropout
```

If the link drops without tmux, the node dies, PX4 stops receiving setpoints, and it falls
back to the pilot's RC mode within ~0.5 s. That is a safe failure, but an unplanned one —
use tmux.

### 4. Pre-flight checks

```bash
# FCU link alive? Expect ~30 topics.
ros2 topic list | grep -c /fmu

# Will it arm? Both must be good.
ros2 topic echo /fmu/out/vehicle_status_v1 --once | grep -E "pre_flight_checks_pass|arming_state|nav_state:"

# Why not? Anything listed here is blocking you.
ros2 topic echo /fmu/out/failsafe_flags --once | grep -v ": false$"

# Estimator health: want cs_opt_flow true, cs_rng_hgt true, no faults.
ros2 topic echo /fmu/out/estimator_status_flags --once | grep -iE "rng|flow"
```

Arm-blockers seen on this airframe, and the fix:

| Flag | Meaning | Fix |
|---|---|---|
| `manual_control_signal_lost: true` | RC off or unbound | Turn the transmitter on. Do not work around this. |
| `global_position_invalid: true` | no GPS (normal indoors) | Fly in **Stabilized** or **Manual**, not a GPS mode |
| `nav_state: 4` (AUTO_LOITER) | GPS mode selected | Switch modes on the RC |

### 5. Fly

```bash
ros2 launch lend hover_detect.launch.py marker_size:=0.30
```

Then flip the RC Offboard switch when you are ready. It arms itself, climbs, hovers, lands.
Watch `http://localhost:8080/` on the laptop the whole time.

---

## Commands

### Ground test — motors only, PROPS OFF

```bash
ros2 run lend arm_test_node
ros2 run lend arm_test_node --ros-args -p hold_time:=8.0
ros2 run lend arm_test_node --ros-args -p force_disarm:=true
```

PX4 auto-disarms after ~10 s sitting armed on the ground (`COM_DISARM_PRENAV`). A 10 s hold
races that timer; use `hold_time:=8.0` or raise the param.

### Hover + ArUco, one command

```bash
ros2 launch lend hover_detect.launch.py marker_size:=0.30
```

Starts the DDS agent, the camera, and the hover. When the flight ends the launch shuts down,
so `aruco_pose_node` prints its `FINAL:` detection summary for exactly that flight.

| Argument | Default | Notes |
|---|---|---|
| `marker_size` | `0.30` | **Set this.** Marker's black-square edge in metres; pose scales linearly with it |
| `hover_altitude` | `1.5` | metres above the arming point |
| `hover_time` | `40.0` | seconds to hold |
| `start_agent` | `true` | `false` if an agent is already running |
| `serial_device` | `/dev/ttyTHS1` | |
| `video_device` | `/dev/video2` | the mono cam |
| `calibration_file` | *(empty)* | OpenCV YAML; without it, intrinsics are a FOV guess |
| `stream_port` | `8080` | `0` disables the MJPEG stream |
| `show_window` | `false` | needs `ssh -X`; prefer the stream |
| `dictionary` | `DICT_5X5_50` | must match your printed markers |
| `max_speed` | `0.5` | m/s cap on `/hover/cmd_vel` |
| `baud` | `921600` | agent serial baud |

### Individual nodes

```bash
ros2 run lend hover_node --ros-args -p hover_altitude:=1.0 -p hover_time:=20.0
ros2 run lend aruco_pose_node --ros-args -p marker_size:=0.30 -p dictionary:=DICT_5X5_50
```

Move it while hovering (body-relative m/s, capped by `max_speed`):

```bash
ros2 topic pub -r 10 /hover/cmd_vel geometry_msgs/msg/Twist '{linear: {x: 0.3}}'
```

Stale commands decay to zero after 0.5 s, so a dead publisher parks the drone.

### Agent, by hand

```bash
MicroXRCEAgent serial --dev /dev/ttyTHS1 -b 921600
```

Blocks and prints nothing until PX4 connects; `session established` is the line you want.

### Watching the feed

| Where | How |
|---|---|
| Laptop browser (no ROS) | `http://localhost:8080/` with the `-L` tunnel, or `http://10.233.222.37:8080/` |
| ROS tooling | `ros2 run rqt_image_view rqt_image_view /aruco/image/compressed` |
| Jetson display | `show_window:=true` — needs `ssh -X`, slow |

Overlay: marker outlines, `ID n  z=1.48m  BENEATH`/`off-centre`, the green beneath-radius
circle, and a HUD reading `61/103 frames (59%)  streak 12  best 40`.

### Telemetry while flying

```bash
ros2 topic echo /aruco/pose                  # marker pose, camera optical frame
ros2 topic echo /aruco/ids                   # raw IDs per frame
ros2 topic hz   /aruco/image/compressed      # camera actually running?
ros2 topic echo /fmu/out/vehicle_local_position_v1 --once | grep -E "^z:|dist_bottom"
```

### Build (after every edit)

```bash
cd ~/Downloads/cam
colcon build --packages-select lend
source install/setup.bash
```

`--symlink-install` is not in use, so **`.py` edits do nothing until you rebuild.**

---

## Height and jitter

The EKF already does the work. `estimator_status_flags` shows `cs_rng_hgt: true` and
`cs_opt_flow: true` — PX4 uses the ARK Flow's rangefinder as its height reference and the
flow for velocity. So `VehicleLocalPosition.z` *is* rangefinder-derived altitude, and a fixed
position setpoint is what damps the jitter: the controller holds against the flow estimate.

`dist_bottom_valid` reads `false` because `cs_rng_terrain` is false — the terrain estimator
is a separate thing and is not enabled. It does not affect altitude hold. There is no
`/fmu/out/distance_sensor` topic at all (only `/fmu/in/`), so `dist_bottom` in
`VehicleLocalPosition` is the only exposed range value.

## ArUco pose accuracy

Pose needs two things right:

1. **`marker_size`** — the black square's edge in metres. Wrong value = confidently wrong range.
2. **Camera calibration** — pass `calibration_file:=` (OpenCV YAML with `camera_matrix` and
   `distortion_coefficients`). Without it the node guesses intrinsics from a 70° FOV and warns
   on every startup. Bearing and centring are fine; absolute range is only as good as the guess.

**Marker sizing.** Error tracks how many pixels the marker spans, measured on synthetic
renders at 640x480:

| Marker | Span at 1.5 m | Range error |
|---|---|---|
| 15 cm | 46 px | 3.9 % |
| 30 cm | 91 px | 1.6 % |
| 60 cm | 183 px | 0.4 % |

Print **30 cm or larger** for a 1.5 m hover.

---

## Troubleshooting

**Agent prints two lines then sits there.** That is normal — it blocks waiting for PX4.
Missing `session established` means PX4 is not talking back: check `uxrce_dds_client status`
in the QGC MAVLink console, that `UXRCE_DDS_CFG` names the wired port, that `SER_TEL2_BAUD`
is 921600, and that no `MAV_n_CONFIG` squats on the same port. Changing `UXRCE_DDS_CFG`
needs an FCU reboot. Also check TX↔RX actually cross, with a common ground.

**`no VehicleStatus ... yet - is the uXRCE-DDS agent running?`** Exactly that. The node warns
every 5 s instead of hanging silently.

**Arm command not accepted.** Run the `failsafe_flags` check above. Usually RC off, or a GPS
mode selected indoors.

**`could not open camera` / camera busy.** A previous run still holds it:
```bash
pgrep -af aruco_pose_node
sudo fuser -v /dev/video2
kill -9 <pid>
```

**Port 8080 already in use.** The node logs the error and keeps running without the stream.
Use `stream_port:=8090`.

**Second agent fails on the serial port.** One agent only — `start_agent:=false`.

---

## Known issue

`mission_node` subscribes to `/fmu/out/vehicle_local_position`, but this FCU only publishes
`/fmu/out/vehicle_local_position_v1`. That subscription never fires, so `mission_node` hangs
in `WAIT_OFFBOARD` forever. `hover_node` and `aruco_pose_node` use the versioned names and
are unaffected. One-line fix, not yet applied.

## State machine (`mission_node`)

```
WAIT_OFFBOARD  stream heartbeat + hold-current-position setpoint; wait for nav_state == OFFBOARD
   |                                       (this is what your RC switch triggers)
ARMING         send COMPONENT_ARM_DISARM at 1 Hz until arming_state == ARMED
   |                                       latch arming position + heading as origin
TAKEOFF        position setpoint at origin_z - takeoff_altitude; wait until within
   |                                       altitude_tolerance for settle_time seconds
HOVER_DETECT   hold; count /aruco/ids sightings; accept an ID after detections_required frames
LANDING        send NAV_LAND, stop streaming setpoints, wait for disarm
   |
DONE
```

`ABORT` is entered from any in-flight state if `nav_state` leaves `OFFBOARD`, or if arming is
rejected past `arm_timeout`. On abort the node stops publishing entirely — the FCU falls back
to whatever mode the pilot selected.
