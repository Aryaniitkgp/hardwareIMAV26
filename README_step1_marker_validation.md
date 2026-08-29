# Step 1 — ArUco → world-frame transform validation (static marker)

Goal: prove that a marker detection converts into a **world-frame position that
is correct and does not move when the drone moves**. Nothing downstream (VIO
swap, oscillation KF, descent gate) is trustworthy until this holds.

Ground truth comes from PX4's own local position for now; ORB-SLAM3 is not in
the loop yet.

---

## Files

| file | role |
|---|---|
| `aruco_world_pose_node.py` | Deliverable 2 — detect → solvePnP → world frame → CSV |
| `box_flight.py` | Deliverable 3 — offboard box/dash/yaw validation flight |
| `analyze_marker_log.py` | Deliverable 3 — plots, statistics, diagnostic verdict |
| `test_transform_chain.py` | Offline proof of the transform math (no ROS/Gazebo needed) |
| `simulate_log.py` | Generates a CSV offline; can inject known bugs |
| `px4_topics.py` | Resolves PX4's versioned `/fmu/out/*` topic names at runtime |

---

## Deliverable 1 — the static marker (already in the world)

No world edit was needed. `Tools/simulation/gz/worlds/imav2026_scaled.sdf`
already contains the marker, in model `takeoff_platform`:

```
model pose         -4.4 -14.3 0.055   0 0 0     <static>true</static>
aruco visual pose   0.0  0.0  0.0572  0 0 1.5708
box size            0.88 0.88 0.0022
texture             model://materials/textures/aruco_marker_0.jpg
```

**Three corrections to the assumptions in the task, all verified against the files:**

1. **`-4.4, -14.3, 0.15` is the drone's spawn pose, not the marker's.** It is the
   `PX4_GZ_MODEL_POSE` from the launch command. The marker's visible top face is at
   Gazebo world **z = 0.055 + 0.0572 + 0.0011 = 0.1133 m**, and the marker is
   yawed **1.5708 rad**, not 0. The drone spawns 0.15 m up, directly above it.

2. **The dictionary is `DICT_4X4_50`, not 5×5_50.** Verified by decoding every
   `aruco_marker_*.jpg` — all seven are 4×4_50, ids 0–6. The node takes
   `--dictionary` so this is not hardcoded.

3. **The marker is 0.7333 m, not 0.88 m.** The 0.88 m box is textured with a
   960×960 image that has an 80 px white quiet zone on each side, so the *black
   square the detector's corners actually lie on* is `0.88 × 800/960 = 0.733333 m`.
   Using 0.88 inflates every range by exactly 1.20× and produces a
   height-correlated bias — the classic version of diagnostic-checklist item 3.

Because PX4's local origin is the **EKF init point = the spawn point**, the
marker sits at PX4-local ENU ≈ `(0, 0, -0.037)`. Pass `--gz-spawn-pose -4.4 -14.3 0.15`
to have the node also log Gazebo-world coordinates for an absolute check.

---

## Frame convention (single boundary)

The pipeline works in **ENU world / FLU body** — the ROS+Gazebo convention,
chosen because the camera extrinsics are authored that way in the SDF.
PX4 is natively **NED / FRD**.

> The NED→ENU / FRD→FLU conversion happens in exactly one function:
> `px4_pose_to_enu_flu()` in `aruco_world_pose_node.py`. Nothing else converts.
> (`box_flight.py` has the mirror-image boundary in `_publish_setpoint()`, since
> it writes setpoints *to* PX4.)

### The chain

```
T_world_marker = T_world_body · T_body_camlink · T_camlink_optical · T_optical_marker
                 └──────────┘  └──────────────────────────────────┘  └────────────┘
                  PX4 pose            camera extrinsics                 solvePnP
```

The middle two are **deliberately split**. The xacro/SDF was checked, and it does
*not* already match the optical convention:

```xml
<link name="down_camera_link">
  <pose relative_to="base_link">0 0 -0.05 0 1.5707 0</pose>
```

That `pitch = 1.5707` puts the link in Gazebo's **body-style camera frame**
(+X = optical axis, +Y = left, +Z = up), while solvePnP returns the **optical
frame** (+X right, +Y down, +Z forward). So the fixed optical→body rotation is
inserted explicitly. Composed, it gives:

```
R_body_optical = [[ 0, -1,  0],      optical +Z (view) → body −Z (down)
                  [-1,  0,  0],      optical +X (right) → body −Y (right)
                  [ 0,  0, -1]]      optical +Y (down)  → body −X (aft)
```

### Intrinsics

Computed analytically from the sensor spec (`hfov = 1.2291`, 1280×720):

```
fx = fy = (1280/2)/tan(1.2291/2) = 906.8841 ,  cx = 640 , cy = 360 ,  D = 0
```

The node subscribes to `camera_info` and **cross-checks**, logging an `ERROR` on
any mismatch > 0.5 px or non-zero distortion rather than silently trusting one
source. `--use-camera-info` switches to the published `K`.

### Timestamping

Poses go into a `PoseBuffer` and are fetched with `buf.lookup(image_stamp)`.
There is no "use latest pose" shortcut anywhere in the detection path — adding
real interpolation later is a one-function change inside `PoseBuffer.lookup()`.

---

## PX4 versioned topic names (gotcha, handled automatically)

PX4 **versions its DDS topic names** per firmware build. The binary on this
machine publishes:

```
/fmu/out/vehicle_local_position_v1     (NOT vehicle_local_position)
/fmu/out/vehicle_status_v3             (NOT vehicle_status)
/fmu/out/vehicle_attitude              (unversioned)
/fmu/in/{offboard_control_mode,trajectory_setpoint,vehicle_command}   (unversioned)
```

`src/modules/uxrce_dds_client/dds_topics.yaml` in the source tree lists the
*unversioned* names, so it **disagrees with the binary you are actually
flying** — the running binary is authoritative.

This fails **silently and confusingly**: you subscribe to the unversioned name,
your own subscriber makes the topic appear in `ros2 topic list`, and you sit
watching "waiting for /fmu/out/vehicle_local_position ..." forever. The tell is:

```bash
ros2 topic info /fmu/out/vehicle_local_position   # -> Publisher count: 0
ros2 topic list | grep vehicle_local_position     # -> ..._v1 is the real one
```

`px4_topics.resolve()` probes the graph for `base`, `base_v1`, ... and picks the
variant that actually has a publisher, so both nodes adapt to whatever the
firmware exposes. Override with `--local-position-topic` / `--attitude-topic`
(logger) or `--local-position-topic` / `--status-topic` (flight) if needed.

---

## Pose-stream health (read this if the numbers look wild)

Every estimate pairs a camera frame with a drone pose. If the pose is **stale**,
the marker appears to move exactly as the camera view moves, and the error then
correlates with roll, pitch, x, y, height **and** range simultaneously — because
those all change together as the drone flies. That reads like a transform bug
and is not one.

This actually happened on the first real flight: `vehicle_local_position` was
delivering roughly **one message every 13 s** instead of at camera rate, so 20
detections shared just **4 distinct poses**, each up to 0.5 s stale. At 4 m
range during a turn that is tens of cm of lateral error — the observed 68 cm
xy scatter, with `marker_z` still tight at 3.5 cm and reprojection error a
clean 0.04 px (the vision side was never the problem).

Three changes came out of it:

* **`--pose-source odometry` is now the default.** `vehicle_odometry` carries
  position *and* attitude under a single `timestamp_sample`, so there is no
  pairing between two independently-arriving topics and no way to go
  half-stale. `local_position` (+ `vehicle_attitude`) remains as a fallback,
  and the node auto-switches if the preferred source is not delivering.
* **`--max-pose-dt` default tightened 0.5 s → 0.05 s.** The old value did not
  protect anything; it silently admitted badly-stale poses. Now such frames are
  *dropped and counted* instead of corrupting the log.
* **The pose rate is now instrumented and shouted about.** The stats line
  reports `pose_buf` rate plus per-topic receive rates, and the node logs an
  `ERROR` if the pose stream falls below `--min-pose-hz` (default 10):

```
frames=.. det=.. stale_pose_drops=.. no_pose=.. | pose_buf=.. (~48.0 Hz)
  | rx: odom=49.8 Hz locpos=14.2 Hz | rejects: no_att=0 invalid=0
```

`analyze_marker_log.py` now gates on this too: if poses are stale or repeated it
prints a **DATA QUALITY FAILURE** banner and downgrades the verdict to
`INCONCLUSIVE` rather than blaming the transform chain.

---

## Clock epochs (the bug that caused the first bad run)

PX4 stamps and Gazebo image stamps are **not guaranteed to share an epoch**, and
nothing warns you when they do not. Measured on this rig:

```
PX4 odometry timestamp : 1787990857.942   (Unix epoch)
gz image header stamp  :         160.116   (sim time since world start)
```

A gap of ~1.788 **billion** seconds. A nearest-neighbour pose lookup across that
gap returns an arbitrary pose that can sit frozen for tens of seconds. That is
what produced the first flight's 68 cm scatter: 20 detections sharing only 4
distinct poses, and "trends" against roll, pitch, x, y, height and range all at
once — which reads like a transform bug and is not one.

`ClockOffset` now estimates the relationship continuously. Both streams are
stamped at the source and arrive at known local wall times, so

```
offset ~= (t_px4 - t_px4_rx) - (t_img - t_img_rx)
```

cancels the epochs and leaves only the transport-latency difference; a running
median over 400 samples removes the jitter. Lookups use `t_img + offset`.
Observed convergence: **spread 0.012 s**, i.e. about one odometry interval.

The node logs which case it is on startup — `clocks share an epoch` or
`clocks are on DIFFERENT epochs: offset ...` — so this can never again be a
silent assumption.

Related hardening:

* the CSV is **never silently clobbered** — an existing non-empty log is moved
  to `<name>.<timestamp>.bak` (restarting the logger used to truncate the file
  the analysis was about to read);
* the header is flushed at startup, so the file is never a confusing 0 bytes,
  and rows flush at least every 2 s;
* `analyze_marker_log.py` gives a clean explanation for an empty log instead of
  a pandas traceback.

---

## Running it

Four terminals. Terminal 1 — PX4 SITL:

```bash
cd ~/PX4-Autopilot
PX4_SYS_AUTOSTART=4022 PX4_SIM_MODEL=x500_dual_cam \
PX4_GZ_WORLD=imav2026_scaled PX4_GZ_MODEL_POSE="-4.4,-14.3,0.15,0,0,0" \
./build/px4_sitl_default/bin/px4 -d
```

Terminal 2 — DDS agent + camera bridge:

```bash
MicroXRCEAgent udp4 -p 8888
# and, in its own shell:
cd ~/SLAM && python3 fast_camera_bridge.py
```

Terminal 3 — the logger (start it *before* the flight):

```bash
cd ~/SLAM
python3 aruco_world_pose_node.py --csv marker_log.csv --gz-spawn-pose -4.4 -14.3 0.15
```

Terminal 4 — the flight, then the analysis:

```bash
cd ~/SLAM
python3 box_flight.py --dry-run     # inspect the plan + FOV feasibility first
python3 box_flight.py               # ~4 min: 3 heights, box, dashes, yaw sweeps
# Ctrl-C the logger once it lands, then:
python3 analyze_marker_log.py marker_log.csv --out marker_validation.png
```

### What the flight does, and why

The box half-width scales with height (`--box-frac 0.25`) because the down
camera's **vertical** FOV is only 43.3°, so a lateral offset `d` needs
`height > (d + 0.367)/tan(vfov/2)`. `--dry-run` prints this feasibility check.

Per height (3, 4, 5 m): a **yaw sweep on the spot** (attitude changes, position
does not — isolates rotation bugs), a **box** with yaw rotating per corner
(decorrelates lateral offset from heading), **brisk diagonal dashes** with a
0.3 s dwell so the position controller commands hard accelerations and the
airframe actually rolls/pitches, and a **height dip at fixed lateral offset**
(separates height dependence from lateral dependence).

---

## Verification already done (offline, no sim required)

`test_transform_chain.py` renders the *real* marker texture from ~250 synthetic
drone poses, runs the *real* detector and the *real* chain, and checks the
recovered world pose. **All checks pass:**

```
position BIAS               x −0.00017  y +0.00022  z −0.00229  m
spread (h ≤ 4.5 m)          max |err| 0.0198 m
marker yaw                  recovered within 4.2°
correlation with roll/pitch/x/y/height   worst |r| = 0.35
negative control            marker_size = 0.88 → corr(height, z_err) = −0.999 ✓
```

`simulate_log.py` then drives the whole CSV → analysis path, and confirms each
diagnostic **actually fires** on an injected bug:

| injected bug | what the analysis reports |
|---|---|
| none | 3D σ = 9.3 mm, no trend, abs. offset 3.8 mm from SDF truth, yaw +90.00° |
| optical rotation omitted | marker plane tilted 87.7° from horizontal → “ROTATION error” |
| `marker_size = 0.88` | uniform scale signature, recovers **1.1992** (true 1.2000) |
| camera x-offset +0.25 m | lateral trend only, plane still level → translation extrinsics |

Reproduce with:

```bash
python3 test_transform_chain.py
python3 simulate_log.py --out sim_clean.csv && python3 analyze_marker_log.py sim_clean.csv
python3 simulate_log.py --bug no-optical-rotation --out sim_bug.csv
python3 analyze_marker_log.py sim_bug.csv
```

---

## Two real bugs found and fixed in `solvePnP`

Both are specific to `SOLVEPNP_IPPE_SQUARE` on a **near-fronto-parallel** marker
— which is exactly the nadir landing geometry, so neither can be ignored.

1. **NaN.** IPPE_SQUARE goes singular and returns `ok = True` with a NaN
   `rvec`/`tvec` in ~2.7 % of exact-nadir views. Unguarded, that NaN propagates
   straight into the CSV.
2. **Mirror branch.** A square marker has a genuine two-fold ambiguity. Near
   fronto-parallel, IPPE_SQUARE sometimes returns the branch with the marker
   face turned *away* from the camera: position roughly right, orientation
   **180° wrong**.

`solve_marker_pose()` enumerates both branches with `solvePnPGeneric` and keeps
only physically admissible ones — finite, `tvec[2] > 0`, and
`R_optical_marker[2,2] < 0` (you cannot see the front of a marker that faces
away) — picking the lowest reprojection error, and falling back through
`IPPE → ITERATIVE` only if IPPE_SQUARE yields nothing admissible. The CSV
records which solver produced each row in `pnp_solver`.

This matters downstream: the landing controller needs marker **yaw** to align on
a stroke endpoint, and a silent 180° flip would be very hard to debug later.

---

## Reading the analysis output

* **Top row of the figure** is the headline: `marker_x/y/z` vs time should be
  three flat lines, not trajectories.
* **Marker plane orientation** is an independent check needing no drone motion —
  the marker lies flat, so the estimated plane must be horizontal. If it isn't,
  the bug is rotational and nothing else in the report is worth reading yet.
* **Drift table** regresses the deviation-from-mean against roll, pitch, east,
  north, height and slant range. A trend is flagged only when `|r| ≥ 0.4` **and**
  the explained swing is ≥ 2 cm, so heteroscedastic noise (which grows with
  range) doesn't masquerade as bias.
* **Uniform scale signature**: equal slopes against all three drone axes means
  one scale error, not three extrinsics errors. The report prints the factor to
  divide the marker size by.

Deviation is measured from the run's **own mean**, so a constant offset (a
calibration question) doesn't contaminate the drift test (a transform-bug
question). The absolute offset against the SDF is reported separately, and it
also absorbs any error in the assumed spawn pose and PX4's EKF origin.

Acceptance is deliberately **not** a hard threshold: the report prints the actual
σ, and the verdict fires on *structure*, not magnitude.

---

## Notes

* `imav2026_scaled.sdf` includes three `MODERN_DOLL_FAMILY` models via
  `model://models/MODERN_DOLL_FAMILY`, which resolve only if
  `/home/aryan/imav_world_2026` is on `GZ_SIM_RESOURCE_PATH`. They're decorative
  and 25 m from the marker, so missing them is harmless — but it does print
  errors at launch, which are unrelated to this work.
* The marker texture resolves because PX4's `gz_env.sh` puts
  `Tools/simulation/gz/worlds` on `GZ_SIM_RESOURCE_PATH`, and the textures live at
  `worlds/materials/textures/`. If the marker ever renders as a plain white box,
  detections drop to zero — check that path first.
* `T_body_optical` carries a ~0.0046° residual because the SDF says `1.5707`
  rather than `π/2`. That is faithful to the model and is left alone.
* **No detections while landed is expected.** Sitting on the platform at
  z ≈ 0.09 m, the 0.733 m marker overfills the 43.3° vertical FOV; it becomes
  fully visible only above ~0.92 m nadir. Detections should start during the
  climb. If `frames` is also 0, `fast_camera_bridge.py` is not running.
* The intrinsics cross-check was confirmed live against the published
  `camera_info`: `fx = fy = 906.8841, cx = 640, cy = 360, D = 0` — the analytic
  values match the sim exactly.
