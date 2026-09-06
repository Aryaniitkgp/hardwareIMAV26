# lend

Trivial PX4 offboard mission: **wait for RC-commanded Offboard → arm → takeoff → hover →
detect ArUco marker below → print its ID → land.**

No search pattern, no centering. The pilot holds authority throughout: flipping the Offboard
switch back at any point aborts the node's commanding immediately.

## Nodes

| Node | What it does |
|---|---|
| `aruco_detector` | Opens the downward mono cam, detects ArUco, publishes IDs on `/aruco/ids` (`std_msgs/Int32MultiArray`, empty = nothing seen). |
| `mission_node` | The FSM. Streams `OffboardControlMode` + `TrajectorySetpoint` at 20 Hz, arms, takes off, hovers, waits for `/aruco/ids`, lands. |

They're split so a blocking `VideoCapture.read()` can never stall the offboard setpoint
stream — PX4 drops out of Offboard if setpoints stop arriving at >2 Hz.

## State machine

```
WAIT_OFFBOARD  stream heartbeat + hold-current-position setpoint; wait for nav_state == OFFBOARD
   |                                       (this is what your RC switch triggers)
ARMING         send COMPONENT_ARM_DISARM at 1 Hz until arming_state == ARMED
   |                                       latch arming position + heading as origin
TAKEOFF        position setpoint at origin_z - takeoff_altitude; wait until within
   |                                       altitude_tolerance for settle_time seconds
HOVER_DETECT   hold; count /aruco/ids sightings; accept an ID after detections_required frames
   |                                       -> prints ">>> ArUco marker detected below: ID n"
LANDING        send NAV_LAND, stop streaming setpoints, wait for disarm
   |
DONE
```

`ABORT` is entered from any in-flight state if `nav_state` leaves `OFFBOARD`, or if arming is
rejected past `arm_timeout`. On abort the node stops publishing entirely — the FCU falls back
to whatever mode the pilot selected. Takeoff timeout and detection timeout both fall through
to `LANDING` rather than hanging.

## Build

`px4_msgs` already lives in `~/imav26-ws-2/ws_ros2`, and this package is symlinked into its
`src/`:

```bash
cd ~/imav26-ws-2/ws_ros2
colcon build --packages-select lend
source install/setup.bash
```

Note: `--symlink-install` does **not** live-link the `.py` files here — rerun `colcon build`
after every edit.

## Run

Micro-XRCE-DDS agent first (PX4 side), then:

```bash
ros2 launch lend mission.launch.py
```

or the two nodes separately, which is easier to read on the ground:

```bash
ros2 run lend aruco_detector
ros2 run lend mission_node
```

Then flip the Offboard switch on the RC.

## Parameters

### `mission_node`

| Param | Default | |
|---|---|---|
| `takeoff_altitude` | `2.0` | metres above the arming point |
| `altitude_tolerance` | `0.25` | m; how close counts as "at altitude" |
| `settle_time` | `3.0` | s stable at altitude before detection starts |
| `detections_required` | `5` | frames an ID must appear in before it's accepted |
| `detect_timeout` | `30.0` | s; lands anyway after this |
| `takeoff_timeout` | `20.0` | s |
| `arm_timeout` | `10.0` | s |
| `vehicle_status_topic` | `/fmu/out/vehicle_status_v1` | see below |

### `aruco_detector`

| Param | Default | |
|---|---|---|
| `video_device` | `/dev/video0` | the B910 downward cam |
| `dictionary` | `DICT_5X5_50` | marker is 5x5; bump to `DICT_5X5_100`/`_250`/`_1000` if its ID is ≥50 |
| `width` / `height` | `640` / `480` | |
| `fps` | `15.0` | the cam's real rate at 640x480 on this hub |
| `fourcc` | `YUYV` | `MJPG` also works, but spams "corrupt JPEG data" |
| `flip_180` | `false` | if the cam is mounted rotated |
| `show_window` | `false` | debug preview; needs a display |

## Things to check before you fly

- **Marker dictionary.** Set to `DICT_5X5_50`. If the marker's ID is ≥50, switch to
  `DICT_5X5_100`/`_250`/`_1000` or it won't be found in the smaller dictionary.
- **Camera device.** Only the B910 is plugged in right now, so it's `/dev/video0`
  (`/dev/video1` is its metadata node). Plugging the ZED in **will renumber these** — re-check
  with `ls /sys/class/video4linux/*/name | xargs -I{} sh -c 'echo {}; cat {}'` before a flight.
- **Status topic.** `px4_msgs` 2.0.1 has `VehicleStatus` at `MESSAGE_VERSION 1`, so the topic is
  `/fmu/out/vehicle_status_v1`. If your PX4 build publishes plain `/fmu/out/vehicle_status`,
  override `vehicle_status_topic`. `ros2 topic list | grep vehicle_status` settles it — the node
  logs a warning after 5 s if nothing arrives.
- **Position source.** Takeoff and hover are position setpoints in the PX4 local NED frame, so
  the FCU needs a valid local position estimate (GPS or VIO). The node refuses to arm until
  `xy_valid && z_valid`. Indoors that means the ZED VIO pipeline has to be feeding PX4 first.
- **Field of view at 2 m.** Nothing centers the drone over the marker — it must already be
  roughly under the takeoff point, within the camera's footprint at `takeoff_altitude`.

## Bench testing without the drone

`tools/fake_fcu.py` stubs out PX4 and the camera: it publishes
`VehicleStatus`/`VehicleLocalPosition`, flips to Offboard after 2 s, integrates altitude toward
whatever setpoint it receives, and fakes an ArUco ID once above 1.8 m. Run it alongside
`mission_node` to walk the whole FSM on the desk:

```bash
python3 tools/fake_fcu.py &
ros2 run lend mission_node
```
