#!/usr/bin/env python3
"""Takeoff to a fixed altitude, hold it for a dwell, then land.

Engaged by the RC Offboard switch, exactly like mission_node: the pilot flips
Offboard, this node arms and flies, and flipping back aborts it instantly.

Height comes from two independent sources and both are logged:
  * EKF altitude  - -z of VehicleLocalPosition, relative to the arming point.
  * Rangefinder   - dist_bottom, the terrain estimate (valid only when a range
                    sensor is actually being fused; see dist_bottom_valid).
Control uses the EKF altitude, because that is what PX4's position controller
tracks. dist_bottom is reported as a cross-check, and optionally used to correct
the setpoint when `use_rangefinder` is set and the reading is valid.

Holding position is what kills the jitter: the ARK Flow's optical flow feeds the
EKF's velocity estimate, and a fixed position setpoint lets the controller damp
against it. The node still accepts motion commands on /hover/cmd_vel
(geometry_msgs/Twist, body-relative m/s), which are integrated into the setpoint
- so it behaves like Position mode: rock still unless something asks it to move.

Frames: PX4 local position is NED, so "up" is negative z.
"""

import csv
import math
import os
from datetime import datetime
from enum import Enum

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, QoSReliabilityPolicy, QoSDurabilityPolicy, QoSHistoryPolicy

from px4_msgs.msg import (
    OffboardControlMode,
    TrajectorySetpoint,
    VehicleCommand,
    VehicleLocalPosition,
    VehicleStatus,
)
from geometry_msgs.msg import Twist, PoseStamped
from std_msgs.msg import Int32MultiArray


class State(Enum):
    WAIT_OFFBOARD = 'WAIT_OFFBOARD'
    ARMING = 'ARMING'
    TAKEOFF = 'TAKEOFF'
    HOVER = 'HOVER'
    RETURN = 'RETURN'
    LANDING = 'LANDING'
    DONE = 'DONE'
    ABORT = 'ABORT'


class HoverNode(Node):

    LOOP_HZ = 20.0

    def __init__(self):
        super().__init__('hover_node')

        self.declare_parameter('hover_altitude', 1.8)        # m above the arming point
        self.declare_parameter('hover_time', 25.0)           # s to hold once settled
        self.declare_parameter('altitude_tolerance', 0.15)   # m
        self.declare_parameter('settle_time', 2.0)           # s within tolerance before the dwell starts
        self.declare_parameter('takeoff_timeout', 25.0)      # s
        self.declare_parameter('arm_timeout', 10.0)          # s
        self.declare_parameter('max_speed', 0.5)             # m/s cap on /hover/cmd_vel
        self.declare_parameter('return_tolerance', 0.15)     # m; how close to the takeoff point
        self.declare_parameter('return_timeout', 15.0)       # s; land anyway after this
        self.declare_parameter('use_rangefinder', False)     # trust dist_bottom for altitude hold
        self.declare_parameter('report_period', 2.0)         # s between height reports
        self.declare_parameter('link_warn_period', 5.0)      # s between "no FCU data" warnings
        self.declare_parameter('log_csv', True)              # write a flight CSV
        self.declare_parameter('log_dir', '/home/ark-jetson-orin/Downloads/cam/lend/logs')   # where the CSV lands
        self.declare_parameter('log_rate', 10.0)             # rows/s while flying
        # px4_msgs 2.x publishes these as MESSAGE_VERSION 1 -> versioned topic names.
        self.declare_parameter('vehicle_status_topic', '/fmu/out/vehicle_status_v1')
        self.declare_parameter('local_position_topic', '/fmu/out/vehicle_local_position_v1')

        self.hover_alt = float(self.get_parameter('hover_altitude').value)
        self.hover_time = float(self.get_parameter('hover_time').value)
        self.alt_tol = float(self.get_parameter('altitude_tolerance').value)
        self.settle_time = float(self.get_parameter('settle_time').value)
        self.takeoff_timeout = float(self.get_parameter('takeoff_timeout').value)
        self.arm_timeout = float(self.get_parameter('arm_timeout').value)
        self.max_speed = float(self.get_parameter('max_speed').value)
        self.return_tolerance = float(self.get_parameter('return_tolerance').value)
        self.return_timeout = float(self.get_parameter('return_timeout').value)
        self.use_rangefinder = bool(self.get_parameter('use_rangefinder').value)
        self.report_period = float(self.get_parameter('report_period').value)
        self.link_warn_period = float(self.get_parameter('link_warn_period').value)
        self.log_csv = bool(self.get_parameter('log_csv').value)
        self.log_dir = os.path.expanduser(str(self.get_parameter('log_dir').value))
        self.log_rate = float(self.get_parameter('log_rate').value)
        status_topic = self.get_parameter('vehicle_status_topic').value
        position_topic = self.get_parameter('local_position_topic').value

        px4_qos = QoSProfile(
            reliability=QoSReliabilityPolicy.BEST_EFFORT,
            durability=QoSDurabilityPolicy.TRANSIENT_LOCAL,
            history=QoSHistoryPolicy.KEEP_LAST,
            depth=1,
        )

        self.offboard_pub = self.create_publisher(
            OffboardControlMode, '/fmu/in/offboard_control_mode', px4_qos)
        self.setpoint_pub = self.create_publisher(
            TrajectorySetpoint, '/fmu/in/trajectory_setpoint', px4_qos)
        self.command_pub = self.create_publisher(
            VehicleCommand, '/fmu/in/vehicle_command', px4_qos)

        self.create_subscription(
            VehicleLocalPosition, position_topic, self.on_local_position, px4_qos)
        self.create_subscription(
            VehicleStatus, status_topic, self.on_status, px4_qos)
        self.create_subscription(Twist, '/hover/cmd_vel', self.on_cmd_vel, 10)
        # Detection state is logged alongside flight state so one CSV row shows
        # both what the drone was doing and what it could see at that instant.
        self.create_subscription(Int32MultiArray, '/aruco/ids', self.on_aruco_ids, 10)
        self.create_subscription(PoseStamped, '/aruco/pose', self.on_aruco_pose, 10)

        self.status = None
        self.local_pos = None
        self.state = State.WAIT_OFFBOARD
        self.state_entered = self.now()
        self.last_command_sent = 0.0
        self.last_report = 0.0
        self.last_link_warn = 0.0

        self.origin = None          # (x, y, z) latched at arming
        self.origin_yaw = 0.0
        self.setpoint = None        # absolute NED position setpoint
        self.setpoint_yaw = 0.0
        self.cmd_vel = (0.0, 0.0, 0.0)
        self.last_cmd_vel_time = 0.0
        self.settled_since = None
        self.rangefinder_seen = False

        # Detection state, refreshed by the aruco subscriptions.
        self.aruco_ids = []
        self.aruco_pose = None        # (x, y, z) in the camera optical frame
        self.aruco_pose_time = 0.0
        self.detect_frames = 0        # frames the detector reported any marker
        self.detect_total = 0         # frames the detector reported on at all

        self.csv_file = None
        self.csv_writer = None
        self.csv_path = None
        self.last_log = 0.0
        self.log_opened = 0.0
        self.log_rows = 0

        self.get_logger().info(
            f'hover_node up: waiting for RC Offboard. Target {self.hover_alt:.2f} m '
            f'for {self.hover_time:.0f} s.')

        self.create_timer(1.0 / self.LOOP_HZ, self.tick)

    # ---------- helpers ----------

    def now(self):
        return self.get_clock().now().nanoseconds / 1e9

    def px4_timestamp(self):
        return int(self.get_clock().now().nanoseconds / 1000)

    def elapsed(self):
        return self.now() - self.state_entered

    def transition(self, new_state):
        self.get_logger().info(f'{self.state.value} -> {new_state.value}')
        self.state = new_state
        self.state_entered = self.now()
        self.last_command_sent = 0.0

    def is_offboard(self):
        return (self.status is not None
                and self.status.nav_state == VehicleStatus.NAVIGATION_STATE_OFFBOARD)

    def is_armed(self):
        return (self.status is not None
                and self.status.arming_state == VehicleStatus.ARMING_STATE_ARMED)

    def ekf_altitude(self):
        """Height above the arming point, positive up."""
        if self.local_pos is None or self.origin is None:
            return None
        return self.origin[2] - self.local_pos.z

    def rangefinder_altitude(self):
        """Terrain distance from the range sensor, or None when not fused."""
        if self.local_pos is None or not self.local_pos.dist_bottom_valid:
            return None
        return float(self.local_pos.dist_bottom)

    def control_altitude(self):
        """The altitude the controller compares against the target."""
        if self.use_rangefinder:
            rng = self.rangefinder_altitude()
            if rng is not None:
                return rng
        return self.ekf_altitude()

    def report_height(self):
        if self.now() - self.last_report < self.report_period:
            return
        self.last_report = self.now()

        ekf = self.ekf_altitude()
        rng = self.rangefinder_altitude()
        ekf_s = f'{ekf:.2f} m' if ekf is not None else 'n/a'
        rng_s = f'{rng:.2f} m' if rng is not None else 'invalid'
        vx = vy = float('nan')
        if self.local_pos is not None and self.local_pos.v_xy_valid:
            vx, vy = self.local_pos.vx, self.local_pos.vy
        drift = math.hypot(vx, vy) if not math.isnan(vx) else float('nan')
        self.get_logger().info(
            f'[{self.state.value}] ekf_alt={ekf_s}  rangefinder={rng_s}  '
            f'flow_speed={drift:.2f} m/s')

    # ---------- CSV flight log ----------

    CSV_COLUMNS = [
        't',                  # s since the log opened (i.e. since arming)
        'state',              # FSM state
        'target_alt',         # commanded altitude, m
        'ekf_alt',            # height above arming point, m (rangefinder-referenced EKF)
        'alt_error',          # ekf_alt - target_alt, m
        'dist_bottom',        # raw terrain estimate, m (blank when not fused)
        'dist_bottom_valid',
        'drift',              # horizontal distance from the arming point, m
        'drift_x', 'drift_y', # components of that drift, m (NED)
        'speed',              # horizontal speed, m/s (optical-flow derived)
        'vx', 'vy', 'vz',
        'heading',            # rad
        'armed',
        'marker_seen',        # 1 if the detector saw any marker this row
        'marker_ids',         # space-separated
        'marker_x', 'marker_y', 'marker_z',   # pose in camera frame, m
        'marker_range',       # straight-line distance to marker, m
        'detect_frames', 'detect_total', 'detect_rate',
    ]

    def open_csv(self):
        """Start the log. Called once, at arming."""
        if not self.log_csv or self.csv_writer is not None:
            return
        try:
            os.makedirs(self.log_dir, exist_ok=True)
            stamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            self.csv_path = os.path.join(self.log_dir, f'hover_{stamp}.csv')
            self.csv_file = open(self.csv_path, 'w', newline='')
            self.csv_writer = csv.writer(self.csv_file)
            self.csv_writer.writerow(self.CSV_COLUMNS)
            self.log_opened = self.now()
            self.get_logger().info(f'logging flight to {self.csv_path}')
        except OSError as exc:
            # A log we cannot write must never take the flight down.
            self.get_logger().error(f'could not open flight log: {exc}. Continuing without it.')
            self.csv_file = None
            self.csv_writer = None

    def log_row(self):
        if self.csv_writer is None or self.local_pos is None:
            return
        if self.now() - self.last_log < 1.0 / self.log_rate:
            return
        self.last_log = self.now()

        lp = self.local_pos
        ekf = self.ekf_altitude()
        rng = self.rangefinder_altitude()

        drift_x = drift_y = drift = float('nan')
        if self.origin is not None:
            drift_x = lp.x - self.origin[0]
            drift_y = lp.y - self.origin[1]
            drift = math.hypot(drift_x, drift_y)

        speed = math.hypot(lp.vx, lp.vy) if lp.v_xy_valid else float('nan')

        # A pose older than half a second is stale - treat it as no fix.
        pose = self.aruco_pose if (self.now() - self.aruco_pose_time) < 0.5 else None
        mx, my, mz, mrange = ('', '', '', '')
        if pose is not None:
            mx, my, mz = (f'{v:.4f}' for v in pose)
            mrange = f'{math.sqrt(sum(v * v for v in pose)):.4f}'

        rate = (self.detect_frames / self.detect_total) if self.detect_total else 0.0

        def fmt(v, places=4):
            return '' if v is None or (isinstance(v, float) and math.isnan(v)) else f'{v:.{places}f}'

        target = self.hover_alt if self.origin is not None else None

        self.csv_writer.writerow([
            f'{self.now() - self.log_opened:.3f}',
            self.state.value,
            fmt(target, 3),
            fmt(ekf, 3),
            fmt(None if (ekf is None or target is None) else ekf - target, 3),
            fmt(rng, 3),
            int(lp.dist_bottom_valid),
            fmt(drift, 3), fmt(drift_x, 3), fmt(drift_y, 3),
            fmt(speed, 3),
            fmt(lp.vx, 3), fmt(lp.vy, 3), fmt(lp.vz, 3),
            fmt(lp.heading, 4),
            int(self.is_armed()),
            int(bool(self.aruco_ids)),
            ' '.join(str(i) for i in self.aruco_ids),
            mx, my, mz, mrange,
            self.detect_frames, self.detect_total, f'{rate:.4f}',
        ])
        self.log_rows += 1

    def close_csv(self):
        if self.csv_file is None:
            return
        try:
            self.csv_file.close()
            rate = (100.0 * self.detect_frames / self.detect_total) if self.detect_total else 0.0
            self.get_logger().info(
                f'flight log written: {self.csv_path} ({self.log_rows} rows, '
                f'marker seen in {self.detect_frames}/{self.detect_total} frames = {rate:.1f}%)')
        finally:
            self.csv_file = None
            self.csv_writer = None

    # ---------- subscriptions ----------

    def on_local_position(self, msg):
        self.local_pos = msg
        if msg.dist_bottom_valid and not self.rangefinder_seen:
            self.rangefinder_seen = True
            self.get_logger().info('rangefinder is being fused (dist_bottom_valid).')

    def on_status(self, msg):
        self.status = msg

    def on_aruco_ids(self, msg):
        self.aruco_ids = list(msg.data)
        self.detect_total += 1
        if msg.data:
            self.detect_frames += 1

    def on_aruco_pose(self, msg):
        self.aruco_pose = (msg.pose.position.x, msg.pose.position.y, msg.pose.position.z)
        self.aruco_pose_time = self.now()

    def on_cmd_vel(self, msg):
        # Body-relative m/s; x forward, y right, z up. Clamped to max_speed.
        def clamp(v):
            return max(-self.max_speed, min(self.max_speed, float(v)))
        self.cmd_vel = (clamp(msg.linear.x), clamp(msg.linear.y), clamp(msg.linear.z))
        self.last_cmd_vel_time = self.now()

    # ---------- PX4 output ----------

    def send_command(self, command, **params):
        msg = VehicleCommand()
        msg.timestamp = self.px4_timestamp()
        msg.command = command
        msg.param1 = float(params.get('param1', 0.0))
        msg.param2 = float(params.get('param2', 0.0))
        msg.param3 = float(params.get('param3', 0.0))
        msg.param4 = float(params.get('param4', 0.0))
        msg.param7 = float(params.get('param7', 0.0))
        msg.target_system = 1
        msg.target_component = 1
        msg.source_system = 1
        msg.source_component = 1
        msg.from_external = True
        self.command_pub.publish(msg)

    def publish_offboard_heartbeat(self):
        msg = OffboardControlMode()
        msg.timestamp = self.px4_timestamp()
        msg.position = True
        msg.velocity = False
        msg.acceleration = False
        msg.attitude = False
        msg.body_rate = False
        self.offboard_pub.publish(msg)

    def publish_setpoint(self):
        if self.setpoint is None:
            return
        msg = TrajectorySetpoint()
        msg.timestamp = self.px4_timestamp()
        msg.position = [float(v) for v in self.setpoint]
        msg.velocity = [math.nan] * 3
        msg.acceleration = [math.nan] * 3
        msg.yaw = float(self.setpoint_yaw)
        self.setpoint_pub.publish(msg)

    def apply_cmd_vel(self):
        """Integrate /hover/cmd_vel into the position setpoint.

        A stale command (nothing new for 0.5 s) decays to zero, so losing the
        commanding process leaves the drone parked rather than drifting.
        """
        if self.setpoint is None:
            return
        if self.now() - self.last_cmd_vel_time > 0.5:
            self.cmd_vel = (0.0, 0.0, 0.0)
            return
        vx_b, vy_b, vz_up = self.cmd_vel
        if vx_b == 0.0 and vy_b == 0.0 and vz_up == 0.0:
            return
        dt = 1.0 / self.LOOP_HZ
        # Body -> NED using the latched heading.
        c, s = math.cos(self.setpoint_yaw), math.sin(self.setpoint_yaw)
        north = (vx_b * c - vy_b * s) * dt
        east = (vx_b * s + vy_b * c) * dt
        down = -vz_up * dt
        self.setpoint = (
            self.setpoint[0] + north,
            self.setpoint[1] + east,
            self.setpoint[2] + down,
        )

    # ---------- main loop ----------

    def tick(self):
        if self.state in (State.DONE, State.ABORT):
            return

        if self.status is None or self.local_pos is None:
            # Waiting for Offboard is normal; silence for this long is not - it
            # means the uXRCE-DDS agent is down or the topic names are wrong.
            if self.now() - self.last_link_warn >= self.link_warn_period:
                self.last_link_warn = self.now()
                missing = []
                if self.status is None:
                    missing.append('VehicleStatus')
                if self.local_pos is None:
                    missing.append('VehicleLocalPosition')
                self.get_logger().warn(
                    f'no {" or ".join(missing)} yet - is the uXRCE-DDS agent running?')
            return

        # Losing Offboard means the pilot took over. Stop commanding immediately.
        if (self.state in (State.ARMING, State.TAKEOFF, State.HOVER, State.RETURN)
                and not self.is_offboard()):
            self.get_logger().warn('Offboard dropped - pilot has control. Aborting.')
            self.transition(State.ABORT)
            return

        # Before arming, the setpoint is always "stay exactly where you are":
        # PX4 needs a setpoint stream before it will accept Offboard at all.
        if self.local_pos is not None and self.origin is None:
            self.setpoint = (self.local_pos.x, self.local_pos.y, self.local_pos.z)
            self.setpoint_yaw = self.local_pos.heading

        self.publish_offboard_heartbeat()
        if self.state is not State.LANDING:
            self.publish_setpoint()
        self.report_height()
        self.log_row()

        handler = {
            State.WAIT_OFFBOARD: self.do_wait_offboard,
            State.ARMING: self.do_arming,
            State.TAKEOFF: self.do_takeoff,
            State.HOVER: self.do_hover,
            State.RETURN: self.do_return,
            State.LANDING: self.do_landing,
        }.get(self.state)
        if handler is not None:
            handler()

    def do_wait_offboard(self):
        if self.local_pos is None:
            return
        if self.is_offboard():
            self.transition(State.ARMING)

    def do_arming(self):
        if self.is_armed():
            # Freeze the arming point; the target altitude is relative to it.
            self.origin = (self.local_pos.x, self.local_pos.y, self.local_pos.z)
            self.origin_yaw = self.local_pos.heading
            self.setpoint_yaw = self.origin_yaw
            self.setpoint = (self.origin[0], self.origin[1], self.origin[2] - self.hover_alt)
            self.open_csv()
            self.get_logger().info(
                f'Armed. Climbing to {self.hover_alt:.2f} m above the arming point.')
            self.transition(State.TAKEOFF)
            return

        if self.elapsed() > self.arm_timeout:
            self.get_logger().error(
                'Arm command not accepted within timeout - check pre-flight checks. Aborting.')
            self.transition(State.ABORT)
            return

        # Retry at 1 Hz; PX4 rejects arming until its own checks pass.
        if self.now() - self.last_command_sent >= 1.0:
            self.send_command(VehicleCommand.VEHICLE_CMD_COMPONENT_ARM_DISARM, param1=1.0)
            self.last_command_sent = self.now()

    def do_takeoff(self):
        alt = self.control_altitude()
        if alt is None:
            return

        if abs(alt - self.hover_alt) <= self.alt_tol:
            if self.settled_since is None:
                self.settled_since = self.now()
            elif self.now() - self.settled_since >= self.settle_time:
                self.get_logger().info(
                    f'Stable at {alt:.2f} m. Hovering for {self.hover_time:.0f} s.')
                self.settled_since = None
                self.transition(State.HOVER)
            return

        self.settled_since = None
        if self.elapsed() > self.takeoff_timeout:
            self.get_logger().error(
                f'Did not reach {self.hover_alt:.2f} m within {self.takeoff_timeout:.0f} s '
                f'(at {alt:.2f} m). Returning and landing.')
            self.setpoint = (self.origin[0], self.origin[1], self.local_pos.z)
            self.setpoint_yaw = self.origin_yaw
            self.transition(State.RETURN)

    def do_hover(self):
        self.apply_cmd_vel()

        remaining = self.hover_time - self.elapsed()
        if remaining <= 0.0:
            # Fly back over the takeoff point before descending, so we land where
            # we launched rather than wherever the hover drifted to.
            self.setpoint = (self.origin[0], self.origin[1],
                             self.origin[2] - self.hover_alt)
            self.setpoint_yaw = self.origin_yaw
            self.get_logger().info('Hover complete. Returning to the takeoff point.')
            self.transition(State.RETURN)

    def do_return(self):
        """Hold altitude and close the horizontal gap to the arming point."""
        if self.local_pos is None or self.origin is None:
            return

        dx = self.local_pos.x - self.origin[0]
        dy = self.local_pos.y - self.origin[1]
        offset = math.hypot(dx, dy)

        if offset <= self.return_tolerance:
            self.get_logger().info(
                f'Over the takeoff point ({offset:.2f} m off). Landing.')
            self.transition(State.LANDING)
            return

        if self.elapsed() > self.return_timeout:
            self.get_logger().warn(
                f'Still {offset:.2f} m from the takeoff point after '
                f'{self.return_timeout:.0f} s. Landing here.')
            self.transition(State.LANDING)

    def do_landing(self):
        # Hand the descent to PX4's own land mode, which knows how to detect
        # touchdown and disarm. We stop streaming setpoints from here.
        if self.now() - self.last_command_sent >= 1.0 and self.is_armed():
            self.send_command(VehicleCommand.VEHICLE_CMD_NAV_LAND)
            self.last_command_sent = self.now()

        if not self.is_armed():
            self.get_logger().info('Landed and disarmed. Hover test complete.')
            self.transition(State.DONE)


def main(args=None):
    rclpy.init(args=args)
    node = HoverNode()
    try:
        # Exit once the flight is over, rather than spinning forever: the launch
        # file keys its shutdown off this process ending.
        while rclpy.ok() and node.state not in (State.DONE, State.ABORT):
            rclpy.spin_once(node, timeout_sec=0.1)
    except KeyboardInterrupt:
        pass
    finally:
        # Flush the log even on Ctrl-C or an abort - a partial flight log is
        # exactly what you want after something went wrong.
        node.close_csv()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
