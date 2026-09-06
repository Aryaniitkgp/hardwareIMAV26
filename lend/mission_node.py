#!/usr/bin/env python3
"""Trivial mission FSM: wait for RC-commanded Offboard -> arm -> takeoff ->
hover -> detect ArUco below -> report ID -> land.

No search pattern, no centering. The pilot keeps authority the whole time:
flipping the Offboard switch back at any point aborts this node's commanding.

Frames: PX4 local position is NED, so "up" is negative z.
"""

import math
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
from std_msgs.msg import Int32MultiArray


class State(Enum):
    WAIT_OFFBOARD = 'WAIT_OFFBOARD'
    ARMING = 'ARMING'
    TAKEOFF = 'TAKEOFF'
    HOVER_DETECT = 'HOVER_DETECT'
    LANDING = 'LANDING'
    DONE = 'DONE'
    ABORT = 'ABORT'


class MissionNode(Node):

    LOOP_HZ = 20.0

    def __init__(self):
        super().__init__('mission_node')

        self.declare_parameter('takeoff_altitude', 2.0)      # metres above arming point
        self.declare_parameter('altitude_tolerance', 0.25)   # metres
        self.declare_parameter('settle_time', 3.0)           # s stable at altitude before detecting
        self.declare_parameter('detections_required', 5)     # frames with a marker before we accept
        self.declare_parameter('detect_timeout', 30.0)       # s; land anyway after this
        self.declare_parameter('takeoff_timeout', 20.0)      # s
        self.declare_parameter('arm_timeout', 10.0)          # s
        # VehicleStatus is MESSAGE_VERSION 1 in px4_msgs 2.x -> versioned topic name.
        self.declare_parameter('vehicle_status_topic', '/fmu/out/vehicle_status_v1')

        self.takeoff_alt = float(self.get_parameter('takeoff_altitude').value)
        self.alt_tol = float(self.get_parameter('altitude_tolerance').value)
        self.settle_time = float(self.get_parameter('settle_time').value)
        self.detections_required = int(self.get_parameter('detections_required').value)
        self.detect_timeout = float(self.get_parameter('detect_timeout').value)
        self.takeoff_timeout = float(self.get_parameter('takeoff_timeout').value)
        self.arm_timeout = float(self.get_parameter('arm_timeout').value)
        status_topic = self.get_parameter('vehicle_status_topic').value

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
            VehicleLocalPosition, '/fmu/out/vehicle_local_position',
            self.on_local_position, px4_qos)
        self.create_subscription(
            VehicleStatus, status_topic, self.on_status, px4_qos)
        self.create_subscription(
            Int32MultiArray, '/aruco/ids', self.on_aruco, 10)

        self.local_pos = None
        self.status = None

        self.started = self.now()
        self.state = State.WAIT_OFFBOARD
        self.state_entered = self.started
        self.setpoint = None          # (north, east, down) in the PX4 local frame
        self.setpoint_yaw = 0.0
        self.at_altitude_since = None
        self.detection_counts = {}
        self.reported_id = None
        self.land_sent = False
        self.warned_no_status = False

        self.create_timer(1.0 / self.LOOP_HZ, self.tick)

        self.get_logger().info(
            f'mission_node ready. Streaming offboard heartbeat at {self.LOOP_HZ:.0f} Hz. '
            f'Flip the RC Offboard switch to start. takeoff_altitude={self.takeoff_alt} m'
        )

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

    def is_offboard(self):
        return (self.status is not None
                and self.status.nav_state == VehicleStatus.NAVIGATION_STATE_OFFBOARD)

    def is_armed(self):
        return (self.status is not None
                and self.status.arming_state == VehicleStatus.ARMING_STATE_ARMED)

    # ---------- subscriptions ----------

    def on_local_position(self, msg):
        self.local_pos = msg

    def on_status(self, msg):
        self.status = msg

    def on_aruco(self, msg):
        if self.state is not State.HOVER_DETECT:
            return
        for marker_id in msg.data:
            self.detection_counts[marker_id] = self.detection_counts.get(marker_id, 0) + 1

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

    # ---------- main loop ----------

    def tick(self):
        if self.status is None:
            if not self.warned_no_status and self.now() - self.started > 5.0:
                self.get_logger().warn(
                    'no VehicleStatus yet - is the uXRCE-DDS agent running and is '
                    f"'{self.get_parameter('vehicle_status_topic').value}' the right topic? "
                    '(check `ros2 topic list | grep vehicle_status`)')
                self.warned_no_status = True
            return

        if self.state in (State.DONE, State.ABORT):
            return

        # Track current position so the pre-arm setpoint is always "stay put".
        if self.state is State.WAIT_OFFBOARD and self.local_pos is not None:
            self.setpoint = (self.local_pos.x, self.local_pos.y, self.local_pos.z)
            self.setpoint_yaw = self.local_pos.heading

        # PX4 only accepts (and only stays in) Offboard while setpoints stream >2 Hz.
        if self.state is not State.LANDING:
            self.publish_offboard_heartbeat()
            self.publish_setpoint()

        # The pilot pulling out of Offboard aborts us, whatever we were doing.
        if self.state not in (State.WAIT_OFFBOARD, State.LANDING) and not self.is_offboard():
            self.get_logger().warn('Offboard disengaged by pilot - aborting mission commanding.')
            self.transition(State.ABORT)
            return

        handler = {
            State.WAIT_OFFBOARD: self.do_wait_offboard,
            State.ARMING: self.do_arming,
            State.TAKEOFF: self.do_takeoff,
            State.HOVER_DETECT: self.do_hover_detect,
            State.LANDING: self.do_landing,
        }[self.state]
        handler()

    def do_wait_offboard(self):
        if not self.is_offboard():
            return
        if self.local_pos is None or not (self.local_pos.xy_valid and self.local_pos.z_valid):
            self.get_logger().warn(
                'Offboard engaged but local position is not valid - holding.',
                throttle_duration_sec=2.0)
            return
        self.get_logger().info('Offboard engaged by RC.')
        self.transition(State.ARMING)

    def do_arming(self):
        if self.is_armed():
            # Freeze the arming point; everything downstream is relative to it.
            self.origin = (self.local_pos.x, self.local_pos.y, self.local_pos.z)
            self.setpoint_yaw = self.local_pos.heading
            self.setpoint = (self.origin[0], self.origin[1], self.origin[2] - self.takeoff_alt)
            self.get_logger().info(
                f'Armed. Taking off to {self.takeoff_alt:.1f} m '
                f'(target down={self.setpoint[2]:.2f} in local NED).')
            self.transition(State.TAKEOFF)
            return

        if self.elapsed() > self.arm_timeout:
            self.get_logger().error(
                'arm command not accepted within timeout - check pre-flight checks. Aborting.')
            self.transition(State.ABORT)
            return

        # Retry at 1 Hz; PX4 rejects arming until its own checks pass.
        if int(self.elapsed() * self.LOOP_HZ) % int(self.LOOP_HZ) == 0:
            self.send_command(VehicleCommand.VEHICLE_CMD_COMPONENT_ARM_DISARM, param1=1.0)

    def do_takeoff(self):
        error = abs(self.local_pos.z - self.setpoint[2])
        if error < self.alt_tol:
            if self.at_altitude_since is None:
                self.at_altitude_since = self.now()
            elif self.now() - self.at_altitude_since >= self.settle_time:
                self.get_logger().info(
                    f'Hovering at {-(self.local_pos.z - self.origin[2]):.2f} m. '
                    'Looking for ArUco marker below...')
                self.at_altitude_since = None
                self.transition(State.HOVER_DETECT)
                return
        else:
            self.at_altitude_since = None

        if self.elapsed() > self.takeoff_timeout:
            self.get_logger().error(
                f'takeoff timed out (altitude error {error:.2f} m) - landing.')
            self.transition(State.LANDING)

    def do_hover_detect(self):
        confirmed = [
            marker_id for marker_id, count in self.detection_counts.items()
            if count >= self.detections_required
        ]
        if confirmed:
            self.reported_id = min(confirmed)
            print(f'\n>>> ArUco marker detected below: ID {self.reported_id}\n', flush=True)
            self.get_logger().info(f'ArUco marker ID {self.reported_id} confirmed. Landing.')
            self.transition(State.LANDING)
            return

        if self.elapsed() > self.detect_timeout:
            self.get_logger().warn(
                f'no marker confirmed within {self.detect_timeout:.0f} s '
                f'(raw sightings: {self.detection_counts or "none"}) - landing anyway.')
            self.transition(State.LANDING)

    def do_landing(self):
        if not self.land_sent:
            # NAV_LAND hands control to PX4's AUTO.LAND, which uses the land detector
            # to disarm on touchdown. We stop streaming setpoints from here.
            self.send_command(VehicleCommand.VEHICLE_CMD_NAV_LAND)
            self.land_sent = True
            self.get_logger().info('Land command sent.')
            return

        if not self.is_armed():
            if self.reported_id is not None:
                self.get_logger().info(
                    f'Landed and disarmed. Mission complete - marker ID {self.reported_id}.')
            else:
                self.get_logger().info('Landed and disarmed. Mission complete - no marker found.')
            self.transition(State.DONE)
            return

        # Re-send once a second in case the first command was dropped.
        if self.elapsed() > 2.0 and int(self.elapsed() * self.LOOP_HZ) % int(self.LOOP_HZ) == 0:
            self.send_command(VehicleCommand.VEHICLE_CMD_NAV_LAND)


def main(args=None):
    rclpy.init(args=args)
    node = MissionNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
