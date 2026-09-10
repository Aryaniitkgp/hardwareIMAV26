#!/usr/bin/env python3
"""Ground test: arm the vehicle, hold it armed for a fixed dwell, then disarm.

Motors spin at idle throttle for the whole dwell. REMOVE THE PROPELLERS.

No offboard mode and no setpoints: this only sends ARM/DISARM vehicle commands
and watches VehicleStatus to confirm what PX4 actually did. The pilot keeps
authority throughout - the RC kill switch overrides everything here.

Note: PX4 disarms on its own if it sits armed on the ground without taking off
(COM_DISARM_PRENAV, 10 s by default). If the vehicle drops out of ARMED before
the dwell is up, that is PX4's own timer, not this node.
"""

from enum import Enum

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, QoSReliabilityPolicy, QoSDurabilityPolicy, QoSHistoryPolicy

from px4_msgs.msg import VehicleCommand, VehicleStatus


class State(Enum):
    WAIT_STATUS = 'WAIT_STATUS'
    ARMING = 'ARMING'
    HOLD = 'HOLD'
    DISARMING = 'DISARMING'
    DONE = 'DONE'
    ABORT = 'ABORT'


class ArmTestNode(Node):

    LOOP_HZ = 20.0

    def __init__(self):
        super().__init__('arm_test_node')

        self.declare_parameter('hold_time', 10.0)      # s armed before disarming
        self.declare_parameter('arm_timeout', 10.0)    # s to wait for PX4 to accept arming
        self.declare_parameter('disarm_timeout', 5.0)  # s to wait for disarm to take effect
        self.declare_parameter('status_timeout', 10.0)  # s to wait for the first VehicleStatus
        self.declare_parameter('force_disarm', False)  # param2=21196 on the disarm command
        # VehicleStatus is MESSAGE_VERSION 1 in px4_msgs 2.x -> versioned topic name.
        self.declare_parameter('vehicle_status_topic', '/fmu/out/vehicle_status_v1')

        self.hold_time = float(self.get_parameter('hold_time').value)
        self.arm_timeout = float(self.get_parameter('arm_timeout').value)
        self.disarm_timeout = float(self.get_parameter('disarm_timeout').value)
        self.status_timeout = float(self.get_parameter('status_timeout').value)
        self.force_disarm = bool(self.get_parameter('force_disarm').value)
        status_topic = self.get_parameter('vehicle_status_topic').value

        px4_qos = QoSProfile(
            reliability=QoSReliabilityPolicy.BEST_EFFORT,
            durability=QoSDurabilityPolicy.TRANSIENT_LOCAL,
            history=QoSHistoryPolicy.KEEP_LAST,
            depth=1,
        )

        self.command_pub = self.create_publisher(
            VehicleCommand, '/fmu/in/vehicle_command', px4_qos)
        self.create_subscription(VehicleStatus, status_topic, self.on_status, px4_qos)

        self.status = None
        self.last_command_sent = 0.0
        self.state = State.WAIT_STATUS
        self.state_entered = self.now()

        self.get_logger().warn(
            f'Ground arm test: will hold armed for {self.hold_time:.1f} s. '
            'PROPELLERS OFF. Keep the RC kill switch in hand.')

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

    def is_armed(self):
        return (self.status is not None
                and self.status.arming_state == VehicleStatus.ARMING_STATE_ARMED)

    # ---------- subscriptions ----------

    def on_status(self, msg):
        self.status = msg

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

    def send_arm_disarm(self, arm):
        # param2 = 21196 is PX4's "force" magic number; only used for disarm here.
        param2 = 21196.0 if (not arm and self.force_disarm) else 0.0
        self.send_command(
            VehicleCommand.VEHICLE_CMD_COMPONENT_ARM_DISARM,
            param1=1.0 if arm else 0.0,
            param2=param2,
        )
        self.last_command_sent = self.now()

    def retry_at_1hz(self, arm):
        if self.now() - self.last_command_sent >= 1.0:
            self.send_arm_disarm(arm)

    # ---------- main loop ----------

    def tick(self):
        handler = {
            State.WAIT_STATUS: self.do_wait_status,
            State.ARMING: self.do_arming,
            State.HOLD: self.do_hold,
            State.DISARMING: self.do_disarming,
        }.get(self.state)
        if handler is not None:
            handler()

    def do_wait_status(self):
        if self.status is not None:
            self.transition(State.ARMING)
            return
        if self.elapsed() > self.status_timeout:
            self.get_logger().error(
                'No VehicleStatus received - is the uXRCE-DDS agent running and '
                'is the topic name right? Aborting without arming.')
            self.transition(State.ABORT)

    def do_arming(self):
        if self.is_armed():
            self.get_logger().warn(
                f'ARMED - motors are spinning. Holding {self.hold_time:.1f} s.')
            self.transition(State.HOLD)
            return
        if self.elapsed() > self.arm_timeout:
            self.get_logger().error(
                'Arm command not accepted within timeout - check pre-flight checks. Aborting.')
            self.transition(State.ABORT)
            return
        # PX4 rejects arming until its own checks pass, so keep asking.
        self.retry_at_1hz(arm=True)

    def do_hold(self):
        if not self.is_armed():
            # PX4 disarmed on us (its own pre-nav timer, RC kill, or a failsafe).
            self.get_logger().warn(
                f'Disarmed externally after {self.elapsed():.1f} s of the hold. Stopping.')
            self.transition(State.DONE)
            return
        if self.elapsed() >= self.hold_time:
            self.transition(State.DISARMING)

    def do_disarming(self):
        if not self.is_armed():
            self.get_logger().info('Disarmed. Arm test complete.')
            self.transition(State.DONE)
            return
        if self.elapsed() > self.disarm_timeout:
            self.get_logger().error(
                'Still armed after the disarm timeout - use the RC kill switch. '
                'Re-run with force_disarm:=true to send a forced disarm.')
            self.transition(State.ABORT)
            return
        self.retry_at_1hz(arm=False)


def main(args=None):
    rclpy.init(args=args)
    node = ArmTestNode()
    try:
        while rclpy.ok() and node.state not in (State.DONE, State.ABORT):
            rclpy.spin_once(node, timeout_sec=0.1)
    except KeyboardInterrupt:
        # Ctrl-C while armed: make a best effort to shut the motors down.
        if node.is_armed():
            node.get_logger().warn('Interrupted while armed - sending disarm.')
            node.send_arm_disarm(arm=False)
            for _ in range(10):
                rclpy.spin_once(node, timeout_sec=0.1)
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
