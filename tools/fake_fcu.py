#!/usr/bin/env python3
"""Stand-in for PX4 + the camera, to exercise mission_node's FSM on the bench."""
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, QoSReliabilityPolicy, QoSDurabilityPolicy, QoSHistoryPolicy
from px4_msgs.msg import (OffboardControlMode, TrajectorySetpoint, VehicleCommand,
                          VehicleLocalPosition, VehicleStatus)
from std_msgs.msg import Int32MultiArray

QOS = QoSProfile(reliability=QoSReliabilityPolicy.BEST_EFFORT,
                 durability=QoSDurabilityPolicy.TRANSIENT_LOCAL,
                 history=QoSHistoryPolicy.KEEP_LAST, depth=1)


class FakeFCU(Node):
    def __init__(self):
        super().__init__('fake_fcu')
        self.status_pub = self.create_publisher(VehicleStatus, '/fmu/out/vehicle_status_v1', QOS)
        self.pos_pub = self.create_publisher(VehicleLocalPosition, '/fmu/out/vehicle_local_position', QOS)
        self.aruco_pub = self.create_publisher(Int32MultiArray, '/aruco/ids', 10)
        self.create_subscription(VehicleCommand, '/fmu/in/vehicle_command', self.on_cmd, QOS)
        self.create_subscription(TrajectorySetpoint, '/fmu/in/trajectory_setpoint', self.on_sp, QOS)
        self.create_subscription(OffboardControlMode, '/fmu/in/offboard_control_mode', self.on_hb, QOS)

        self.z = 0.0
        self.target_z = 0.0
        self.armed = False
        self.landing = False
        self.offboard = False
        self.heartbeats = 0
        self.t = 0.0
        self.create_timer(0.02, self.tick)

    def on_hb(self, _):
        self.heartbeats += 1

    def on_sp(self, msg):
        self.target_z = msg.position[2]

    def on_cmd(self, msg):
        if msg.command == VehicleCommand.VEHICLE_CMD_COMPONENT_ARM_DISARM and msg.param1 > 0.5:
            if not self.armed:
                self.get_logger().info('FAKE: arming')
            self.armed = True
        elif msg.command == VehicleCommand.VEHICLE_CMD_NAV_LAND:
            if not self.landing:
                self.get_logger().info('FAKE: NAV_LAND received')
            self.landing = True

    def tick(self):
        self.t += 0.02

        # RC flips to Offboard at t=2s (mission_node must already be streaming setpoints)
        if not self.offboard and self.t > 2.0:
            self.offboard = True
            self.get_logger().info(f'FAKE: RC -> OFFBOARD (got {self.heartbeats} heartbeats first)')

        if self.landing:
            self.z = min(0.0, self.z + 1.0 * 0.02)   # descend (z is +down)
            if self.z >= -0.05 and self.armed:
                self.armed = False
                self.get_logger().info('FAKE: touchdown, disarmed')
        elif self.armed:
            self.z += max(-0.03, min(0.03, (self.target_z - self.z) * 0.05))

        s = VehicleStatus()
        s.timestamp = int(self.get_clock().now().nanoseconds / 1000)
        s.arming_state = VehicleStatus.ARMING_STATE_ARMED if self.armed else VehicleStatus.ARMING_STATE_DISARMED
        s.nav_state = (VehicleStatus.NAVIGATION_STATE_OFFBOARD if self.offboard and not self.landing
                       else VehicleStatus.NAVIGATION_STATE_AUTO_LAND if self.landing
                       else VehicleStatus.NAVIGATION_STATE_MANUAL)
        self.status_pub.publish(s)

        p = VehicleLocalPosition()
        p.timestamp = s.timestamp
        p.xy_valid = True
        p.z_valid = True
        p.x, p.y, p.z = 0.0, 0.0, float(self.z)
        p.heading = 0.0
        self.pos_pub.publish(p)

        # marker becomes visible 3s after we're near 2 m
        m = Int32MultiArray()
        m.data = [17] if self.z < -1.8 else []
        self.aruco_pub.publish(m)


def main():
    rclpy.init()
    n = FakeFCU()
    try:
        rclpy.spin(n)
    except KeyboardInterrupt:
        pass
    n.destroy_node()
    rclpy.try_shutdown()


if __name__ == '__main__':
    main()
