#!/usr/bin/env python3
"""Converts RTAB-Map's stereo VIO output into PX4's external vision input.

    /drone/vio/odom (nav_msgs/Odometry, ROS body convention: X-forward,
                      Y-left, Z-up -- REP103 FLU, since our TF tree gives
                      stereo_odometry a base_link frame that matches
                      x500_dual_cam/model.sdf's own body convention 1:1)
        -> /fmu/in/vehicle_visual_odometry (px4_msgs/VehicleOdometry,
                      PX4 body convention: X-forward, Y-right, Z-down, FRD)

FLU -> FRD is a 180 deg rotation about the body X axis (roll flip): Y and Z
negate, X is unchanged. This holds for position, linear velocity (already
body-frame in nav_msgs/Odometry's child_frame_id=base_link) and angular
velocity alike. Orientation gets the same rotation applied via quaternion
conjugation.

Requires the px4_ros_ws overlay sourced (for px4_msgs) on top of ROS 2:
    source /opt/ros/humble/setup.bash
    source /home/aryan/px4_ros_ws/install/setup.bash
    python3 vio_to_px4.py
"""

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSDurabilityPolicy, QoSHistoryPolicy, QoSProfile, QoSReliabilityPolicy

from nav_msgs.msg import Odometry
from px4_msgs.msg import VehicleOdometry

# 180 deg rotation about body X axis, Hamilton [w, x, y, z].
_FLIP_W, _FLIP_X, _FLIP_Y, _FLIP_Z = 0.0, 1.0, 0.0, 0.0


def _quat_mul(a, b):
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return (
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    )


def flu_to_frd_orientation(qx, qy, qz, qw):
    """Rotate a FLU-body orientation quaternion into FRD-body."""
    flip = (_FLIP_W, _FLIP_X, _FLIP_Y, _FLIP_Z)
    flip_conj = (_FLIP_W, -_FLIP_X, -_FLIP_Y, -_FLIP_Z)
    q = (qw, qx, qy, qz)
    w, x, y, z = _quat_mul(_quat_mul(flip, q), flip_conj)
    return w, x, y, z  # [w, x, y, z], matches VehicleOdometry.q ordering


class VioToPx4(Node):

    def __init__(self):
        super().__init__("vio_to_px4_bridge")

        px4_qos = QoSProfile(
            reliability=QoSReliabilityPolicy.BEST_EFFORT,
            durability=QoSDurabilityPolicy.TRANSIENT_LOCAL,
            history=QoSHistoryPolicy.KEEP_LAST,
            depth=5,
        )
        self.pub = self.create_publisher(
            VehicleOdometry, "/fmu/in/vehicle_visual_odometry", px4_qos
        )
        self.sub = self.create_subscription(
            Odometry, "/drone/vio/odom", self._odom_cb, 10
        )
        self.get_logger().info(
            "Bridging ros '/drone/vio/odom' -> px4 '/fmu/in/vehicle_visual_odometry'"
        )

    def _odom_cb(self, msg: Odometry):
        p = msg.pose.pose.position
        q = msg.pose.pose.orientation
        v = msg.twist.twist.linear
        w = msg.twist.twist.angular

        out = VehicleOdometry()
        out.timestamp = int(self.get_clock().now().nanoseconds / 1000)
        stamp = msg.header.stamp
        out.timestamp_sample = int(stamp.sec * 1_000_000 + stamp.nanosec / 1000)

        out.pose_frame = VehicleOdometry.POSE_FRAME_FRD
        out.position = [float(p.x), float(-p.y), float(-p.z)]

        qw_frd, qx_frd, qy_frd, qz_frd = flu_to_frd_orientation(q.x, q.y, q.z, q.w)
        out.q = [float(qw_frd), float(qx_frd), float(qy_frd), float(qz_frd)]

        out.velocity_frame = VehicleOdometry.VELOCITY_FRAME_BODY_FRD
        out.velocity = [float(v.x), float(-v.y), float(-v.z)]
        out.angular_velocity = [float(w.x), float(-w.y), float(-w.z)]

        pos_cov = msg.pose.covariance
        out.position_variance = [float(pos_cov[0]), float(pos_cov[7]), float(pos_cov[14])]
        out.orientation_variance = [float(pos_cov[21]), float(pos_cov[28]), float(pos_cov[35])]
        vel_cov = msg.twist.covariance
        out.velocity_variance = [float(vel_cov[0]), float(vel_cov[7]), float(vel_cov[14])]

        out.reset_counter = 0
        out.quality = 0

        self.pub.publish(out)


def main():
    rclpy.init()
    node = VioToPx4()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
