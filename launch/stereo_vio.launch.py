#!/usr/bin/env python3
"""Launches rtabmap_odom's stereo_odometry node against gz_ros_bridge.py's
stereo + IMU topics.

Run gz_ros_bridge.py separately first (it needs a live PX4/Gazebo spawn),
then:
    ros2 launch /home/aryan/landing_final/launch/stereo_vio.launch.py

Output: nav_msgs/Odometry on /drone/vio/odom -- consumed next by the
VehicleOdometry converter that feeds PX4's EKF2 via
/fmu/in/vehicle_visual_odometry.
"""

from launch import LaunchDescription
from launch_ros.actions import Node


def generate_launch_description():
    # stereo_odometry needs base_link -> stereo_left_link in TF to rotate
    # IMU readings into the camera frame (subscribe_imu=True). No
    # robot_state_publisher/URDF exists for this vehicle, so publish the
    # static offset directly -- must match x500_dual_cam/model.sdf's
    # stereo_left_link pose relative to base_link (0.12, 0.0675, 0.242,
    # zero rotation; camera axes are aligned with body axes). Y offset
    # verified empirically -- gz-sim renders local +Y as image-left here.
    static_tf_node = Node(
        package="tf2_ros",
        executable="static_transform_publisher",
        name="base_link_to_stereo_left",
        arguments=[
            "--x", "0.12", "--y", "0.0675", "--z", "0.242",
            "--qx", "0", "--qy", "0", "--qz", "0", "--qw", "1",
            "--frame-id", "base_link", "--child-frame-id", "stereo_left_link",
        ],
    )

    stereo_odometry_node = Node(
        package="rtabmap_odom",
        executable="stereo_odometry",
        name="stereo_odometry",
        output="screen",
        parameters=[{
            "frame_id": "base_link",
            "odom_frame_id": "odom",
            "publish_tf": False,
            "approx_sync": True,
            "subscribe_imu": True,
            "wait_imu_to_init": True,
            "topic_queue_size": 10,
            "sync_queue_size": 10,
        }],
        remappings=[
            ("left/image_rect", "/drone/stereo/left/image_raw"),
            ("right/image_rect", "/drone/stereo/right/image_raw"),
            ("left/camera_info", "/drone/stereo/left/camera_info"),
            ("right/camera_info", "/drone/stereo/right/camera_info"),
            ("imu", "/drone/imu"),
            ("odom", "/drone/vio/odom"),
        ],
    )

    return LaunchDescription([static_tf_node, stereo_odometry_node])
