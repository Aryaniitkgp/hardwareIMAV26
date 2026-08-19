#!/usr/bin/env python3
"""Custom ROS 2 <-> Gazebo bridge (no ros_gz_bridge / parameter_bridge).

Subscribes directly to Gazebo Transport topics via the gz-transport Python
bindings and republishes images/camera_info/IMU as standard ROS 2 messages,
matching the topic layout rtabmap_odom's stereo_odometry node expects.

Gazebo topics (defined in x500_dual_cam/model.sdf + server.config's IMU
system attached to base_link):
    /drone/stereo/left/image        -> ROS: /drone/stereo/left/image_raw
    /drone/stereo/left/camera_info  -> ROS: /drone/stereo/left/camera_info
    /drone/stereo/right/image       -> ROS: /drone/stereo/right/image_raw
    /drone/stereo/right/camera_info -> ROS: /drone/stereo/right/camera_info
    /drone/down_camera              -> ROS: /drone/down_camera/image_raw
    /world/<WORLD_NAME>/model/<MODEL_NAME>/link/base_link/sensor/imu_sensor/imu
                                     -> ROS: /drone/imu
    /world/<WORLD_NAME>/model/<MODEL_NAME>/link/lidar_sensor_link/sensor/lidar/scan
                                     -> ROS: /drone/rangefinder  (TFmini)

gz-sim computes each stereo camera's CameraInfo independently -- it has no
notion of "these two form a stereo pair", so the right camera's projection
matrix comes through with Tx=0 instead of the expected -fx*baseline. This
bridge patches that in before publishing, since RTAB-Map's stereo depth
math depends on it.
"""

import argparse
import array
import math
import time

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import CameraInfo, Image, Imu, Range

import gz.transport13 as gz_transport
import gz.msgs10.camera_info_pb2 as gz_camera_info_pb2
import gz.msgs10.image_pb2 as gz_image_pb2
import gz.msgs10.imu_pb2 as gz_imu_pb2
import gz.msgs10.laserscan_pb2 as gz_laserscan_pb2

# Must match the world name and spawned model instance name (PX4_GZ_WORLD /
# gz_x500_dual_cam target -> "<model_name>_0" for the first instance).
WORLD_NAME = "landing_pad"
MODEL_NAME = "x500_dual_cam_0"
IMU_GZ_TOPIC = (
    f"/world/{WORLD_NAME}/model/{MODEL_NAME}/link/base_link/sensor/imu_sensor/imu"
)
# Downward TFmini rangefinder. The link name is fixed by PX4's gz_bridge,
# which subscribes to this exact path to produce its distance_sensor uORB.
LIDAR_GZ_TOPIC = (
    f"/world/{WORLD_NAME}/model/{MODEL_NAME}/link/lidar_sensor_link/sensor/lidar/scan"
)

# TFmini beam divergence, 2.3 deg in radians. Reported in sensor_msgs/Range
# so downstream code knows the footprint the reading is averaged over.
LIDAR_FOV_RAD = 0.0401

# Stereo baseline in meters, must match x500_dual_cam/model.sdf's
# stereo_left_link / stereo_right_link Y offset (0.0675 - -0.0075).
STEREO_BASELINE_M = 0.075

# gz PixelFormatType -> (ROS encoding, bytes per pixel)
GZ_PIXEL_FORMAT_MAP = {
    gz_image_pb2.PixelFormatType.RGB_INT8: ("rgb8", 3),
    gz_image_pb2.PixelFormatType.BGR_INT8: ("bgr8", 3),
    gz_image_pb2.PixelFormatType.RGBA_INT8: ("rgba8", 4),
    gz_image_pb2.PixelFormatType.BGRA_INT8: ("bgra8", 4),
    gz_image_pb2.PixelFormatType.L_INT8: ("mono8", 1),
    gz_image_pb2.PixelFormatType.L_INT16: ("mono16", 2),
}


class GzRosCameraBridge(Node):

    def __init__(self, sensors=("stereo", "down", "imu", "lidar")):
        super().__init__("gz_ros_camera_bridge")

        self._shutting_down = False
        self.gz_node = gz_transport.Node()
        self._gz_topics = []
        pairs = []

        # Relaying every camera at once saturates the GIL and starves the
        # IMU/lidar callbacks, so bridge only what the current task needs:
        # "stereo" for VIO, "down,imu,lidar" for landing.
        if "stereo" in sensors:
            self.stereo_left_pub = self.create_publisher(Image, "/drone/stereo/left/image_raw", 10)
            self.stereo_right_pub = self.create_publisher(Image, "/drone/stereo/right/image_raw", 10)
            self.stereo_left_info_pub = self.create_publisher(CameraInfo, "/drone/stereo/left/camera_info", 10)
            self.stereo_right_info_pub = self.create_publisher(CameraInfo, "/drone/stereo/right/camera_info", 10)
            self.gz_node.subscribe(
                gz_image_pb2.Image, "/drone/stereo/left/image", self._stereo_left_cb)
            self.gz_node.subscribe(
                gz_image_pb2.Image, "/drone/stereo/right/image", self._stereo_right_cb)
            self.gz_node.subscribe(
                gz_camera_info_pb2.CameraInfo, "/drone/stereo/left/camera_info", self._stereo_left_info_cb)
            self.gz_node.subscribe(
                gz_camera_info_pb2.CameraInfo, "/drone/stereo/right/camera_info", self._stereo_right_info_cb)
            pairs += [
                ("/drone/stereo/left/image", "/drone/stereo/left/image_raw"),
                ("/drone/stereo/left/camera_info", "/drone/stereo/left/camera_info"),
                ("/drone/stereo/right/image", "/drone/stereo/right/image_raw"),
                ("/drone/stereo/right/camera_info", "/drone/stereo/right/camera_info"),
            ]

        if "down" in sensors:
            self.down_pub = self.create_publisher(Image, "/drone/down_camera/image_raw", 10)
            self.gz_node.subscribe(
                gz_image_pb2.Image, "/drone/down_camera", self._down_camera_cb)
            pairs.append(("/drone/down_camera", "/drone/down_camera/image_raw"))

        if "imu" in sensors:
            self.imu_pub = self.create_publisher(Imu, "/drone/imu", 10)
            self.gz_node.subscribe(gz_imu_pb2.IMU, IMU_GZ_TOPIC, self._imu_cb)
            pairs.append((IMU_GZ_TOPIC, "/drone/imu"))

        if "lidar" in sensors:
            self.range_pub = self.create_publisher(Range, "/drone/rangefinder", 10)
            self.gz_node.subscribe(gz_laserscan_pb2.LaserScan, LIDAR_GZ_TOPIC, self._lidar_cb)
            pairs.append((LIDAR_GZ_TOPIC, "/drone/rangefinder"))

        self._gz_topics = [g for g, _ in pairs]
        for gz_topic, ros_topic in pairs:
            self.get_logger().info(f"Bridging gz '{gz_topic}' -> ros '{ros_topic}'")

    def shutdown_gz(self):
        # Stop new gz-transport callbacks from firing before we tear down
        # rclpy/the interpreter -- otherwise a callback thread can still be
        # mid-dispatch into Python after finalization starts and crash.
        self._shutting_down = True
        for topic in self._gz_topics:
            self.gz_node.unsubscribe(topic)
        time.sleep(0.2)

    def _safe_publish(self, publisher, msg):
        # gz-transport callbacks run on their own background thread; if the
        # node is mid-shutdown when one fires, the rclpy handle can already
        # be destroyed. Drop the message instead of crashing on the race.
        if self._shutting_down:
            return
        try:
            publisher.publish(msg)
        except (rclpy._rclpy_pybind11.InvalidHandle, rclpy._rclpy_pybind11.RCLError):
            pass

    def _stereo_left_cb(self, msg: gz_image_pb2.Image):
        self._publish_image(msg, self.stereo_left_pub, "stereo_left_link")

    def _stereo_right_cb(self, msg: gz_image_pb2.Image):
        self._publish_image(msg, self.stereo_right_pub, "stereo_right_link")

    def _down_camera_cb(self, msg: gz_image_pb2.Image):
        self._publish_image(msg, self.down_pub, "down_camera_link")

    def _stereo_left_info_cb(self, msg: gz_camera_info_pb2.CameraInfo):
        self._publish_camera_info(msg, self.stereo_left_info_pub, "stereo_left_link", tx=0.0)

    def _stereo_right_info_cb(self, msg: gz_camera_info_pb2.CameraInfo):
        fx = msg.intrinsics.k[0]
        tx = -fx * STEREO_BASELINE_M
        self._publish_camera_info(msg, self.stereo_right_info_pub, "stereo_right_link", tx=tx)

    def _imu_cb(self, msg: gz_imu_pb2.IMU):
        ros_imu = Imu()
        ros_imu.header.stamp.sec = msg.header.stamp.sec
        ros_imu.header.stamp.nanosec = msg.header.stamp.nsec
        ros_imu.header.frame_id = "base_link"

        ros_imu.orientation.x = msg.orientation.x
        ros_imu.orientation.y = msg.orientation.y
        ros_imu.orientation.z = msg.orientation.z
        ros_imu.orientation.w = msg.orientation.w

        ros_imu.angular_velocity.x = msg.angular_velocity.x
        ros_imu.angular_velocity.y = msg.angular_velocity.y
        ros_imu.angular_velocity.z = msg.angular_velocity.z

        ros_imu.linear_acceleration.x = msg.linear_acceleration.x
        ros_imu.linear_acceleration.y = msg.linear_acceleration.y
        ros_imu.linear_acceleration.z = msg.linear_acceleration.z

        for cov, gz_cov in [
            (ros_imu.orientation_covariance, msg.orientation_covariance.data),
            (ros_imu.angular_velocity_covariance, msg.angular_velocity_covariance.data),
            (ros_imu.linear_acceleration_covariance, msg.linear_acceleration_covariance.data),
        ]:
            if len(gz_cov) == 9:
                for i in range(9):
                    cov[i] = gz_cov[i]

        self._safe_publish(self.imu_pub, ros_imu)

    def _lidar_cb(self, msg: gz_laserscan_pb2.LaserScan):
        if not len(msg.ranges):
            return

        r = msg.ranges[0]

        ros_range = Range()
        ros_range.header.stamp.sec = msg.header.stamp.sec
        ros_range.header.stamp.nanosec = msg.header.stamp.nsec
        ros_range.header.frame_id = "lidar_sensor_link"
        ros_range.radiation_type = Range.INFRARED
        ros_range.field_of_view = LIDAR_FOV_RAD
        ros_range.min_range = msg.range_min
        ros_range.max_range = msg.range_max

        # Out-of-range readings must be reported as +/-inf per the
        # sensor_msgs/Range contract, never as a number. This matters here:
        # gz keeps emitting a stale-looking value when the target is closer
        # than the TFmini's 0.3 m minimum, and the landing controller has to
        # treat that band as "no data" rather than trusting a reading that is
        # physically meaningless. That 0.3 m floor is the commit altitude.
        if math.isnan(r) or math.isinf(r) or r > msg.range_max:
            ros_range.range = float("inf")
        elif r < msg.range_min:
            ros_range.range = float("-inf")
        else:
            ros_range.range = float(r)

        self._safe_publish(self.range_pub, ros_range)

    def _publish_camera_info(self, gz_msg: gz_camera_info_pb2.CameraInfo, publisher, frame_id: str, tx: float):
        info = CameraInfo()
        info.header.stamp.sec = gz_msg.header.stamp.sec
        info.header.stamp.nanosec = gz_msg.header.stamp.nsec
        info.header.frame_id = frame_id
        info.width = gz_msg.width
        info.height = gz_msg.height
        info.distortion_model = "plumb_bob"
        info.d = list(gz_msg.distortion.k) if gz_msg.distortion.k else [0.0] * 5
        info.k = list(gz_msg.intrinsics.k)
        info.r = list(gz_msg.rectification_matrix) if gz_msg.rectification_matrix else [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]

        p = list(gz_msg.projection.p)
        p[3] = tx
        info.p = p

        self._safe_publish(publisher, info)

    def _publish_image(self, gz_msg: gz_image_pb2.Image, publisher, frame_id: str):
        encoding, channels = GZ_PIXEL_FORMAT_MAP.get(gz_msg.pixel_format_type, ("rgb8", 3))

        expected_bytes = gz_msg.width * gz_msg.height * channels
        if len(gz_msg.data) != expected_bytes:
            self.get_logger().warn(
                f"Unexpected image payload size ({len(gz_msg.data)} != {expected_bytes}), "
                f"pixel_format_type={gz_msg.pixel_format_type}, skipping frame"
            )
            return

        ros_img = Image()
        ros_img.header.stamp.sec = gz_msg.header.stamp.sec
        ros_img.header.stamp.nanosec = gz_msg.header.stamp.nsec
        ros_img.header.frame_id = frame_id
        ros_img.height = gz_msg.height
        ros_img.width = gz_msg.width
        ros_img.encoding = encoding
        ros_img.is_bigendian = 0
        ros_img.step = gz_msg.width * channels
        # MUST be array.array('B', ...) -- this one line dominates bridge
        # throughput. rclpy type-checks a bytes/list assignment element by
        # element (~195 ms for a 2.76 MB frame, capping the camera at ~5 Hz),
        # but takes a C-level fast path for array.array (~1.2 ms, ~170x
        # faster). numpy arrays are rejected outright by the type assertion.
        ros_img.data = array.array("B", gz_msg.data)

        self._safe_publish(publisher, ros_img)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--sensors", default="stereo,down,imu,lidar",
        help="comma-separated subset to bridge: stereo,down,imu,lidar. "
             "Use 'stereo' alone for VIO and 'down,imu,lidar' for landing -- "
             "bridging all cameras at once throttles every topic.")
    args = parser.parse_args()
    sensors = tuple(s.strip() for s in args.sensors.split(",") if s.strip())

    rclpy.init()
    node = GzRosCameraBridge(sensors)
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        node.shutdown_gz()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
