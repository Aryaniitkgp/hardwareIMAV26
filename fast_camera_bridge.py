#!/usr/bin/env python3
"""
Fast Gazebo Harmonic -> ROS 2 camera bridge.

Exists because the apt ros_gz_bridge / ros_gz_image for Humble are built
against Ignition Fortress (ignition-msgs8 / transport11) while this sim runs
Gazebo Harmonic (gz-msgs10 / transport13). The wire formats are incompatible
("Unknown message type [8]"), so the C++ bridge cannot be used as-is.

Differences from universal_camera_bridge.py, all of which cost frames:
  * no cv2.resize      - the SDF already renders the size we want
  * no cv_bridge       - build sensor_msgs/Image directly
  * no pixel copy      - the protobuf payload is already a packed row-major
                         buffer, so it goes straight into array.array('B'), the only
                         fast path in rclpy's Image.data setter
  * sim-time stamps taken from the Gazebo header, not wall clock, so the
    stereo pair carries IDENTICAL timestamps (ORB-SLAM will not match a pair
    whose stamps differ)
  * only real image topics are bridged - the old discovery matched
    ".../camera_imu/imu" on the substring "camera" and decoded an IMU message
    as an Image
"""
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy, DurabilityPolicy
from sensor_msgs.msg import Image, CameraInfo
from nav_msgs.msg import Odometry
from gz.transport13 import Node as GzNode
from gz.msgs10.image_pb2 import Image as GzImage, PixelFormatType
from gz.msgs10.camera_info_pb2 import CameraInfo as GzCameraInfo
from gz.msgs10.odometry_pb2 import Odometry as GzOdometry
import array

PIXEL_FORMAT = {
    PixelFormatType.L_INT8:    ('mono8',  1),
    PixelFormatType.L_INT16:   ('mono16', 2),
    PixelFormatType.RGB_INT8:  ('rgb8',   3),
    PixelFormatType.RGBA_INT8: ('rgba8',  4),
    PixelFormatType.BGRA_INT8: ('bgra8',  4),
    PixelFormatType.BGR_INT8:  ('bgr8',   3),
}

# gz topic -> (ros image topic, frame_id).  Explicit beats discovery: it keeps
# non-image topics out and gives ORB-SLAM stable frame names.
CAMERAS = {
    '/drone/stereo/left/image':  ('/drone/camera/left/image_raw',  'stereo_left_link'),
    '/drone/stereo/right/image': ('/drone/camera/right/image_raw', 'stereo_right_link'),
    '/drone/down_camera':        ('/drone/camera/down/image_raw',  'down_camera_link'),
}
CAMERA_INFO = {
    '/drone/stereo/left/camera_info':  ('/drone/camera/left/camera_info',  'stereo_left_link'),
    '/drone/stereo/right/camera_info': ('/drone/camera/right/camera_info', 'stereo_right_link'),
    '/drone/camera_info':              ('/drone/camera/down/camera_info',  'down_camera_link'),
}

# Simulator ground truth, straight from the model's OdometryPublisher plugin.
# This airframe has no GNSS and dead-reckons on optical flow, so its own
# estimate drifts metres over a flight; anything that wants to SCORE that
# drift needs a reference that does not drift.  Gazebo publishes ENU/FLU
# already, so this path performs no NED conversion -- the single NED->ENU
# boundary in aruco_world_pose_node.py stays the only one.
# Output of the simulator only; never route it back into control.
ODOMETRY = {
    '/model/x500_dual_cam_0/odometry': ('/drone/ground_truth/odom', 'gz_world'),
}


class FastCameraBridge(Node):
    def __init__(self):
        super().__init__('fast_camera_bridge')
        self.gz = GzNode()

        # SENSOR_DATA-style QoS. NOTE: `ros2 topic hz` in Humble always
        # subscribes RELIABLE and so reports NOTHING against this publisher.
        # Measure with a BEST_EFFORT subscriber instead.
        qos = QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT,
                         history=HistoryPolicy.KEEP_LAST, depth=1)
        info_qos = QoSProfile(reliability=ReliabilityPolicy.RELIABLE,
                              durability=DurabilityPolicy.TRANSIENT_LOCAL,
                              history=HistoryPolicy.KEEP_LAST, depth=1)

        self.img_pubs, self.frames = {}, {}
        for gz_topic, (ros_topic, frame) in CAMERAS.items():
            self.img_pubs[gz_topic] = (self.create_publisher(Image, ros_topic, qos), frame)
            self.frames[gz_topic] = 0
            self.gz.subscribe(GzImage, gz_topic,
                              (lambda m, t=gz_topic: self._on_image(m, t)))
            self.get_logger().info(f'image  {gz_topic} -> {ros_topic}')

        self.info_pubs = {}
        for gz_topic, (ros_topic, frame) in CAMERA_INFO.items():
            self.info_pubs[gz_topic] = (self.create_publisher(CameraInfo, ros_topic, info_qos), frame)
            self.gz.subscribe(GzCameraInfo, gz_topic,
                              (lambda m, t=gz_topic: self._on_info(m, t)))
            self.get_logger().info(f'info   {gz_topic} -> {ros_topic}')

        # Ground truth is low-rate and must not be dropped, but it is still a
        # live stream: RELIABLE + KEEP_LAST(depth 10) rather than the images'
        # BEST_EFFORT, so a momentarily busy subscriber does not lose samples.
        odom_qos = QoSProfile(reliability=ReliabilityPolicy.RELIABLE,
                              history=HistoryPolicy.KEEP_LAST, depth=10)
        self.odom_pubs = {}
        for gz_topic, (ros_topic, frame) in ODOMETRY.items():
            self.odom_pubs[gz_topic] = (
                self.create_publisher(Odometry, ros_topic, odom_qos), frame)
            self.gz.subscribe(GzOdometry, gz_topic,
                              (lambda m, t=gz_topic: self._on_odom(m, t)))
            self.get_logger().info(f'odom   {gz_topic} -> {ros_topic}')

    def _on_odom(self, gz_odom, gz_topic):
        pub, frame = self.odom_pubs[gz_topic]
        msg = Odometry()
        # Gazebo sim time, same epoch as the image stamps, so the consumer can
        # pair truth with a frame using the clock offset it already estimates.
        msg.header.stamp.sec = gz_odom.header.stamp.sec
        msg.header.stamp.nanosec = gz_odom.header.stamp.nsec
        msg.header.frame_id = frame
        msg.child_frame_id = 'base_link'
        p, q = gz_odom.pose.position, gz_odom.pose.orientation
        msg.pose.pose.position.x = p.x
        msg.pose.pose.position.y = p.y
        msg.pose.pose.position.z = p.z
        msg.pose.pose.orientation.x = q.x
        msg.pose.pose.orientation.y = q.y
        msg.pose.pose.orientation.z = q.z
        msg.pose.pose.orientation.w = q.w
        tl, ta = gz_odom.twist.linear, gz_odom.twist.angular
        msg.twist.twist.linear.x, msg.twist.twist.linear.y, msg.twist.twist.linear.z = tl.x, tl.y, tl.z
        msg.twist.twist.angular.x, msg.twist.twist.angular.y, msg.twist.twist.angular.z = ta.x, ta.y, ta.z
        pub.publish(msg)

    def _on_image(self, gz_img, gz_topic):
        pub, frame = self.img_pubs[gz_topic]
        encoding, bpp = PIXEL_FORMAT.get(gz_img.pixel_format_type, ('rgb8', 3))

        msg = Image()
        # Gazebo sim time -> both stereo frames share one stamp.
        msg.header.stamp.sec = gz_img.header.stamp.sec
        msg.header.stamp.nanosec = gz_img.header.stamp.nsec
        msg.header.frame_id = frame
        msg.height, msg.width = gz_img.height, gz_img.width
        msg.encoding = encoding
        msg.is_bigendian = 0
        msg.step = gz_img.width * bpp
        # MUST be array.array('B'). Humble's generated Image.data setter takes
        # an early return ONLY for array.array with typecode 'B'; every other
        # type (bytes, list, AND numpy arrays) falls into the __debug__ branch
        # that runs two full Python-level all() scans over ~900k elements before
        # copying anyway. That validation is what capped the cv_bridge version
        # at ~12 Hz. array.array('B', <bytes>) is a C-level memcpy.
        msg.data = array.array('B', gz_img.data)
        pub.publish(msg)
        self.frames[gz_topic] += 1

    def _on_info(self, gz_info, gz_topic):
        pub, frame = self.info_pubs[gz_topic]
        msg = CameraInfo()
        msg.header.stamp.sec = gz_info.header.stamp.sec
        msg.header.stamp.nanosec = gz_info.header.stamp.nsec
        msg.header.frame_id = frame
        msg.height, msg.width = gz_info.height, gz_info.width
        msg.distortion_model = 'plumb_bob'
        msg.d = list(gz_info.distortion.k) if gz_info.distortion.k else [0.0] * 5
        msg.k = list(gz_info.intrinsics.k)
        msg.r = list(gz_info.rectification_matrix)
        msg.p = list(gz_info.projection.p)
        pub.publish(msg)


def main():
    rclpy.init()
    node = FastCameraBridge()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
