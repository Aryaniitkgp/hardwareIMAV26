#!/usr/bin/env python3
"""Downward mono camera ArUco detector.

Runs the camera in its own node so a blocking VideoCapture.read() can never
stall the 20 Hz offboard setpoint stream in mission_node.

Publishes every frame's detected IDs on /aruco/ids (empty array = nothing seen).
"""

import cv2
import rclpy
from rclpy.node import Node
from std_msgs.msg import Int32MultiArray


def make_detect_fn(dictionary_name):
    """Return detect(gray) -> (corners, ids, rejected).

    OpenCV 4.7 replaced the free-function ArUco API with cv2.aruco.ArucoDetector.
    The Jetson here has 4.6.0 (legacy path), but keep both so this survives an
    OpenCV upgrade.
    """
    if not hasattr(cv2.aruco, dictionary_name):
        raise ValueError(
            f"unknown ArUco dictionary '{dictionary_name}'; "
            f"available: {sorted(n for n in dir(cv2.aruco) if n.startswith('DICT_'))}"
        )
    dict_id = getattr(cv2.aruco, dictionary_name)

    if hasattr(cv2.aruco, 'ArucoDetector'):  # OpenCV >= 4.7
        detector = cv2.aruco.ArucoDetector(
            cv2.aruco.getPredefinedDictionary(dict_id),
            cv2.aruco.DetectorParameters(),
        )
        return detector.detectMarkers

    aruco_dict = cv2.aruco.Dictionary_get(dict_id)
    params = cv2.aruco.DetectorParameters_create()
    return lambda gray: cv2.aruco.detectMarkers(gray, aruco_dict, parameters=params)


class ArucoDetectorNode(Node):

    def __init__(self):
        super().__init__('aruco_detector')

        self.declare_parameter('video_device', '/dev/video0')
        self.declare_parameter('dictionary', 'DICT_5X5_50')
        self.declare_parameter('width', 640)
        self.declare_parameter('height', 480)
        # The B910 delivers 15 fps at 640x480 on this hub in both YUYV and MJPG;
        # YUYV just avoids libjpeg's "corrupt JPEG data" spam.
        self.declare_parameter('fps', 15.0)
        self.declare_parameter('fourcc', 'YUYV')
        self.declare_parameter('flip_180', False)
        self.declare_parameter('show_window', False)

        device = self.get_parameter('video_device').value
        dictionary = self.get_parameter('dictionary').value
        width = self.get_parameter('width').value
        height = self.get_parameter('height').value
        fps = float(self.get_parameter('fps').value)
        fourcc = self.get_parameter('fourcc').value
        self.flip_180 = self.get_parameter('flip_180').value
        self.show_window = self.get_parameter('show_window').value

        self.detect = make_detect_fn(dictionary)

        # Force the V4L2 backend so the fourcc/size/fps requests actually apply.
        self.cap = cv2.VideoCapture(device, cv2.CAP_V4L2)
        if not self.cap.isOpened():
            raise RuntimeError(f'could not open camera {device}')
        self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*fourcc))
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self.cap.set(cv2.CAP_PROP_FPS, fps)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # keep latency down

        self.pub = self.create_publisher(Int32MultiArray, '/aruco/ids', 10)
        self.timer = self.create_timer(1.0 / fps, self.tick)

        self.last_reported = None
        self.read_failures = 0

        self.get_logger().info(
            f'aruco_detector up: device={device} dict={dictionary} '
            f'{int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))}x'
            f'{int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))} @ {fps} Hz'
        )

    def tick(self):
        ok, frame = self.cap.read()
        if not ok:
            self.read_failures += 1
            if self.read_failures % 30 == 1:
                self.get_logger().warn(f'camera read failed ({self.read_failures} times)')
            return
        self.read_failures = 0

        if self.flip_180:
            frame = cv2.rotate(frame, cv2.ROTATE_180)

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        corners, ids, _ = self.detect(gray)

        found = [] if ids is None else [int(i) for i in ids.flatten()]

        msg = Int32MultiArray()
        msg.data = found
        self.pub.publish(msg)

        if found and found != self.last_reported:
            self.get_logger().info(f'ArUco marker(s) detected: {found}')
        self.last_reported = found

        if self.show_window:
            if ids is not None:
                cv2.aruco.drawDetectedMarkers(frame, corners, ids)
            cv2.imshow('aruco', frame)
            cv2.waitKey(1)

    def destroy_node(self):
        if self.cap is not None:
            self.cap.release()
        if self.show_window:
            cv2.destroyAllWindows()
        super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = ArucoDetectorNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
