#!/usr/bin/env python3
"""Downward mono camera ArUco detector with pose estimation and detection stats.

Reports, for every marker seen: its ID, its 6-DoF pose in the camera frame, and
whether it is directly beneath the drone (its centre inside a configurable
radius of the image centre).

Detection reliability is the point of the stats block: it counts total frames,
frames with any marker, per-ID frame counts, and the longest unbroken detection
streak, printing a running line every `stats_period` seconds and a full summary
on shutdown. That answers "for how many frames does the drone actually see it".

Pose needs camera intrinsics. Supply a calibration YAML with `calibration_file`
(OpenCV format: camera_matrix + distortion_coefficients). Without one, the node
synthesises intrinsics from `horizontal_fov` - good enough for centring and for
relative motion, but the absolute distance will be off by however wrong the FOV
guess is. Calibrate before trusting the numbers.

Viewing the annotated feed, in order of preference over SSH:
  * MJPEG stream  - open http://<jetson>:8080/ in a browser. No ROS needed on
                    the viewing machine. Tunnel it with `ssh -L 8080:localhost:8080`
                    if the Jetson is not directly reachable.
  * ROS topic     - /aruco/image/compressed, viewable with rqt_image_view.
  * show_window   - cv2.imshow on the Jetson's own display; over SSH this needs
                    X11 forwarding and is slow.

The camera runs in its own node so a blocking VideoCapture.read() can never
stall an offboard setpoint stream elsewhere.
"""

import math
import os
import socket
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from std_msgs.msg import Int32MultiArray
from geometry_msgs.msg import PoseStamped
from sensor_msgs.msg import CompressedImage


def open_camera(device):
    """Open a V4L2 camera from a device spec.

    OpenCV builds differ in how they accept V4L2 device identifiers. Try the
    configured value first, then a numeric index fallback for path-like specs
    such as /dev/video2.
    """
    candidates = [device]

    if isinstance(device, str):
        if device.isdigit():
            candidates.append(int(device))
        else:
            tail = device.rsplit('/dev/video', 1)
            if len(tail) == 2 and tail[1].isdigit():
                candidates.append(int(tail[1]))

    last_cap = None
    for candidate in candidates:
        cap = cv2.VideoCapture(candidate, cv2.CAP_V4L2)
        last_cap = cap
        if cap.isOpened():
            return cap, candidate

    return last_cap, None


def make_detect_fn(dictionary_name):
    """Return detect(gray) -> (corners, ids, rejected).

    OpenCV 4.7 replaced the free-function ArUco API with cv2.aruco.ArucoDetector
    and 5.0 removed the old one entirely. Keep both paths so this survives
    either version.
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


def marker_object_points(marker_size):
    """Corner model matching cv2.aruco's corner order: TL, TR, BR, BL.

    Marker lies in its own z=0 plane, centred on the origin.
    """
    half = marker_size / 2.0
    return np.array([
        [-half,  half, 0.0],
        [ half,  half, 0.0],
        [ half, -half, 0.0],
        [-half, -half, 0.0],
    ], dtype=np.float32)


def load_calibration(path):
    """Read an OpenCV calibration YAML -> (camera_matrix, dist_coeffs)."""
    fs = cv2.FileStorage(path, cv2.FILE_STORAGE_READ)
    if not fs.isOpened():
        raise ValueError(f'could not open calibration file {path}')
    try:
        camera_matrix = fs.getNode('camera_matrix').mat()
        dist = fs.getNode('distortion_coefficients').mat()
    finally:
        fs.release()
    if camera_matrix is None:
        raise ValueError(
            f'{path} has no camera_matrix node (expected OpenCV calibration format)')
    if dist is None:
        dist = np.zeros((5, 1), dtype=np.float64)
    return camera_matrix.astype(np.float64), dist.astype(np.float64)


def approximate_calibration(width, height, horizontal_fov_deg):
    """Pinhole intrinsics guessed from the horizontal field of view."""
    fov = math.radians(horizontal_fov_deg)
    fx = (width / 2.0) / math.tan(fov / 2.0)
    return (
        np.array([[fx, 0.0, width / 2.0],
                  [0.0, fx, height / 2.0],
                  [0.0, 0.0, 1.0]], dtype=np.float64),
        np.zeros((5, 1), dtype=np.float64),
    )


class MjpegServer:
    """Serves the latest annotated frame as multipart MJPEG over HTTP.

    Deliberately dependency-free (no web_video_server on this machine) and
    single-purpose: it holds one JPEG, and every connected client gets whatever
    the newest one is. Slow clients drop frames instead of building a backlog.
    """

    def __init__(self, port, logger):
        self.logger = logger
        self._frame = None
        self._lock = threading.Condition()
        self._seq = 0

        server = self  # closed over by the handler below

        class Handler(BaseHTTPRequestHandler):
            protocol_version = 'HTTP/1.0'

            def log_message(self, *_args):
                pass  # keep the ROS log readable

            def do_GET(self):
                if self.path in ('/', '/index.html'):
                    self.send_page()
                elif self.path.startswith('/stream'):
                    self.send_stream()
                else:
                    self.send_error(404)

            def send_page(self):
                body = (
                    b'<!doctype html><title>aruco</title>'
                    b'<body style="margin:0;background:#111;text-align:center">'
                    b'<img src="/stream" style="max-width:100%;height:auto">'
                    b'</body>'
                )
                self.send_response(200)
                self.send_header('Content-Type', 'text/html')
                self.send_header('Content-Length', str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def send_stream(self):
                self.send_response(200)
                self.send_header('Age', '0')
                self.send_header('Cache-Control', 'no-cache, private')
                self.send_header('Pragma', 'no-cache')
                self.send_header(
                    'Content-Type', 'multipart/x-mixed-replace; boundary=FRAME')
                self.end_headers()
                last = -1
                try:
                    while True:
                        with server._lock:
                            # Wait for a frame newer than the one we just sent.
                            while server._frame is None or server._seq == last:
                                if not server._lock.wait(timeout=5.0):
                                    if server._frame is None:
                                        continue
                                    break
                            frame, last = server._frame, server._seq
                        self.wfile.write(b'--FRAME\r\n')
                        self.send_header('Content-Type', 'image/jpeg')
                        self.send_header('Content-Length', str(len(frame)))
                        self.end_headers()
                        self.wfile.write(frame)
                        self.wfile.write(b'\r\n')
                except (BrokenPipeError, ConnectionResetError):
                    pass  # client closed the tab; normal

        self.httpd = ThreadingHTTPServer(('0.0.0.0', port), Handler)
        self.httpd.daemon_threads = True
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self.thread.start()

        host = socket.gethostname()
        logger.info(f'MJPEG stream on http://{host}:{port}/ (and http://<jetson-ip>:{port}/)')

    def publish(self, jpeg_bytes):
        with self._lock:
            self._frame = jpeg_bytes
            self._seq += 1
            self._lock.notify_all()

    def shutdown(self):
        self.httpd.shutdown()
        self.httpd.server_close()


class ArucoPoseNode(Node):

    def __init__(self):
        super().__init__('aruco_pose_node')

        # USB enumeration reorders /dev/videoN between boots - the ZED and the mono
        # cam have traded places already. by-id is tied to the device identity, so
        # it always names the mono cam no matter what order they enumerate in.
        self.declare_parameter(
            'video_device', '/dev/v4l/by-id/usb-046d_0823_1469ADD0-video-index0')
        self.declare_parameter('dictionary', 'DICT_5X5_50')
        self.declare_parameter('width', 640)
        self.declare_parameter('height', 480)
        self.declare_parameter('fps', 30.0)
        self.declare_parameter('fourcc', 'YUYV')
        self.declare_parameter('flip_180', False)
        self.declare_parameter('show_window', False)
        self.declare_parameter('marker_size', 0.15)        # m, marker's black square edge
        self.declare_parameter('calibration_file', '')     # OpenCV YAML; empty -> FOV guess
        self.declare_parameter('horizontal_fov', 70.0)     # deg, used only without calibration
        self.declare_parameter('beneath_radius', 0.15)     # fraction of image width
        self.declare_parameter('stats_period', 5.0)        # s between running stats lines
        self.declare_parameter('stream_port', 8080)        # MJPEG HTTP port; 0 disables
        self.declare_parameter('publish_image', True)      # /aruco/image/compressed
        self.declare_parameter('jpeg_quality', 80)         # for both stream and topic

        device = self.get_parameter('video_device').value
        dictionary = self.get_parameter('dictionary').value
        self.width = int(self.get_parameter('width').value)
        self.height = int(self.get_parameter('height').value)
        self.fps = float(self.get_parameter('fps').value)
        self.fourcc = self.get_parameter('fourcc').value
        self.flip_180 = self.get_parameter('flip_180').value
        self.show_window = self.get_parameter('show_window').value
        self.marker_size = float(self.get_parameter('marker_size').value)
        calibration_file = self.get_parameter('calibration_file').value
        self.horizontal_fov = float(self.get_parameter('horizontal_fov').value)
        self.beneath_radius = float(self.get_parameter('beneath_radius').value)
        self.stats_period = float(self.get_parameter('stats_period').value)
        self.stream_port = int(self.get_parameter('stream_port').value)
        self.publish_image = bool(self.get_parameter('publish_image').value)
        self.jpeg_quality = int(self.get_parameter('jpeg_quality').value)

        self.detect = make_detect_fn(dictionary)
        self.object_points = marker_object_points(self.marker_size)
        self.device = device
        self.opened_device = None
        self.last_open_warn = None

        if calibration_file:
            expanded = os.path.expanduser(calibration_file)
            self.camera_matrix, self.dist_coeffs = load_calibration(expanded)
            self.calibrated = True
            self.get_logger().info(f'intrinsics from {expanded}')
        else:
            self.camera_matrix, self.dist_coeffs = approximate_calibration(
                self.width, self.height, self.horizontal_fov)
            self.calibrated = False
            self.get_logger().warn(
                f'no calibration_file given - intrinsics guessed from a '
                f'{self.horizontal_fov:.0f} deg horizontal FOV. Marker bearing and '
                f'centring are usable; absolute range is only as good as that guess.')

        self.ids_pub = self.create_publisher(Int32MultiArray, '/aruco/ids', 10)
        self.pose_pub = self.create_publisher(PoseStamped, '/aruco/pose', 10)
        self.image_pub = (
            self.create_publisher(CompressedImage, '/aruco/image/compressed', 1)
            if self.publish_image else None)

        self.stream = None
        if self.stream_port > 0:
            try:
                self.stream = MjpegServer(self.stream_port, self.get_logger())
            except OSError as exc:
                # A busy port must not take the detector down mid-flight.
                self.get_logger().error(
                    f'could not start MJPEG stream on port {self.stream_port}: {exc}. '
                    f'Continuing without it.')

        # ---- detection statistics ----
        self.frames_total = 0
        self.frames_with_marker = 0
        self.frames_beneath = 0
        self.per_id_frames = {}
        self.current_streak = 0
        self.longest_streak = 0
        self.last_stats = self.now()
        self.last_reported = None

        self.cap = None
        self.read_failures = 0
        self.try_open_camera(force_log=True)

        if self.cap is not None and self.cap.isOpened():
            self.get_logger().info(
                f'aruco_pose_node up: device={device} dict={dictionary} '
                f'marker={self.marker_size * 100:.1f} cm '
                f'{int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))}x'
                f'{int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))} @ {self.fps} Hz'
            )
        else:
            self.get_logger().warn(
                f'aruco_pose_node up: camera unavailable at startup, waiting for {device}')

        self.timer = self.create_timer(1.0 / self.fps, self.tick)

    # ---------- helpers ----------

    def now(self):
        return self.get_clock().now().nanoseconds / 1e9

    def try_open_camera(self, force_log=False):
        if self.cap is not None and self.cap.isOpened():
            return True

        # Force the V4L2 backend so the fourcc/size/fps requests actually apply.
        cap, opened_device = open_camera(self.device)
        if cap is None or not cap.isOpened():
            if force_log or self.last_open_warn != self.device:
                self.get_logger().warn(
                    f'could not open camera {self.device} - retrying in the background')
                self.last_open_warn = self.device
            self.cap = None
            self.opened_device = None
            return False

        self.cap = cap
        self.opened_device = opened_device
        self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*self.fourcc))
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        self.cap.set(cv2.CAP_PROP_FPS, self.fps)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # keep latency down
        self.get_logger().info(
            f'camera opened: device={opened_device if opened_device is not None else self.device}')
        return True

    def estimate_pose(self, corner_set):
        """solvePnP for one marker -> (rvec, tvec), or None if it fails.

        cv2.aruco.estimatePoseSingleMarkers was removed in OpenCV 5, so go
        through solvePnP directly with the marker's own corner model. IPPE_SQUARE
        is the planar-square solver that call used internally.
        """
        image_points = corner_set.reshape(-1, 2).astype(np.float32)
        ok, rvec, tvec = cv2.solvePnP(
            self.object_points, image_points,
            self.camera_matrix, self.dist_coeffs,
            flags=cv2.SOLVEPNP_IPPE_SQUARE,
        )
        if not ok:
            return None
        # Flatten to (3,) so tvec[i] is a scalar: NumPy 2 refuses float() on the
        # (1,) slices a raw (3,1) solvePnP result would hand back.
        return rvec, tvec.reshape(3)

    def publish_pose(self, marker_id, rvec, tvec):
        """Pose in the camera optical frame: +x right, +y down, +z out of the lens."""
        msg = PoseStamped()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = f'camera_optical:{marker_id}'
        msg.pose.position.x = float(tvec[0])
        msg.pose.position.y = float(tvec[1])
        msg.pose.position.z = float(tvec[2])

        rot, _ = cv2.Rodrigues(rvec)
        qw = math.sqrt(max(0.0, 1.0 + rot[0, 0] + rot[1, 1] + rot[2, 2])) / 2.0
        if qw > 1e-6:
            qx = (rot[2, 1] - rot[1, 2]) / (4.0 * qw)
            qy = (rot[0, 2] - rot[2, 0]) / (4.0 * qw)
            qz = (rot[1, 0] - rot[0, 1]) / (4.0 * qw)
        else:
            # Degenerate near 180 deg; fall back to the largest diagonal term.
            qx = math.sqrt(max(0.0, 1.0 + rot[0, 0] - rot[1, 1] - rot[2, 2])) / 2.0
            qy = math.sqrt(max(0.0, 1.0 - rot[0, 0] + rot[1, 1] - rot[2, 2])) / 2.0
            qz = math.sqrt(max(0.0, 1.0 - rot[0, 0] - rot[1, 1] + rot[2, 2])) / 2.0
        msg.pose.orientation.x = float(qx)
        msg.pose.orientation.y = float(qy)
        msg.pose.orientation.z = float(qz)
        msg.pose.orientation.w = float(qw)
        self.pose_pub.publish(msg)

    def report_stats(self, force=False):
        if not force and self.now() - self.last_stats < self.stats_period:
            return
        self.last_stats = self.now()
        if self.frames_total == 0:
            return
        rate = 100.0 * self.frames_with_marker / self.frames_total
        beneath = 100.0 * self.frames_beneath / self.frames_total
        per_id = ', '.join(
            f'ID {i}: {n} ({100.0 * n / self.frames_total:.0f}%)'
            for i, n in sorted(self.per_id_frames.items()))
        self.get_logger().info(
            f'detections: {self.frames_with_marker}/{self.frames_total} frames '
            f'({rate:.1f}%), beneath {self.frames_beneath} ({beneath:.1f}%), '
            f'longest streak {self.longest_streak} frames'
            + (f' | {per_id}' if per_id else ''))

    # ---------- main loop ----------

    def tick(self):
        if self.cap is None or not self.cap.isOpened():
            self.try_open_camera()
            return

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

        self.frames_total += 1
        found = [] if ids is None else [int(i) for i in ids.flatten()]

        msg = Int32MultiArray()
        msg.data = found
        self.ids_pub.publish(msg)

        if found:
            self.frames_with_marker += 1
            self.current_streak += 1
            self.longest_streak = max(self.longest_streak, self.current_streak)
        else:
            self.current_streak = 0

        h, w = gray.shape[:2]
        centre = (w / 2.0, h / 2.0)
        beneath_px = self.beneath_radius * w
        any_beneath = False
        overlay = []   # (cx, cy, label) per marker, for the annotated frame

        for idx, marker_id in enumerate(found):
            self.per_id_frames[marker_id] = self.per_id_frames.get(marker_id, 0) + 1

            pts = corners[idx].reshape(-1, 2)
            cx, cy = float(pts[:, 0].mean()), float(pts[:, 1].mean())
            offset_px = math.hypot(cx - centre[0], cy - centre[1])
            is_beneath = offset_px <= beneath_px
            any_beneath = any_beneath or is_beneath

            pose = self.estimate_pose(corners[idx])
            if pose is None:
                overlay.append((cx, cy, f'ID {marker_id}  (pose failed)'))
                continue
            rvec, tvec = pose
            self.publish_pose(marker_id, rvec, tvec)
            overlay.append((
                cx, cy,
                f'ID {marker_id}  z={float(tvec[2]):.2f}m  '
                f'{"BENEATH" if is_beneath else "off-centre"}'))

            if found != self.last_reported:
                x, y, z = (float(tvec[0]), float(tvec[1]), float(tvec[2]))
                self.get_logger().info(
                    f'ArUco ID {marker_id}: pos=({x:+.3f}, {y:+.3f}, {z:+.3f}) m  '
                    f'range={math.sqrt(x * x + y * y + z * z):.3f} m  '
                    f'offset={offset_px:.0f}px  '
                    f'{"DIRECTLY BENEATH" if is_beneath else "off-centre"}'
                    + ('' if self.calibrated else '  [uncalibrated - range approximate]'))

        if any_beneath:
            self.frames_beneath += 1
        self.last_reported = found

        self.report_stats()

        self.emit_annotated(frame, corners, ids, centre, beneath_px, overlay)

    def annotate(self, frame, corners, ids, centre, beneath_px, overlay):
        """Draw markers, the beneath-radius circle, and per-marker labels."""
        if ids is not None:
            cv2.aruco.drawDetectedMarkers(frame, corners, ids)
        cv2.circle(frame, (int(centre[0]), int(centre[1])), int(beneath_px), (0, 255, 0), 1)
        cv2.drawMarker(frame, (int(centre[0]), int(centre[1])), (0, 255, 0),
                       cv2.MARKER_CROSS, 14, 1)

        for cx, cy, label in overlay:
            # Dark outline first so the text stays readable over any background.
            for colour, thickness in (((0, 0, 0), 3), ((0, 255, 255), 1)):
                cv2.putText(frame, label, (int(cx) - 60, int(cy) - 14),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, colour, thickness, cv2.LINE_AA)

        rate = (100.0 * self.frames_with_marker / self.frames_total) if self.frames_total else 0.0
        hud = (f'{self.frames_with_marker}/{self.frames_total} frames ({rate:.0f}%)  '
               f'streak {self.current_streak}  best {self.longest_streak}')
        if not self.calibrated:
            hud += '  [uncalibrated]'
        for colour, thickness in (((0, 0, 0), 3), ((255, 255, 255), 1)):
            cv2.putText(frame, hud, (8, frame.shape[0] - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, colour, thickness, cv2.LINE_AA)
        return frame

    def emit_annotated(self, frame, corners, ids, centre, beneath_px, overlay):
        """Render the overlay once and fan it out to every enabled sink."""
        if not (self.show_window or self.stream is not None or self.image_pub is not None):
            return

        annotated = self.annotate(frame, corners, ids, centre, beneath_px, overlay)

        if self.stream is not None or self.image_pub is not None:
            ok, buf = cv2.imencode(
                '.jpg', annotated, [int(cv2.IMWRITE_JPEG_QUALITY), self.jpeg_quality])
            if ok:
                payload = buf.tobytes()
                if self.stream is not None:
                    self.stream.publish(payload)
                if self.image_pub is not None:
                    msg = CompressedImage()
                    msg.header.stamp = self.get_clock().now().to_msg()
                    msg.header.frame_id = 'camera_optical'
                    msg.format = 'jpeg'
                    msg.data = payload
                    self.image_pub.publish(msg)

        if self.show_window:
            cv2.imshow('aruco_pose', annotated)
            cv2.waitKey(1)

    def destroy_node(self):
        self.report_stats(force=True)
        if self.frames_total:
            self.get_logger().info(
                f'FINAL: {self.frames_with_marker}/{self.frames_total} frames with a marker, '
                f'{self.frames_beneath} directly beneath, '
                f'longest streak {self.longest_streak} frames.')
        if self.stream is not None:
            self.stream.shutdown()
        if self.cap is not None:
            self.cap.release()
        if self.show_window:
            cv2.destroyAllWindows()
        super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = ArucoPoseNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
