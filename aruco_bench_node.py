#!/usr/bin/env python3
"""Handheld ArUco bench test: does the downward camera actually see the marker?

Built for walking the drone up to hover height by hand and finding out, on the
ground, whether detection works at all - instead of discovering mid-flight that
900 frames went by with nothing found.

Runs standalone. The FCU is optional: if the uXRCE-DDS agent is up, height comes
from the EKF; if not, the marker's own solvePnP range is used instead, so the log
is useful with nothing but a camera and a tape measure.

Every detection is written to a CSV - height, ID, full pose, and how long each
sighting lasted. On exit it prints a per-ID summary with the height band each
marker was detected across, which is the number you actually want: "ID 7 was
seen from 0.42 m to 1.83 m".

It never publishes setpoints or commands, so it cannot move the drone.
"""

import csv
import math
import os
from datetime import datetime

import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, QoSReliabilityPolicy, QoSDurabilityPolicy, QoSHistoryPolicy

from geometry_msgs.msg import PoseStamped
from std_msgs.msg import Int32MultiArray

from lend.aruco_pose_node import (
    MjpegServer,
    approximate_calibration,
    load_calibration,
    make_detect_fn,
    marker_object_points,
    open_camera,
)

try:
    from px4_msgs.msg import VehicleLocalPosition
    HAVE_PX4 = True
except ImportError:  # camera-only machine
    HAVE_PX4 = False


class ArucoBenchNode(Node):

    CSV_COLUMNS = [
        't',                # s since start
        'frame',            # frame index
        'marker_id',
        'height_src',       # 'ekf', 'rangefinder' or 'marker_range'
        'height',           # m - best available height estimate
        'ekf_alt',          # m above where the node started (blank without FCU)
        'dist_bottom',      # m, rangefinder terrain estimate (blank when not fused)
        'marker_x', 'marker_y', 'marker_z',   # pose in camera optical frame, m
        'marker_range',     # straight-line distance to the marker, m
        'yaw_deg',          # marker rotation about the camera's optical axis
        'offset_px',        # how far off image centre
        'beneath',          # 1 if inside beneath_radius
        'corner_px',        # marker's apparent size, px (detection-margin proxy)
    ]

    def __init__(self):
        super().__init__('aruco_bench_node')

        self.declare_parameter(
            'video_device', '/dev/v4l/by-id/usb-046d_0823_1469ADD0-video-index0')
        self.declare_parameter('dictionary', 'DICT_5X5_50')
        self.declare_parameter('try_all_dictionaries', False)  # diagnose a wrong dict
        self.declare_parameter('width', 640)
        self.declare_parameter('height', 480)
        self.declare_parameter('fps', 30.0)
        self.declare_parameter('fourcc', 'YUYV')
        self.declare_parameter('flip_180', False)
        self.declare_parameter('marker_size', 0.30)
        self.declare_parameter('calibration_file', '')
        self.declare_parameter('horizontal_fov', 70.0)
        self.declare_parameter('beneath_radius', 0.15)
        self.declare_parameter('stream_port', 8080)
        self.declare_parameter('jpeg_quality', 80)
        self.declare_parameter('log_csv', True)
        self.declare_parameter('log_dir', '/home/ark-jetson-orin/Downloads/cam/lend/logs')
        self.declare_parameter('report_period', 3.0)
        self.declare_parameter('show_rejected', True)   # draw undecoded candidates
        self.declare_parameter('local_position_topic', '/fmu/out/vehicle_local_position_v1')

        self.device = self.get_parameter('video_device').value
        dictionary = self.get_parameter('dictionary').value
        self.try_all = bool(self.get_parameter('try_all_dictionaries').value)
        self.width = int(self.get_parameter('width').value)
        self.height = int(self.get_parameter('height').value)
        self.fps = float(self.get_parameter('fps').value)
        self.fourcc = self.get_parameter('fourcc').value
        self.flip_180 = self.get_parameter('flip_180').value
        self.marker_size = float(self.get_parameter('marker_size').value)
        calibration_file = self.get_parameter('calibration_file').value
        self.horizontal_fov = float(self.get_parameter('horizontal_fov').value)
        self.beneath_radius = float(self.get_parameter('beneath_radius').value)
        self.stream_port = int(self.get_parameter('stream_port').value)
        self.jpeg_quality = int(self.get_parameter('jpeg_quality').value)
        self.log_csv = bool(self.get_parameter('log_csv').value)
        self.log_dir = os.path.expanduser(str(self.get_parameter('log_dir').value))
        self.report_period = float(self.get_parameter('report_period').value)
        self.show_rejected = bool(self.get_parameter('show_rejected').value)
        position_topic = self.get_parameter('local_position_topic').value

        # Detector(s). try_all_dictionaries is the answer to "is my dictionary
        # wrong?" - it runs every 4x4/5x5/6x7 dict and says which one hits.
        self.primary_dict = dictionary
        if self.try_all:
            names = [n for n in dir(cv2.aruco)
                     if n.startswith('DICT_') and 'ARUCO_ORIGINAL' not in n]
            self.detectors = [(n, make_detect_fn(n)) for n in sorted(names)]
            self.get_logger().warn(
                f'try_all_dictionaries: scanning {len(self.detectors)} dictionaries. '
                f'Slower, but it will tell you which one your markers belong to.')
        else:
            self.detectors = [(dictionary, make_detect_fn(dictionary))]

        self.object_points = marker_object_points(self.marker_size)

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
                f'no calibration_file - intrinsics guessed from a {self.horizontal_fov:.0f} deg '
                f'FOV. Detection yes/no is unaffected; reported range is approximate.')

        self.ids_pub = self.create_publisher(Int32MultiArray, '/aruco/ids', 10)
        self.pose_pub = self.create_publisher(PoseStamped, '/aruco/pose', 10)

        # Optional FCU height.
        self.local_pos = None
        self.start_z = None
        if HAVE_PX4:
            px4_qos = QoSProfile(
                reliability=QoSReliabilityPolicy.BEST_EFFORT,
                durability=QoSDurabilityPolicy.TRANSIENT_LOCAL,
                history=QoSHistoryPolicy.KEEP_LAST,
                depth=1,
            )
            self.create_subscription(
                VehicleLocalPosition, position_topic, self.on_local_position, px4_qos)

        self.stream = None
        if self.stream_port > 0:
            try:
                self.stream = MjpegServer(self.stream_port, self.get_logger())
            except OSError as exc:
                self.get_logger().error(f'no MJPEG stream: {exc}. Continuing.')

        # ---- stats ----
        self.frames_total = 0
        self.frames_with_marker = 0
        self.current_streak = 0
        self.longest_streak = 0
        self.per_id = {}        # id -> dict of counts / height band / streaks
        self.dict_hits = {}     # dictionary name -> frames it matched
        self.started = self.now()
        self.last_report = self.now()
        self.fcu_warned = False

        self.csv_file = None
        self.csv_writer = None
        self.csv_path = None
        self.open_csv()

        self.cap = None
        self.read_failures = 0
        self.last_open_warn = None
        self.try_open_camera(force_log=True)

        self.get_logger().info(
            f'aruco_bench_node up: dict={self.primary_dict} '
            f'marker={self.marker_size * 100:.0f} cm. '
            f'Lift the drone slowly and watch the height band.')

        self.create_timer(1.0 / self.fps, self.tick)

    # ---------- helpers ----------

    def now(self):
        return self.get_clock().now().nanoseconds / 1e9

    def on_local_position(self, msg):
        self.local_pos = msg
        if self.start_z is None:
            self.start_z = msg.z

    def try_open_camera(self, force_log=False):
        if self.cap is not None and self.cap.isOpened():
            return True
        cap, opened = open_camera(self.device)
        if cap is None or not cap.isOpened():
            if force_log or self.last_open_warn != self.device:
                self.get_logger().warn(f'could not open camera {self.device} - retrying')
                self.last_open_warn = self.device
            self.cap = None
            return False
        self.cap = cap
        self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*self.fourcc))
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        self.cap.set(cv2.CAP_PROP_FPS, self.fps)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self.get_logger().info(f'camera opened: {opened if opened is not None else self.device}')
        return True

    def heights(self):
        """(best_height, source, ekf_alt, dist_bottom) - all may be None."""
        ekf = rng = None
        if self.local_pos is not None:
            if self.start_z is not None:
                ekf = self.start_z - self.local_pos.z
            if self.local_pos.dist_bottom_valid:
                rng = float(self.local_pos.dist_bottom)
        if rng is not None:
            return rng, 'rangefinder', ekf, rng
        if ekf is not None:
            return ekf, 'ekf', ekf, None
        return None, 'marker_range', None, None

    def estimate_pose(self, corner_set):
        image_points = corner_set.reshape(-1, 2).astype(np.float32)
        ok, rvec, tvec = cv2.solvePnP(
            self.object_points, image_points, self.camera_matrix, self.dist_coeffs,
            flags=cv2.SOLVEPNP_IPPE_SQUARE)
        if not ok:
            return None
        return rvec, tvec.reshape(3)

    # ---------- CSV ----------

    def open_csv(self):
        if not self.log_csv:
            return
        try:
            os.makedirs(self.log_dir, exist_ok=True)
            stamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            self.csv_path = os.path.join(self.log_dir, f'bench_{stamp}.csv')
            self.csv_file = open(self.csv_path, 'w', newline='')
            self.csv_writer = csv.writer(self.csv_file)
            self.csv_writer.writerow(self.CSV_COLUMNS)
            self.get_logger().info(f'logging detections to {self.csv_path}')
        except OSError as exc:
            self.get_logger().error(f'could not open log: {exc}. Continuing without it.')
            self.csv_file = self.csv_writer = None

    def close_csv(self):
        if self.csv_file is None:
            return
        try:
            self.csv_file.close()
            self.get_logger().info(f'detection log written: {self.csv_path}')
        finally:
            self.csv_file = self.csv_writer = None

    # ---------- reporting ----------

    def note_detection(self, marker_id, height):
        rec = self.per_id.setdefault(marker_id, {
            'frames': 0, 'min_h': None, 'max_h': None,
            'streak': 0, 'best_streak': 0, 'first_t': None, 'last_t': None,
        })
        rec['frames'] += 1
        rec['last_t'] = self.now() - self.started
        if rec['first_t'] is None:
            rec['first_t'] = rec['last_t']
        if height is not None:
            rec['min_h'] = height if rec['min_h'] is None else min(rec['min_h'], height)
            rec['max_h'] = height if rec['max_h'] is None else max(rec['max_h'], height)

    def report(self, force=False):
        if not force and self.now() - self.last_report < self.report_period:
            return
        self.last_report = self.now()
        if self.frames_total == 0:
            return
        rate = 100.0 * self.frames_with_marker / self.frames_total
        height, src, _, _ = self.heights()
        h = f'{height:.2f} m ({src})' if height is not None else 'unknown'
        self.get_logger().info(
            f'{self.frames_with_marker}/{self.frames_total} frames ({rate:.1f}%)  '
            f'height={h}  streak={self.current_streak} best={self.longest_streak}')

    def final_summary(self):
        elapsed = self.now() - self.started
        self.get_logger().info('=' * 64)
        if self.frames_total == 0:
            self.get_logger().error('No frames captured - the camera never opened.')
            return
        rate = 100.0 * self.frames_with_marker / self.frames_total
        self.get_logger().info(
            f'RESULT: {self.frames_with_marker}/{self.frames_total} frames with a marker '
            f'({rate:.1f}%) over {elapsed:.0f} s')

        if not self.per_id:
            self.get_logger().error(
                f'NO MARKERS DETECTED in {self.frames_total} frames. '
                f'Dictionary was {self.primary_dict}. Re-run with '
                f'try_all_dictionaries:=true to find the right one, and check the '
                f'marker is in frame on the video stream.')
        else:
            for marker_id, r in sorted(self.per_id.items()):
                band = ('height unknown (no FCU, no pose)'
                        if r['min_h'] is None else
                        f"{r['min_h']:.2f} m to {r['max_h']:.2f} m")
                self.get_logger().info(
                    f"  ID {marker_id}: {r['frames']} frames, detected from {band}, "
                    f"longest streak {r['best_streak']} frames "
                    f"({r['best_streak'] / self.fps:.1f} s), "
                    f"first seen t={r['first_t']:.1f}s last t={r['last_t']:.1f}s")

        if self.try_all and self.dict_hits:
            self.get_logger().info('dictionaries that matched: ' + ', '.join(
                f'{k} ({v} frames)' for k, v in sorted(
                    self.dict_hits.items(), key=lambda kv: -kv[1])))
        self.get_logger().info('=' * 64)

    # ---------- main loop ----------

    def tick(self):
        if self.cap is None or not self.cap.isOpened():
            self.try_open_camera()
            return

        ok, frame = self.cap.read()
        if not ok:
            self.read_failures += 1
            if self.read_failures % 30 == 1:
                self.get_logger().warn(f'camera read failed ({self.read_failures}x)')
            return
        self.read_failures = 0

        if self.flip_180:
            frame = cv2.rotate(frame, cv2.ROTATE_180)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        self.frames_total += 1

        corners, ids, matched_dict = None, None, None
        rejected = None
        for name, detect in self.detectors:
            c, i, rej = detect(gray)
            if rejected is None:
                rejected = rej
            if i is not None and len(i):
                corners, ids, matched_dict = c, i, name
                rejected = rej
                self.dict_hits[name] = self.dict_hits.get(name, 0) + 1
                break

        found = [] if ids is None else [int(v) for v in ids.flatten()]
        self.ids_pub.publish(Int32MultiArray(data=found))

        if found:
            self.frames_with_marker += 1
            self.current_streak += 1
            self.longest_streak = max(self.longest_streak, self.current_streak)
        else:
            self.current_streak = 0
            for r in self.per_id.values():
                r['streak'] = 0

        if (self.local_pos is None and not self.fcu_warned
                and self.frames_total > self.fps * 3):
            self.fcu_warned = True
            self.get_logger().warn(
                'no FCU position - height will come from the marker pose itself. '
                'Start the uXRCE-DDS agent for EKF/rangefinder height.')

        h, w = gray.shape[:2]
        cx0, cy0 = w / 2.0, h / 2.0
        beneath_px = self.beneath_radius * w
        overlay = []

        for idx, marker_id in enumerate(found):
            pts = corners[idx].reshape(-1, 2)
            cx, cy = float(pts[:, 0].mean()), float(pts[:, 1].mean())
            offset_px = math.hypot(cx - cx0, cy - cy0)
            is_beneath = offset_px <= beneath_px
            corner_px = float(np.linalg.norm(pts[0] - pts[1]))

            pose = self.estimate_pose(corners[idx])
            height, src, ekf, rng = self.heights()
            mx = my = mz = mrange = yaw_deg = None
            if pose is not None:
                rvec, tvec = pose
                mx, my, mz = (float(v) for v in tvec)
                mrange = math.sqrt(mx * mx + my * my + mz * mz)
                rot, _ = cv2.Rodrigues(rvec)
                yaw_deg = math.degrees(math.atan2(rot[1, 0], rot[0, 0]))
                if height is None:
                    height, src = mz, 'marker_range'

                msg = PoseStamped()
                msg.header.stamp = self.get_clock().now().to_msg()
                msg.header.frame_id = f'camera_optical:{marker_id}'
                msg.pose.position.x, msg.pose.position.y, msg.pose.position.z = mx, my, mz
                msg.pose.orientation.w = 1.0
                self.pose_pub.publish(msg)

            self.note_detection(marker_id, height)
            rec = self.per_id[marker_id]
            rec['streak'] += 1
            rec['best_streak'] = max(rec['best_streak'], rec['streak'])

            if self.csv_writer is not None:
                def f(v, p=4):
                    return '' if v is None else f'{v:.{p}f}'
                self.csv_writer.writerow([
                    f'{self.now() - self.started:.3f}', self.frames_total, marker_id,
                    src, f(height, 3), f(ekf, 3), f(rng, 3),
                    f(mx), f(my), f(mz), f(mrange), f(yaw_deg, 1),
                    f'{offset_px:.1f}', int(is_beneath), f'{corner_px:.1f}',
                ])

            label = f'ID {marker_id}'
            if height is not None:
                label += f'  h={height:.2f}m'
            if matched_dict and matched_dict != self.primary_dict:
                label += f'  [{matched_dict}]'
            overlay.append((cx, cy, label + ('  BENEATH' if is_beneath else '')))

        self.rejected = rejected
        self.report()
        self.emit(frame, corners, ids, (cx0, cy0), beneath_px, overlay)

    def emit(self, frame, corners, ids, centre, beneath_px, overlay):
        if self.stream is None:
            return
        if self.show_rejected and getattr(self, 'rejected', None) is not None:
            # Red = a quad the detector found but could not decode. Many of these
            # over a marker in frame means the dictionary is wrong, not the optics.
            for r in self.rejected:
                cv2.polylines(frame, [r.reshape(-1, 2).astype(int)], True, (0, 0, 200), 1)
        if ids is not None:
            cv2.aruco.drawDetectedMarkers(frame, corners, ids)
        cv2.circle(frame, (int(centre[0]), int(centre[1])), int(beneath_px), (0, 255, 0), 1)
        cv2.drawMarker(frame, (int(centre[0]), int(centre[1])), (0, 255, 0),
                       cv2.MARKER_CROSS, 14, 1)
        for cx, cy, label in overlay:
            for colour, thick in (((0, 0, 0), 3), ((0, 255, 255), 1)):
                cv2.putText(frame, label, (int(cx) - 70, int(cy) - 14),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, colour, thick, cv2.LINE_AA)
        rate = (100.0 * self.frames_with_marker / self.frames_total) if self.frames_total else 0.0
        height, src, _, _ = self.heights()
        n_rej = len(getattr(self, 'rejected', None) or ())
        hud = (f'{self.frames_with_marker}/{self.frames_total} ({rate:.0f}%)  '
               f'best {self.longest_streak}  rejected {n_rej}')
        if height is not None:
            hud += f'  h={height:.2f}m [{src}]'
        for colour, thick in (((0, 0, 0), 3), ((255, 255, 255), 1)):
            cv2.putText(frame, hud, (8, frame.shape[0] - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, colour, thick, cv2.LINE_AA)
        ok, buf = cv2.imencode('.jpg', frame,
                               [int(cv2.IMWRITE_JPEG_QUALITY), self.jpeg_quality])
        if ok:
            self.stream.publish(buf.tobytes())

    def destroy_node(self):
        self.final_summary()
        self.close_csv()
        if self.stream is not None:
            self.stream.shutdown()
        if self.cap is not None:
            self.cap.release()
        super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = ArucoBenchNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
