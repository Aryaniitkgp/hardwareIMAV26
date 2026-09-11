#!/usr/bin/env python3
"""Phase 1 of the contrast-pad landing: is the pad filling the centre circle?

Instead of decoding an ArUco code, this treats the landing pad as what it
physically is - a patch of strong black/white contrast - and asks one question:
does that contrast fill the circle at the centre of the frame?

Why this beats ArUco for landing: an ArUco marker stops decoding the moment it
overflows the frame, which is exactly when you are closest and need it most.
Contrast coverage does the opposite - it gets stronger all the way down.

The circle is a fixed fraction of the image, so "filled" means the pad subtends
a known angle, which means a known height for a known pad size. Descend and the
pad grows; coverage stays high; the signal holds to touchdown.

This node only looks and reports - it publishes no setpoints and sends no
commands. Phase 2 wires the descent to it.

Outputs:
  /landing/ready   std_msgs/Bool    - coverage and contrast both pass
  /landing/status  std_msgs/String  - 'DESCEND' or why not
  /landing/offset  geometry_msgs/Point - pad centre offset from image centre,
                   x/y in pixels, z = coverage fraction
"""

import csv
import math
import os
from datetime import datetime

import cv2
import numpy as np
import rclpy
from rclpy.node import Node

from geometry_msgs.msg import Point
from std_msgs.msg import Bool, String

from lend.aruco_pose_node import MjpegServer, open_camera


class PadDetectorNode(Node):

    CSV_COLUMNS = [
        't', 'frame', 'ready', 'status',
        'coverage',        # fraction of the circle covered by pad pixels
        'contrast',        # mean |pixel - otsu| inside the circle, 0-255
        'black_frac', 'white_frac',   # split of the covered area
        'offset_x', 'offset_y',       # pad centroid vs image centre, px
        'offset_norm',     # offset as a fraction of the circle radius
        'otsu',            # threshold the frame chose
        'edge_density',    # black/white boundary length - texture vs real pad
    ]

    def __init__(self):
        super().__init__('pad_detector_node')

        self.declare_parameter(
            'video_device', '/dev/v4l/by-id/usb-Generic_HD_camera-video-index0')
        self.declare_parameter('width', 640)
        self.declare_parameter('height', 480)
        self.declare_parameter('fps', 30.0)
        self.declare_parameter('fourcc', 'YUYV')
        self.declare_parameter('flip_180', False)

        # The decision circle, as a fraction of the smaller image dimension.
        self.declare_parameter('circle_radius', 0.25)
        # Coverage needed before we call it good.
        self.declare_parameter('coverage_threshold', 0.80)
        # Both polarities must be present - a plain dark floor is not a pad.
        self.declare_parameter('min_black_frac', 0.15)
        self.declare_parameter('min_white_frac', 0.15)
        # Minimum separation between the two populations, guards against
        # calling a grey blur a landing pad.
        self.declare_parameter('min_contrast', 40.0)
        # How centred the pad must be, as a fraction of the circle radius.
        self.declare_parameter('max_offset', 0.5)
        # Consecutive good frames before READY latches - kills single-frame flicker.
        self.declare_parameter('hold_frames', 5)

        self.declare_parameter('stream_port', 8080)
        self.declare_parameter('jpeg_quality', 80)
        self.declare_parameter('log_csv', True)
        self.declare_parameter('log_dir', '/home/ark-jetson-orin/Downloads/cam/lend/logs')
        self.declare_parameter('report_period', 2.0)

        self.device = self.get_parameter('video_device').value
        self.width = int(self.get_parameter('width').value)
        self.height = int(self.get_parameter('height').value)
        self.fps = float(self.get_parameter('fps').value)
        self.fourcc = self.get_parameter('fourcc').value
        self.flip_180 = self.get_parameter('flip_180').value
        self.circle_radius = float(self.get_parameter('circle_radius').value)
        self.coverage_threshold = float(self.get_parameter('coverage_threshold').value)
        self.min_black_frac = float(self.get_parameter('min_black_frac').value)
        self.min_white_frac = float(self.get_parameter('min_white_frac').value)
        self.min_contrast = float(self.get_parameter('min_contrast').value)
        self.max_offset = float(self.get_parameter('max_offset').value)
        self.hold_frames = int(self.get_parameter('hold_frames').value)
        self.stream_port = int(self.get_parameter('stream_port').value)
        self.jpeg_quality = int(self.get_parameter('jpeg_quality').value)
        self.log_csv = bool(self.get_parameter('log_csv').value)
        self.log_dir = os.path.expanduser(str(self.get_parameter('log_dir').value))
        self.report_period = float(self.get_parameter('report_period').value)

        self.ready_pub = self.create_publisher(Bool, '/landing/ready', 10)
        self.status_pub = self.create_publisher(String, '/landing/status', 10)
        self.offset_pub = self.create_publisher(Point, '/landing/offset', 10)

        self.stream = None
        if self.stream_port > 0:
            try:
                self.stream = MjpegServer(self.stream_port, self.get_logger())
            except OSError as exc:
                self.get_logger().error(f'no MJPEG stream: {exc}. Continuing.')

        self.frames_total = 0
        self.frames_ready = 0
        self.good_run = 0          # consecutive frames passing every test
        self.longest_run = 0
        self.ready = False
        self.started = self.now()
        self.last_report = self.now()
        self.last_status = None

        self.mask_cache = None     # circle mask, rebuilt if the frame size changes

        self.csv_file = self.csv_writer = self.csv_path = None
        self.open_csv()

        self.cap = None
        self.read_failures = 0
        self.last_open_warn = None
        self.try_open_camera(force_log=True)

        self.get_logger().info(
            f'pad_detector_node up: circle r={self.circle_radius:.2f} of frame, '
            f'need {self.coverage_threshold * 100:.0f}% coverage for '
            f'{self.hold_frames} frames.')

        self.create_timer(1.0 / self.fps, self.tick)

    # ---------- helpers ----------

    def now(self):
        return self.get_clock().now().nanoseconds / 1e9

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

    def circle_mask(self, shape):
        """Boolean mask of the decision circle, cached per frame size."""
        h, w = shape
        if self.mask_cache is not None and self.mask_cache[0] == (h, w):
            return self.mask_cache[1], self.mask_cache[2]
        radius = int(self.circle_radius * min(h, w))
        mask = np.zeros((h, w), np.uint8)
        cv2.circle(mask, (w // 2, h // 2), radius, 255, -1)
        boolean = mask.astype(bool)
        self.mask_cache = ((h, w), boolean, radius)
        return boolean, radius

    # ---------- the actual detection ----------

    def analyse(self, gray):
        """Measure how well a black/white pad fills the centre circle.

        Otsu splits the circle's own pixels into dark and light populations, so
        it adapts to whatever the ambient light is doing rather than relying on a
        fixed threshold that breaks between indoors and sunlight.
        """
        mask, radius = self.circle_mask(gray.shape)
        inside = gray[mask]
        if inside.size == 0:
            return None

        otsu, _ = cv2.threshold(inside, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

        # Otsu returns the threshold VALUE, which on a perfectly bimodal pad
        # (pure 0 and 255) comes back as 0 - and `inside < 0` is empty, which
        # would report no dark pixels on the most obvious pad there is. Split at
        # the midpoint of the range instead, then refine to the midpoint between
        # the two population means so uneven lighting does not bias it.
        split = max(float(otsu), (float(inside.min()) + float(inside.max())) / 2.0)
        for _ in range(3):
            lo, hi = inside[inside < split], inside[inside >= split]
            if lo.size == 0 or hi.size == 0:
                break
            split = (float(lo.mean()) + float(hi.mean())) / 2.0

        dark = inside < split
        light = ~dark
        black_frac = float(dark.mean())
        white_frac = float(light.mean())

        # Separation between the two populations. A real pad has a wide gap; a
        # uniform floor splits into two nearly identical greys.
        mean_dark = float(inside[dark].mean()) if dark.any() else 0.0
        mean_light = float(inside[light].mean()) if light.any() else 0.0
        contrast = mean_light - mean_dark

        # Coverage: pixels that are convincingly one side or the other, rather
        # than sitting in the mushy middle where a blurred floor lives.
        margin = max(10.0, contrast * 0.25)
        decided = (inside < split - margin) | (inside > split + margin)
        coverage = float(decided.mean())

        # Where is the dark part sitting? For a centred pad this is ~0.
        binary = np.zeros(gray.shape, np.uint8)
        binary[mask] = np.where(gray[mask] < split, 255, 0)
        moments = cv2.moments(binary, binaryImage=True)
        h, w = gray.shape
        if moments['m00'] > 0:
            offset_x = moments['m10'] / moments['m00'] - w / 2.0
            offset_y = moments['m01'] / moments['m00'] - h / 2.0
        else:
            offset_x = offset_y = 0.0
        offset_norm = math.hypot(offset_x, offset_y) / max(radius, 1)

        # Edge density separates a real pad from busy floor texture: a pad has
        # few long boundaries, noise has many short ones.
        edges = cv2.Canny(gray, 50, 150)
        edge_density = float((edges[mask] > 0).mean())

        return {
            'coverage': coverage, 'contrast': contrast,
            'black_frac': black_frac, 'white_frac': white_frac,
            'offset_x': offset_x, 'offset_y': offset_y, 'offset_norm': offset_norm,
            'otsu': float(split), 'edge_density': edge_density, 'radius': radius,
        }

    def judge(self, m):
        """Return (ready, status). Status names the first failing test."""
        if m is None:
            return False, 'NO FRAME'
        if m['contrast'] < self.min_contrast:
            return False, f"LOW CONTRAST ({m['contrast']:.0f})"
        if m['black_frac'] < self.min_black_frac:
            return False, f"NO DARK PATCH ({m['black_frac'] * 100:.0f}%)"
        if m['white_frac'] < self.min_white_frac:
            return False, f"NO LIGHT PATCH ({m['white_frac'] * 100:.0f}%)"
        if m['coverage'] < self.coverage_threshold:
            return False, f"PARTIAL ({m['coverage'] * 100:.0f}%)"
        if m['offset_norm'] > self.max_offset:
            return False, f"OFF CENTRE ({m['offset_norm']:.2f})"
        return True, 'DESCEND'

    # ---------- CSV ----------

    def open_csv(self):
        if not self.log_csv:
            return
        try:
            os.makedirs(self.log_dir, exist_ok=True)
            stamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            self.csv_path = os.path.join(self.log_dir, f'pad_{stamp}.csv')
            self.csv_file = open(self.csv_path, 'w', newline='')
            self.csv_writer = csv.writer(self.csv_file)
            self.csv_writer.writerow(self.CSV_COLUMNS)
            self.get_logger().info(f'logging to {self.csv_path}')
        except OSError as exc:
            self.get_logger().error(f'could not open log: {exc}. Continuing.')
            self.csv_file = self.csv_writer = None

    def close_csv(self):
        if self.csv_file is None:
            return
        try:
            self.csv_file.close()
            self.get_logger().info(f'log written: {self.csv_path}')
        finally:
            self.csv_file = self.csv_writer = None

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

        m = self.analyse(gray)
        passed, status = self.judge(m)

        # Latch on a run of good frames so one noisy frame cannot trigger a descent.
        if passed:
            self.good_run += 1
            self.longest_run = max(self.longest_run, self.good_run)
        else:
            self.good_run = 0
        self.ready = self.good_run >= self.hold_frames
        if passed and not self.ready:
            status = f'HOLDING ({self.good_run}/{self.hold_frames})'
        if self.ready:
            self.frames_ready += 1

        self.ready_pub.publish(Bool(data=self.ready))
        self.status_pub.publish(String(data=status))
        if m is not None:
            self.offset_pub.publish(
                Point(x=float(m['offset_x']), y=float(m['offset_y']),
                      z=float(m['coverage'])))

        if status != self.last_status:
            log = self.get_logger().info if self.ready else self.get_logger().debug
            log(f'{status}'
                + ('' if m is None else
                   f"  coverage={m['coverage'] * 100:.0f}% contrast={m['contrast']:.0f} "
                   f"offset={m['offset_norm']:.2f}"))
            self.last_status = status

        if self.csv_writer is not None and m is not None:
            self.csv_writer.writerow([
                f'{self.now() - self.started:.3f}', self.frames_total,
                int(self.ready), status,
                f"{m['coverage']:.4f}", f"{m['contrast']:.1f}",
                f"{m['black_frac']:.4f}", f"{m['white_frac']:.4f}",
                f"{m['offset_x']:.1f}", f"{m['offset_y']:.1f}",
                f"{m['offset_norm']:.3f}", f"{m['otsu']:.0f}",
                f"{m['edge_density']:.4f}",
            ])

        self.report()
        self.draw(frame, m, status)

    def report(self):
        if self.now() - self.last_report < self.report_period:
            return
        self.last_report = self.now()
        if self.frames_total == 0:
            return
        pct = 100.0 * self.frames_ready / self.frames_total
        self.get_logger().info(
            f'{self.frames_ready}/{self.frames_total} frames ready ({pct:.0f}%)  '
            f'longest run {self.longest_run}')

    def draw(self, frame, m, status):
        if self.stream is None:
            return
        h, w = frame.shape[:2]
        cx, cy = w // 2, h // 2
        _, radius = self.circle_mask((h, w))

        # Green when we would descend, amber while holding, red otherwise.
        if self.ready:
            colour = (0, 220, 0)
        elif status.startswith('HOLDING'):
            colour = (0, 200, 255)
        else:
            colour = (0, 0, 220)

        overlay = frame.copy()
        cv2.circle(overlay, (cx, cy), radius, colour, -1)
        cv2.addWeighted(overlay, 0.15, frame, 0.85, 0, frame)
        cv2.circle(frame, (cx, cy), radius, colour, 2)
        cv2.drawMarker(frame, (cx, cy), colour, cv2.MARKER_CROSS, 16, 1)

        if m is not None:
            # Where the dark mass actually sits - the thing the drone must centre on.
            px = int(cx + m['offset_x'])
            py = int(cy + m['offset_y'])
            cv2.circle(frame, (px, py), 6, (255, 255, 0), -1)
            cv2.line(frame, (cx, cy), (px, py), (255, 255, 0), 1)

            bar_w = int(2 * radius * min(1.0, m['coverage']))
            y0 = cy + radius + 14
            cv2.rectangle(frame, (cx - radius, y0), (cx + radius, y0 + 10), (60, 60, 60), -1)
            cv2.rectangle(frame, (cx - radius, y0), (cx - radius + bar_w, y0 + 10), colour, -1)
            thresh_x = int(cx - radius + 2 * radius * self.coverage_threshold)
            cv2.line(frame, (thresh_x, y0 - 3), (thresh_x, y0 + 13), (255, 255, 255), 1)

        big = 'DESCEND' if self.ready else status
        scale = 1.1 if self.ready else 0.6
        for col, thick in (((0, 0, 0), 5), (colour, 2)):
            cv2.putText(frame, big, (14, 40), cv2.FONT_HERSHEY_SIMPLEX,
                        scale, col, thick, cv2.LINE_AA)

        if m is not None:
            # Two short lines rather than one long one: at 640px wide a single
            # line of this runs off the frame and overlaps itself.
            hud = [
                f"cov {m['coverage'] * 100:.0f}%   contrast {m['contrast']:.0f}",
                f"b/w {m['black_frac'] * 100:.0f}/{m['white_frac'] * 100:.0f}"
                f"   off {m['offset_norm']:.2f}",
            ]
            for row, text in enumerate(hud):
                y = h - 30 + row * 20
                for col, thick in (((0, 0, 0), 3), ((255, 255, 255), 1)):
                    cv2.putText(frame, text, (8, y), cv2.FONT_HERSHEY_SIMPLEX,
                                0.45, col, thick, cv2.LINE_AA)

        ok, buf = cv2.imencode('.jpg', frame,
                               [int(cv2.IMWRITE_JPEG_QUALITY), self.jpeg_quality])
        if ok:
            self.stream.publish(buf.tobytes())

    def destroy_node(self):
        if self.frames_total:
            pct = 100.0 * self.frames_ready / self.frames_total
            self.get_logger().info(
                f'FINAL: {self.frames_ready}/{self.frames_total} frames ready ({pct:.0f}%), '
                f'longest continuous run {self.longest_run} frames '
                f'({self.longest_run / self.fps:.1f} s)')
        self.close_csv()
        if self.stream is not None:
            self.stream.shutdown()
        if self.cap is not None:
            self.cap.release()
        super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = PadDetectorNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
