#!/usr/bin/env python3
"""Contrast-pad landing detector, fused with the downward rangefinder.

Answers one question per frame: should the drone descend right now?

Instead of decoding an ArUco code, this treats the landing pad as what it
physically is - a patch of strong black/white contrast filling the centre circle.

Why this beats ArUco for landing: an ArUco marker stops decoding the moment it
overflows the frame, which is exactly when you are closest and need it most.
Contrast coverage does the opposite - it gets stronger all the way down.

Height changes what the camera can do, so the logic changes with it:

  * Above `close_height` (0.5 m): the pad must show BOTH black and white. At that
    range the whole pad is in frame, so seeing only one polarity means we are
    looking at floor, not pad.
  * Below `close_height`: a single polarity is enough. Close in, one square fills
    the circle and demanding both would fail exactly when the lock matters most.
  * Below `cutoff_height` (0.25 m): stop looking. The camera is too close to
    resolve anything useful and the landing gear (~12 cm) is about to touch.
    LAND is commanded on the rangefinder alone.

Colour is used only to reject: the pad is black and white, so anything strongly
coloured inside the circle is not pad. The quadrant it appears in drives a
nudge away from it - colour at the bottom means move forward, on the left means
move right.

This node only looks and reports - it publishes no setpoints and sends no
commands. Phase 2 wires the descent and the nudges to it.

Outputs:
  /landing/ready   std_msgs/Bool    - clear to descend
  /landing/status  std_msgs/String  - 'DESCEND', 'LAND', or why not
  /landing/offset  geometry_msgs/Point - pad centre offset, x/y px, z = coverage
  /landing/nudge   geometry_msgs/Point - body-frame correction in metres:
                   x forward, y right, z = commanded descent rate (m/s, down +).
                   z is 0 while holding and negative-height-capped near the
                   ground; Phase 2 consumes this directly.
  /landing/height  std_msgs/Float32 - fused height, or NaN when unknown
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
from std_msgs.msg import Bool, Float32, String
from rclpy.qos import QoSProfile, QoSReliabilityPolicy, QoSDurabilityPolicy, QoSHistoryPolicy

from lend.aruco_pose_node import MjpegServer, open_camera

try:
    from px4_msgs.msg import DistanceSensor, VehicleLocalPosition
    HAVE_PX4 = True
except ImportError:
    HAVE_PX4 = False


class PadDetectorNode(Node):

    CSV_COLUMNS = [
        't', 'frame', 'ready', 'status',
        'height', 'height_src',       # fused rangefinder height, m
        'phase',                      # FAR / CLOSE / CUTOFF
        'coverage', 'contrast',
        'black_frac', 'white_frac',
        'colour_frac',                # non-grey pixels inside the circle
        'colour_quadrant',            # where the worst colour sits
        'nudge_x', 'nudge_y',         # commanded body correction, m
        'descent_rate',               # m/s commanded down
        'offset_x', 'offset_y', 'offset_norm',
        'otsu', 'edge_density',
    ]

    def __init__(self):
        super().__init__('pad_detector_node')

        self.declare_parameter(
            'video_device', '/dev/v4l/by-id/usb-046d_0823_1469ADD0-video-index0')
        self.declare_parameter('width', 640)
        self.declare_parameter('height', 480)
        self.declare_parameter('fps', 15.0)
        self.declare_parameter('fourcc', 'YUYV')
        self.declare_parameter('flip_180', False)

        # The decision circle, as a fraction of the smaller image dimension.
        self.declare_parameter('circle_radius', 0.20)
        # Coverage needed before we call it good.
        self.declare_parameter('coverage_threshold', 0.80)
        # Both polarities must be present - a plain dark floor is not a pad.
        self.declare_parameter('min_black_frac', 0.15)
        self.declare_parameter('min_white_frac', 0.15)
        # Minimum separation between the two populations, guards against
        # calling a grey blur a landing pad.
        self.declare_parameter('min_contrast', 40.0)
        # How centred the pad must be, as a fraction of the circle radius.
        # Consecutive good frames before READY latches - kills single-frame flicker.
        self.declare_parameter('hold_frames', 5)

        # --- height fusion ---
        # Below this, one polarity (all black OR all white) is accepted: close in,
        # a single pad square can fill the whole circle.
        self.declare_parameter('close_height', 0.50)
        # Below this, stop trusting the camera and just land. Landing gear is
        # ~12 cm, so the airframe is barely above the ground at this point.
        self.declare_parameter('cutoff_height', 0.25)
        # The cutoff is only honoured once the vehicle has been at least this
        # high, proving it actually took off. Guards against a cold start on the
        # ground reading as "already landing" - see judge().
        self.declare_parameter('cutoff_arm_height', 0.80)
        # At or below this, a frame the camera likes is enough to commit to
        # landing - no further detection required.
        self.declare_parameter('commit_height', 0.35)
        self.declare_parameter('descent_rate', 0.10)      # m/s while descending
        # With no height source at all, refuse to command a landing - the camera
        # cannot tell 25 cm from 2 m on its own.
        self.declare_parameter('require_height', True)

        # --- colour rejection ---
        # The pad is meant to be black/white, but under this camera's white
        # balance its "white" squares still carry a consistent hue tint (measured
        # ~65-70 deg on the B910 webcam under indoor light - see colour_check()).
        # A textured foam mat used elsewhere for optical flow is a genuinely
        # different, saturated colour (measured ~0-15 deg, i.e. red/purple on
        # this mat) that lands far from the pad's own tint on the hue wheel.
        # Saturation alone cannot separate them: measured saturation of the
        # pad's white squares (p50~58) and the mat (p50~56) nearly overlap on
        # this camera, so distance from the pad's own hue is what actually
        # discriminates "is this pad material" from "is this something else".
        self.declare_parameter('pad_hue', 67)             # deg (OpenCV 0-179 scale)
        self.declare_parameter('pad_hue_tolerance', 25)    # deg; further than this = not pad
        # Below this saturation, hue is numerically undefined (OpenCV reports
        # hue=0 for pure black, white AND grey alike) and must not be trusted.
        self.declare_parameter('hue_ignore_below_sat', 15)
        self.declare_parameter('colour_saturation', 60)
        self.declare_parameter('max_colour_frac', 0.15)   # tolerated before nudging
        # Below this brightness, hue/saturation are noise - see colour_check().
        self.declare_parameter('colour_min_value', 60)
        self.declare_parameter('nudge_step', 0.055)       # m per correction (5-6 cm)
        # Void fraction below which the circle counts as full and no
        # lateral correction is emitted - stops setpoint jitter on a
        # pad that is already centred.
        self.declare_parameter('void_deadband', 0.08)
        # Local-structure test that separates pad from plain floor. The window
        # is a fraction of the circle diameter: big enough to span a pad square
        # edge, small enough that a uniform floor never contains one.
        # How close a pixel must sit to one of the two pad tone means to count
        # as pad. Scales with contrast so it adapts to lighting.
        self.declare_parameter('tone_band_frac', 0.30)
        # How long a genuine two-tone pad sighting keeps vouching for a
        # later single-tone view.
        self.declare_parameter('two_tone_memory', 4.0)
        # A field this flat has only one tone in it; brightness then decides
        # whether it is the black half of the pad, the white half, or plain floor.
        self.declare_parameter('uniform_spread', 30.0)
        self.declare_parameter('black_level', 90)         # mean <= this is black
        # Below close_height, chase a specific tone rather than the pad centroid:
        # white first, then black, then anything. Close in only a patch or two is
        # in frame, and white is the most reliably-segmented of them.
        self.declare_parameter('tone_priority_height', 0.50)
        self.declare_parameter('white_level', 200)        # mean >= this is white

        self.declare_parameter('stream_port', 8080)
        self.declare_parameter('jpeg_quality', 60)
        # Serve the preview every Nth frame - the control loop does not
        # need it, and JPEG encoding every frame is real CPU on the Jetson.
        self.declare_parameter('stream_every', 3)
        self.declare_parameter('log_csv', True)
        self.declare_parameter('log_dir', '/home/ark-jetson-orin/Downloads/cam/lend/logs')
        self.declare_parameter('report_period', 2.0)
        # Consecutive failed reads before forcing a camera reopen.
        self.declare_parameter('reopen_after', 45)
        self.declare_parameter('distance_sensor_topic', '/fmu/out/distance_sensor')
        self.declare_parameter('local_position_topic', '/fmu/out/vehicle_local_position_v1')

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
        self.hold_frames = int(self.get_parameter('hold_frames').value)
        self.close_height = float(self.get_parameter('close_height').value)
        self.cutoff_height = float(self.get_parameter('cutoff_height').value)
        self.cutoff_arm_height = float(self.get_parameter('cutoff_arm_height').value)
        self.commit_height = float(self.get_parameter('commit_height').value)
        self.max_height_seen = 0.0
        self.descent_rate = float(self.get_parameter('descent_rate').value)
        self.require_height = bool(self.get_parameter('require_height').value)
        self.pad_hue = int(self.get_parameter('pad_hue').value)
        self.pad_hue_tolerance = int(self.get_parameter('pad_hue_tolerance').value)
        self.hue_ignore_below_sat = int(self.get_parameter('hue_ignore_below_sat').value)
        self.colour_saturation = int(self.get_parameter('colour_saturation').value)
        self.max_colour_frac = float(self.get_parameter('max_colour_frac').value)
        self.colour_min_value = int(self.get_parameter('colour_min_value').value)
        self.nudge_step = float(self.get_parameter('nudge_step').value)
        self.void_deadband = float(self.get_parameter('void_deadband').value)
        self.tone_band_frac = float(self.get_parameter('tone_band_frac').value)
        self.two_tone_memory = float(self.get_parameter('two_tone_memory').value)
        self.last_two_tone = 0.0
        self.uniform_spread = float(self.get_parameter('uniform_spread').value)
        self.black_level = float(self.get_parameter('black_level').value)
        self.tone_priority_height = float(
            self.get_parameter('tone_priority_height').value)
        self.white_level = float(self.get_parameter('white_level').value)
        self.stream_port = int(self.get_parameter('stream_port').value)
        self.jpeg_quality = int(self.get_parameter('jpeg_quality').value)
        self.stream_every = max(1, int(self.get_parameter('stream_every').value))
        self.log_csv = bool(self.get_parameter('log_csv').value)
        self.log_dir = os.path.expanduser(str(self.get_parameter('log_dir').value))
        self.report_period = float(self.get_parameter('report_period').value)
        self.reopen_after = int(self.get_parameter('reopen_after').value)
        distance_topic = self.get_parameter('distance_sensor_topic').value
        position_topic = self.get_parameter('local_position_topic').value

        self.ready_pub = self.create_publisher(Bool, '/landing/ready', 10)
        self.status_pub = self.create_publisher(String, '/landing/status', 10)
        self.offset_pub = self.create_publisher(Point, '/landing/offset', 10)
        self.nudge_pub = self.create_publisher(Point, '/landing/nudge', 10)
        self.height_pub = self.create_publisher(Float32, '/landing/height', 10)

        # Height comes from the raw rangefinder when available, else the EKF's
        # terrain estimate. dist_bottom_valid has been false on this airframe
        # (cs_rng_terrain off), so the raw DistanceSensor is the primary source.
        self.range_m = None
        self.range_time = 0.0
        self.dist_bottom = None
        self.ekf_height = None
        if HAVE_PX4:
            px4_qos = QoSProfile(
                reliability=QoSReliabilityPolicy.BEST_EFFORT,
                durability=QoSDurabilityPolicy.TRANSIENT_LOCAL,
                history=QoSHistoryPolicy.KEEP_LAST,
                depth=1,
            )
            self.create_subscription(
                DistanceSensor, distance_topic, self.on_distance, px4_qos)
            self.create_subscription(
                VehicleLocalPosition, position_topic, self.on_local_position, px4_qos)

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
        self.last_shape = (480, 640)
        self.phase = 'FAR'
        self.last_height = None
        self.last_height_src = 'none'
        self.last_descent = 0.0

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

    def on_distance(self, msg):
        d = float(msg.current_distance)
        # Out-of-range readings come back pinned at the sensor limits; treating
        # those as a real height would be the worst possible failure here.
        if msg.min_distance <= d <= msg.max_distance and d > 0.0:
            self.range_m = d
            self.range_time = self.now()

    def on_local_position(self, msg):
        self.dist_bottom = (float(msg.dist_bottom)
                            if msg.dist_bottom_valid else None)
        # dist_bottom_valid is false on this airframe (cs_rng_terrain off), but
        # cs_rng_hgt is true - the rangefinder IS the EKF's height reference, so
        # -z is a rangefinder-derived height above the takeoff plane. Good enough
        # for the landing cutoff over flat ground, and the only source we have.
        self.ekf_height = -float(msg.z) if msg.z_valid else None

    def fused_height(self):
        """(height_m, source). None when nothing trustworthy is live.

        Named fused_height, not height: self.height is already the camera frame
        height parameter, and an attribute assignment silently shadows a method.
        """
        if self.range_m is not None and (self.now() - self.range_time) < 1.0:
            return self.range_m, 'rangefinder'
        if self.dist_bottom is not None:
            return self.dist_bottom, 'dist_bottom'
        if self.ekf_height is not None:
            return self.ekf_height, 'ekf_z'
        return None, 'none'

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

    def analyse(self, gray, bgr=None):
        """Measure how well a black/white pad fills the centre circle.

        Otsu splits the circle's own pixels into dark and light populations, so
        it adapts to whatever the ambient light is doing rather than relying on a
        fixed threshold that breaks between indoors and sunlight.
        """
        mask, radius = self.circle_mask(gray.shape)
        self.last_shape = gray.shape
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
        #
        # This used to ALSO require inside <= black_level or inside >= white_level
        # (absolute tone), on top of the relative split below. That was meant to
        # stop a uniform pale floor being counted as pad - but it rejected real
        # pad squares that aren't pure black/white ink (e.g. dark maroon reads as
        # ~100-140, which is neither <= black_level(90) nor >= white_level(200)).
        # A centred, fully-framed checkerboard pad then read as 46% coverage
        # (only the true-white squares) and never reached DESCEND.
        #
        # The relative split already does the real job: a genuine two-tone pad
        # has a big gap between its two populations (contrast, checked via
        # min_contrast below), while a uniform floor's "two populations" are
        # nearly identical greys with near-zero contrast. So drop the absolute
        # gate from coverage - min_contrast is what actually protects against
        # pale floor, not an absolute brightness cutoff on the pad's own tones.
        # A pad pixel must sit close to ONE OF THE TWO PAD TONES - not merely on
        # one side of the split. Floor is a third population: a dark tile next to
        # a pad whose dark squares are lighter still lands on the "dark" side of
        # the split and used to count as pad, which is how a circle 70% over
        # floor reported 95% coverage.
        #
        # The previous attempt gated each pixel on local edge structure instead.
        # That capped a genuine full pad at ~75% because square INTERIORS contain
        # no edge, and the cap moved with altitude as squares grew - which is the
        # 75% seen on a fully-covered pad. Measured edge density is also useless
        # as a whole-circle gate: a blurred real pad reads 0.00%, identical to
        # bare floor. min_contrast is what actually establishes "a pad is here".
        # The band must be a fraction of the GAP BETWEEN the two tone means, and
        # strictly less than half of it, or the two bands meet and every pixel
        # in the circle counts as pad - which is exactly what happened when this
        # was computed from contrast with a 30-unit floor: bare floor read 100%.
        gap = max(1.0, contrast)
        band = min(gap * self.tone_band_frac, gap * 0.45)
        near_dark = np.abs(inside.astype(np.int16) - mean_dark) <= band
        near_light = np.abs(inside.astype(np.int16) - mean_light) <= band
        tone_ok = near_dark | near_light

        # A pad pixel is one that is near the pad's own hue, not merely
        # unsaturated. On the real camera the pad's "white" squares measured
        # saturation ~55-65 - ABOVE a flat colour_saturation=60 cutoff for about
        # half of them - because white balance tints the whole scene, pad
        # included. A flat saturation gate rejected genuine pad pixels and
        # capped real full-pad frames at ~87% coverage instead of ~100%. Hue
        # distance from the pad's own measured tint (see colour_check) is what
        # actually separates pad material from a different-coloured object,
        # exactly as it does for the colour-rejection nudge.
        if bgr is not None:
            hsv_all = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
            hue_in = hsv_all[:, :, 0][mask].astype(np.int16)
            sat_in = hsv_all[:, :, 1][mask]
            val_in = hsv_all[:, :, 2][mask]
            hue_gap = np.abs(hue_in - self.pad_hue)
            hue_dist = np.minimum(hue_gap, 180 - hue_gap)
            # Hue is meaningless at low saturation - OpenCV reports hue=0 for
            # pure black, pure white AND pure grey alike, since hue is only
            # defined relative to a colour cast that does not exist there. A
            # genuinely neutral black/white pad (e.g. a synthetic test image, or
            # a pad under perfectly neutral lighting) would otherwise be judged
            # "far from the pad's tint" and rejected outright. Below this floor,
            # a pixel is achromatic regardless of its hue value.
            achromatic = (
                (sat_in <= self.hue_ignore_below_sat)
                | (hue_dist <= self.pad_hue_tolerance)
                | (val_in <= self.black_level)
            )
        else:
            achromatic = np.ones_like(tone_ok)

        decided = tone_ok & achromatic
        coverage = float(decided.mean())

        # Which part of the circle is NOT pad? Pad pixels are the decisively
        # dark or decisively light ones; everything else is floor showing
        # through. Steer away from that void so the circle fills with pad.
        #
        # The old code took the centroid of the DARK region only, which chased
        # the black squares instead of filling the circle - on a half-black pad
        # it pulled off-centre even when the circle was perfectly covered.
        h, w = gray.shape
        pad_sel = np.zeros(gray.shape, bool)
        pad_sel[mask] = decided
        void_sel = mask & ~pad_sel
        void_frac = float(void_sel.sum()) / float(mask.sum())

        pad_centre = self.centroid_of(pad_sel, gray.shape)
        void_centre = self.centroid_of(void_sel, gray.shape)

        # Which side is the non-pad on? Same rule as the colour check, applied to
        # every non-pad pixel: void at the bottom means the pad lies forward, so
        # move forward; void on the left means move right.
        void_quadrant, void_nudge = self.quadrant_push(void_sel, gray.shape)

        # Move toward the pad mass, i.e. away from the void. Using the pad
        # centroid rather than -void keeps the correction stable when the void
        # wraps around more than one side.
        if pad_centre is not None and void_frac > 0.02:
            offset_x, offset_y = pad_centre
        else:
            offset_x = offset_y = 0.0
        offset_norm = math.hypot(offset_x, offset_y) / max(radius, 1)

        # Edge density separates a real pad from busy floor texture: a pad has
        # few long boundaries, noise has many short ones.
        edges = cv2.Canny(gray, 50, 150)
        edge_density = float((edges[mask] > 0).mean())

        colour_frac, quadrant, nudge = self.colour_check(bgr, mask, radius, gray.shape)

        # Centroids of each tone, for the close-in priority chase.
        white_sel = np.zeros(gray.shape, bool)
        white_sel[mask] = gray[mask] >= split
        black_sel = np.zeros(gray.shape, bool)
        black_sel[mask] = gray[mask] < split
        white_centre = self.centroid_of(white_sel, gray.shape)
        black_centre = self.centroid_of(black_sel, gray.shape)

        # On a uniform field the dark/light split is meaningless (every pixel
        # lands on one side), so carry absolute brightness and spread too - they
        # are what actually separates an all-black pad from an all-white one.
        mean_level = float(inside.mean())
        spread = float(inside.std())

        return {
            'white_centre': white_centre, 'black_centre': black_centre,
            'white_px': int(white_sel.sum()), 'black_px': int(black_sel.sum()),
            'mean_level': mean_level, 'spread': spread,
            'colour_frac': colour_frac, 'colour_quadrant': quadrant,
            'nudge_x': nudge[0], 'nudge_y': nudge[1],
            'coverage': coverage, 'contrast': contrast,
            'black_frac': black_frac, 'white_frac': white_frac,
            'offset_x': offset_x, 'offset_y': offset_y, 'offset_norm': offset_norm,
            'void_frac': void_frac, 'void_centre': void_centre,
            'void_quadrant': void_quadrant, 'void_nudge': void_nudge,
            'otsu': float(split), 'edge_density': edge_density, 'radius': radius,
        }

    def centroid_of(self, selection, shape):
        """Offset of a boolean region's centre of mass from image centre, in px."""
        count = int(selection.sum())
        if count == 0:
            return None
        h, w = shape
        ys, xs = np.nonzero(selection)
        return (float(xs.mean()) - w / 2.0, float(ys.mean()) - h / 2.0)

    def tone_target(self, m, height):
        """Below tone_priority_height, pick which tone to fly toward.

        Priority white > black > anything. Close in, the circle holds only a
        patch or two, and white segments most reliably - a white square is the
        same white under almost any light, whereas "black" competes with every
        shadow in the frame.

        Returns (target_offset_px, tone_name) or (None, '').
        """
        if height is None or height > self.tone_priority_height:
            return None, ''
        min_px = 0.05 * math.pi * (self.circle_radius * min(*self.last_shape)) ** 2
        if m['white_centre'] is not None and m['white_px'] >= min_px:
            return m['white_centre'], 'white'
        if m['black_centre'] is not None and m['black_px'] >= min_px:
            return m['black_centre'], 'black'
        return None, ''

    def quadrant_push(self, selection, shape):
        """Which way to move to push a region out of the circle.

        Shared by the colour check and the void check: a region marks where the
        pad is NOT, so the drone moves away from it. Bottom -> forward,
        left -> right, and the mirrors.

        Returns (name, (nudge_x_m, nudge_y_m)) in the body frame.
        """
        if not selection.any():
            return '', (0.0, 0.0)
        h, w = shape
        cy, cx = h // 2, w // 2
        top = float(selection[:cy, :].sum())
        bottom = float(selection[cy:, :].sum())
        left = float(selection[:, :cx].sum())
        right = float(selection[:, cx:].sum())

        nudge_x = nudge_y = 0.0
        name = []
        if abs(bottom - top) > 0.15 * (bottom + top + 1):
            if bottom > top:
                nudge_x = self.nudge_step      # void behind/below -> go forward
                name.append('bottom')
            else:
                nudge_x = -self.nudge_step
                name.append('top')
        if abs(right - left) > 0.15 * (right + left + 1):
            if left > right:
                nudge_y = self.nudge_step      # void on the left -> go right
                name.append('left')
            else:
                nudge_y = -self.nudge_step
                name.append('right')
        return '+'.join(name), (nudge_x, nudge_y)

    def colour_check(self, bgr, mask, radius, shape):
        """Find strongly coloured (non-grey) pixels and say which way to move.

        The pad is black and white, so saturation is the giveaway: anything
        colourful inside the circle is floor, tape, or an obstacle. Rather than
        just failing, report which quadrant it sits in so the drone can step
        away from it - colour at the bottom of the frame means the pad is
        further forward, so move forward.

        Returns (fraction, quadrant_name, (nudge_x_m, nudge_y_m)) in the body
        frame: +x forward, +y right.
        """
        if bgr is None:
            return 0.0, '', (0.0, 0.0)

        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        # Hue and saturation are both numerically meaningless on near-black
        # pixels: they are computed against V, so a dark pixel plus sensor noise
        # reads as a vividly coloured one with a random hue. Measured on the real
        # pad, the black squares alone produced 15% "colour" - enough to block
        # every descent. Only judge pixels bright enough for hue to mean
        # something, and treat anything dark enough to be the black half of the
        # pad as excluded regardless of its (meaningless) hue.
        bright = hsv[:, :, 2] > self.colour_min_value
        dark_enough_to_be_black = hsv[:, :, 2] <= self.black_level

        # Distance from the pad's own hue, not raw saturation, is what actually
        # separates pad material from something else on this camera: white
        # balance gives the pad's "white" squares a consistent tint (measured
        # ~65-70 deg), and a textured mat used elsewhere for optical flow reads
        # as a genuinely different hue (measured ~0-15 deg) at a SIMILAR
        # saturation - so a fixed saturation cutoff cannot tell them apart, but
        # hue distance from the pad's own measured tint does, cleanly.
        hue = hsv[:, :, 0].astype(np.int16)
        hue_gap = np.abs(hue - self.pad_hue)
        hue_dist = np.minimum(hue_gap, 180 - hue_gap)  # circular, 0-179 scale
        off_hue = hue_dist > self.pad_hue_tolerance

        saturated = (hsv[:, :, 1] > self.colour_saturation) & bright & off_hue & mask
        saturated = saturated & ~dark_enough_to_be_black
        total = float(mask.sum())
        if total == 0:
            return 0.0, '', (0.0, 0.0)
        frac = float(saturated.sum()) / total
        if frac <= self.max_colour_frac:
            return frac, '', (0.0, 0.0)

        h, w = shape
        cy, cx = h // 2, w // 2
        # Count the offending pixels on each side of centre.
        top = float(saturated[:cy, :].sum())
        bottom = float(saturated[cy:, :].sum())
        left = float(saturated[:, :cx].sum())
        right = float(saturated[:, cx:].sum())

        # Move AWAY from the colour: it marks where the pad is not.
        nudge_x = nudge_y = 0.0
        name = []
        if abs(bottom - top) > 0.15 * (bottom + top + 1):
            if bottom > top:
                nudge_x = self.nudge_step      # colour behind/below -> go forward
                name.append('bottom')
            else:
                nudge_x = -self.nudge_step
                name.append('top')
        if abs(right - left) > 0.15 * (right + left + 1):
            if left > right:
                nudge_y = self.nudge_step      # colour on the left -> go right
                name.append('left')
            else:
                nudge_y = -self.nudge_step
                name.append('right')

        return frac, '+'.join(name), (nudge_x, nudge_y)

    def recent_two_tone(self):
        """True if a genuine black+white pad was seen in the last few seconds.

        Gate for the close-in single-tone relaxation: one pad square filling
        the circle is only credible as a continuation of a real lock.
        """
        return (self.now() - self.last_two_tone) < self.two_tone_memory

    def pad_is_good(self, m):
        """Would this frame pass as pad on its own merits?

        Used by the commit band so "green means land" means exactly what green
        means everywhere else - not a weaker test applied only when low.
        """
        if m['colour_frac'] > self.max_colour_frac:
            return False
        if m['spread'] < self.uniform_spread:
            return (self.recent_two_tone()
                    and (m['mean_level'] <= self.black_level
                         or m['mean_level'] >= self.white_level))
        return (m['contrast'] >= self.min_contrast
                and m['coverage'] >= self.coverage_threshold)

    def judge(self, m, height):
        """Return (ready, status, phase, descent_rate).

        The test changes with height because what the camera can see changes
        with height. Far out we demand a full black-and-white pad; close in one
        polarity is all that fits in the circle; below the cutoff we stop asking
        the camera anything at all.
        """
        # --- below the cutoff: land on the rangefinder alone ---
        #
        # Only ever after a real climb. The only height source on this airframe
        # is ekf_z = -vehicle_local_position.z, which is height above the ARMING
        # PLANE, not ground clearance: sitting on the ground before takeoff it
        # reads whatever the EKF origin offset happens to be (measured 0.16 m),
        # which is inside the cutoff window. Without this guard the detector
        # announced LAND the instant it started, before the drone had left the
        # ground. Requiring a genuine climb first makes the reading meaningful
        # as a DESCENT measure, which is the only way it is trustworthy.
        if (height is not None and height <= self.cutoff_height
                and self.max_height_seen >= self.cutoff_arm_height):
            return True, f'LAND ({height * 100:.0f} cm)', 'CUTOFF', 0.0

        close = height is not None and height <= self.close_height
        phase = 'CLOSE' if close else 'FAR'

        if m is None:
            return False, 'NO FRAME', phase, 0.0

        # Committed band: this low, a good look at the pad is enough - stop
        # asking for more and put it down. Gated on the same proof-of-climb as
        # the hard cutoff below, so sitting on the ground with the pad in view
        # cannot trigger it.
        if (height is not None
                and height <= self.commit_height
                and self.max_height_seen >= self.cutoff_arm_height
                and self.pad_is_good(m)):
            return True, f'LAND (committed, {height * 100:.0f} cm)', 'CUTOFF', 0.0

        # Colour in the circle means we are not over the pad. Checked before the
        # geometry tests because a coloured region on one side also drags the
        # dark centroid - OFF CENTRE would mask it and give a vaguer instruction.
        if m['colour_frac'] > self.max_colour_frac:
            where = m['colour_quadrant'] or 'centre'
            return (False,
                    f"COLOUR {where} ({m['colour_frac'] * 100:.0f}%) - NUDGE",
                    phase, 0.0)

        # Close in, one pad square can fill the circle. A uniform field that is
        # decisively black or decisively white IS the pad - judge it by absolute
        # brightness, because the dark/light split degenerates when there is only
        # one population to split.
        if m['spread'] < self.uniform_spread:
            # Only trust a single tone if we were recently locked on a real
            # two-tone pad. Otherwise a plain pale floor (or a shadow) reads as
            # "all white" and the drone descends onto nothing.
            if not self.recent_two_tone():
                return (False,
                        f"UNIFORM ({m['mean_level']:.0f}) - no prior pad lock",
                        phase, 0.0)
            if m['mean_level'] <= self.black_level:
                return True, 'DESCEND (all black)', phase, self.descent_rate
            if m['mean_level'] >= self.white_level:
                return True, 'DESCEND (all white)', phase, self.descent_rate
            return (False,
                    f"UNIFORM GREY ({m['mean_level']:.0f}) - not pad",
                    phase, 0.0)

        if m['contrast'] < self.min_contrast:
            return False, f"LOW CONTRAST ({m['contrast']:.0f})", phase, 0.0

        if close:
            # Mixed black and white this low: one polarity is enough, do not
            # demand both the way the far case does.
            if m['coverage'] < self.coverage_threshold:
                return False, f"PARTIAL ({m['coverage'] * 100:.0f}%)", phase, 0.0
            return True, 'DESCEND', phase, self.descent_rate

        # --- far: the whole pad should be in frame, so demand both tones ---
        if m['black_frac'] < self.min_black_frac:
            return False, f"NO DARK PATCH ({m['black_frac'] * 100:.0f}%)", phase, 0.0
        if m['white_frac'] < self.min_white_frac:
            return False, f"NO LIGHT PATCH ({m['white_frac'] * 100:.0f}%)", phase, 0.0
        if m['coverage'] < self.coverage_threshold:
            return False, f"PARTIAL ({m['coverage'] * 100:.0f}%)", phase, 0.0
        # Deliberately no OFF CENTRE veto here. Descending is the priority; the
        # lateral correction rides along on /landing/nudge while we come down.
        # Blocking descent on centring is what left it hovering over a visible
        # pad until the search failsafe fired.

        if height is None and self.require_height:
            # Camera says yes, but with no height we cannot know when to stop.
            return False, 'NO HEIGHT - hold', phase, 0.0

        return True, 'DESCEND', phase, self.descent_rate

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
            # A disconnected camera still reports isOpened() == True, so
            # try_open_camera() would early-return forever. Drop the handle and
            # rebuild it - USB re-enumeration also moves /dev/videoN, which the
            # by-id path resolves afresh on reopen.
            if self.read_failures >= self.reopen_after:
                self.get_logger().error(
                    f'{self.read_failures} consecutive read failures - '
                    f'reopening {self.device}')
                try:
                    self.cap.release()
                except Exception:
                    pass
                self.cap = None
                self.read_failures = 0
                self.try_open_camera(force_log=True)
            return
        self.read_failures = 0

        if self.flip_180:
            frame = cv2.rotate(frame, cv2.ROTATE_180)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        self.frames_total += 1

        height, height_src = self.fused_height()
        # Record the climb so judge() can tell a genuine descent from a cold
        # start on the ground. Without this the cutoff guard never releases.
        if height is not None and height > self.max_height_seen:
            self.max_height_seen = height
        m = self.analyse(gray, frame)

        # Remember genuine two-tone pad sightings: both polarities present with
        # real contrast. recent_two_tone() gates the close-in single-tone case.
        if (m is not None and m['contrast'] >= self.min_contrast
                and m['black_frac'] >= self.min_black_frac
                and m['white_frac'] >= self.min_white_frac):
            self.last_two_tone = self.now()

        passed, status, phase, descent = self.judge(m, height)

        # Fill the circle: steer toward the pad mass (i.e. away from the empty
        # part) at every height. Without this the correction was only ever
        # emitted below tone_priority_height, so higher up it descended
        # without centring at all.
        if m is not None and phase != 'CUTOFF' and m['void_frac'] > self.void_deadband:
            _, radius_px = self.circle_mask(gray.shape)
            gain = self.nudge_step / max(radius_px, 1)
            # Image +x is body +y (right); image +y is body -x (backward).
            vq_x, vq_y = m['void_nudge']
            if vq_x or vq_y:
                m['nudge_x'], m['nudge_y'] = vq_x, vq_y
            else:
                # Void present but not clearly on one side - fall back to the
                # pad centroid so a ring of void still pulls toward centre.
                m['nudge_y'] = float(m['offset_x']) * gain
                m['nudge_x'] = -float(m['offset_y']) * gain

        # Close in, steer toward the priority tone instead of the pad centroid.
        if m is not None and phase != 'CUTOFF':
            target, tone = self.tone_target(m, height)
            if target is not None:
                _, radius = self.circle_mask(gray.shape)
                # Convert the pixel error to a body-frame step. Image +x is body
                # +y (right); image +y is body -x (backward).
                gain = self.nudge_step / max(radius, 1)
                m['nudge_y'] = float(target[0]) * gain
                m['nudge_x'] = -float(target[1]) * gain
                m['colour_quadrant'] = f'seek {tone}'
                if passed:
                    status = f'DESCEND (to {tone})'

        # Latch on a run of good frames so one noisy frame cannot trigger a descent.
        if passed:
            self.good_run += 1
            self.longest_run = max(self.longest_run, self.good_run)
        else:
            self.good_run = 0
        # The cutoff is a hard safety stop, not a vision result - latch it
        # immediately rather than waiting out hold_frames.
        if phase == 'CUTOFF':
            self.ready = True
        else:
            self.ready = self.good_run >= self.hold_frames
            if passed and not self.ready:
                status = f'HOLDING ({self.good_run}/{self.hold_frames})'
                descent = 0.0
        if not self.ready:
            descent = 0.0
        if self.ready:
            self.frames_ready += 1

        self.ready_pub.publish(Bool(data=self.ready))
        self.status_pub.publish(String(data=status))
        self.height_pub.publish(
            Float32(data=float('nan') if height is None else float(height)))
        if m is not None:
            self.offset_pub.publish(
                Point(x=float(m['offset_x']), y=float(m['offset_y']),
                      z=float(m['coverage'])))
            self.nudge_pub.publish(
                Point(x=float(m['nudge_x']), y=float(m['nudge_y']),
                      z=float(descent)))
        self.phase = phase
        self.last_height = height
        self.last_height_src = height_src
        self.last_descent = descent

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
                '' if height is None else f'{height:.3f}', height_src, phase,
                f"{m['coverage']:.4f}", f"{m['contrast']:.1f}",
                f"{m['black_frac']:.4f}", f"{m['white_frac']:.4f}",
                f"{m['colour_frac']:.4f}", m['colour_quadrant'],
                f"{m['nudge_x']:.3f}", f"{m['nudge_y']:.3f}", f'{descent:.3f}',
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
        # The preview is for the operator, not the control loop. Encoding every
        # frame is measurable CPU (and therefore battery) on the Jetson, so
        # serve every Nth frame and skip the overlay work entirely in between.
        if self.frames_total % self.stream_every:
            return
        h, w = frame.shape[:2]
        cx, cy = w // 2, h // 2
        _, radius = self.circle_mask((h, w))

        # Green to descend, cyan at the landing cutoff, amber holding, red stop.
        if self.phase == 'CUTOFF':
            colour = (255, 200, 0)
        elif self.ready:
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

        # Nudge arrow: which way to step to get off the coloured region.
        if m is not None and (m['nudge_x'] or m['nudge_y']):
            # Body +x forward is up the image; +y right is right in the image.
            ax = int(cx + m['nudge_y'] / max(self.nudge_step, 1e-6) * 60)
            ay = int(cy - m['nudge_x'] / max(self.nudge_step, 1e-6) * 60)
            cv2.arrowedLine(frame, (cx, cy), (ax, ay), (0, 165, 255), 3,
                            tipLength=0.3)

        big = 'DESCEND' if self.ready else status
        if self.phase == 'CUTOFF':
            big = 'LAND'
        scale = 1.1 if self.ready else 0.6
        for col, thick in (((0, 0, 0), 5), (colour, 2)):
            cv2.putText(frame, big, (14, 40), cv2.FONT_HERSHEY_SIMPLEX,
                        scale, col, thick, cv2.LINE_AA)

        if m is not None:
            # Two short lines rather than one long one: at 640px wide a single
            # line of this runs off the frame and overlaps itself.
            h_txt = ('h --' if self.last_height is None
                     else f'h {self.last_height * 100:.0f}cm')
            hud = [
                f"{h_txt} [{self.last_height_src}]  {self.phase}"
                f"  v {self.last_descent * 100:.0f}cm/s",
                f"cov {m['coverage'] * 100:.0f}%  contrast {m['contrast']:.0f}"
                f"  b/w {m['black_frac'] * 100:.0f}/{m['white_frac'] * 100:.0f}"
                f"  col {m['colour_frac'] * 100:.0f}%",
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
