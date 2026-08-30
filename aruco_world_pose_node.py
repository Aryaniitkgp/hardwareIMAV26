#!/usr/bin/env python3
"""
ArUco -> world-frame position validation node  (pipeline step 1).

Purpose
-------
Validate the single most failure-prone link in the precision-landing chain:
turning a marker detection into a WORLD-frame position that is correct and
that does not move when the drone moves.  Everything downstream (VIO swap,
oscillation KF, descent gate) is only trustworthy if this is.

Transform chain
---------------
    T_world_marker = T_world_body . T_body_camlink . T_camlink_optical . T_optical_marker
                     \___________/  \____________________________________/  \___________/
                       PX4 pose                 camera extrinsics             solvePnP

The middle two terms are split ON PURPOSE.  The SDF authors the camera link in
Gazebo's BODY-style camera convention (+X = optical axis, +Y = left, +Z = up),
while solvePnP returns a pose in the OPTICAL convention (+X = right,
+Y = down, +Z = forward).  Those are NOT the same frame, so the fixed
optical->body rotation is inserted explicitly rather than assumed away.

FRAME CONVENTION  (read this before touching anything)
------------------------------------------------------
The whole pipeline works in **ENU world / FLU body** (the ROS + Gazebo
convention), because the camera extrinsics are authored in the SDF in that
convention.  PX4 is natively **NED world / FRD body**.

    >>> The NED->ENU / FRD->FLU conversion happens in EXACTLY ONE PLACE: <<<
    >>> `px4_pose_to_enu_flu()`.  Nowhere else.  Do not add a second one. <<<

Every variable downstream of that function is ENU/FLU.  Anything named
`*_ned` or `*_frd` must not escape that function.

World origin
------------
`T_world_body` comes from PX4's `vehicle_local_position`, whose origin is the
EKF init point == the vehicle spawn point, NOT the Gazebo world origin.  So
"world" here means *PX4 local ENU*.  Pass `--gz-spawn-pose` to additionally
log the marker in Gazebo world coordinates for an absolute ground-truth check.

Timestamping
------------
The static-marker task does not need tight image<->pose sync, but the node is
structured so it can be added without a rewrite: poses go into a `PoseBuffer`
and are retrieved with `buf.lookup(t)`.  There is deliberately no
"use the latest pose" shortcut in the detection path -- swapping the buffer's
nearest-neighbour lookup for interpolation is a one-function change.
"""

import argparse
import csv
import math
import os
import sys
import threading
import time
from collections import deque

import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import (DurabilityPolicy, HistoryPolicy, QoSProfile,
                       ReliabilityPolicy)
from nav_msgs.msg import Odometry
from sensor_msgs.msg import CameraInfo, Image

import px4_topics
from px4_msgs.msg import (VehicleAttitude, VehicleLocalPosition,
                          VehicleOdometry)

# ---------------------------------------------------------------------------
# Scene / hardware constants, all traced back to a file on disk.
# ---------------------------------------------------------------------------

# Tools/simulation/gz/models/x500_dual_cam/model.sdf, sensor "down_camera":
#   <horizontal_fov>1.2291</horizontal_fov>  <width>1280</width> <height>720</height>
# Gazebo renders an ideal pinhole: zero distortion, so D = 0 and we do NOT fit
# distortion coefficients.
CAM_HFOV_RAD = 1.2291
CAM_WIDTH = 1280
CAM_HEIGHT = 720

# down_camera_link pose relative to base_link, same file:
#   <pose relative_to="base_link">0 0 -0.05 0 1.5707 0</pose>
CAM_XYZ_IN_BODY = (0.0, 0.0, -0.05)
CAM_RPY_IN_BODY = (0.0, 1.5707, 0.0)

# Tools/simulation/gz/worlds/imav2026_scaled.sdf, model "takeoff_platform":
# the ArUco visual is a 0.88 x 0.88 m box textured with aruco_marker_0.jpg.
# That texture is 960x960 px with an 80 px white quiet zone on every side, so
# the BLACK SQUARE -- which is what the detector's corners lie on, and
# therefore what solvePnP needs -- is only 800/960 of the box:
#       0.88 * 800/960 = 0.733333 m
# Using 0.88 here would inflate every range by 20% and produce a height-
# correlated bias.  This is diagnostic-checklist item #3.
MARKER_BOX_SIZE = 0.88
MARKER_TEXTURE_BLACK_FRAC = 800.0 / 960.0
MARKER_SIZE = MARKER_BOX_SIZE * MARKER_TEXTURE_BLACK_FRAC

# The textures decode as DICT_4X4_50 (ids 0..6) -- verified by running the
# detector over the .jpg files.  They are NOT 5x5_50.
ARUCO_DICT_NAME = "DICT_4X4_50"

# Ground truth of the target marker in GAZEBO WORLD coords, from the SDF:
#   model pose        -4.4 -14.3 0.055
#   aruco visual pose   0    0    0.0572   (relative to the link)
#   box thickness       0.0022  -> visible top face is +0.0011 above centre
GT_MARKER_GZ = (-4.4, -14.3, 0.055 + 0.0572 + 0.0011)


# ---------------------------------------------------------------------------
# Rotation helpers.  Scipy is avoided so this runs on a bare PX4/ROS box.
# ---------------------------------------------------------------------------

def rpy_to_matrix(roll, pitch, yaw):
    """SDF/URDF convention: R = Rz(yaw) @ Ry(pitch) @ Rx(roll)."""
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    return np.array([
        [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
        [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
        [-sp,     cp * sr,                cp * cr],
    ])


def quat_wxyz_to_matrix(q):
    """PX4 packs quaternions w-first."""
    w, x, y, z = q
    n = math.sqrt(w * w + x * x + y * y + z * z)
    if n < 1e-12:
        return np.eye(3)
    w, x, y, z = w / n, x / n, y / n, z / n
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w),     2 * (x * z + y * w)],
        [2 * (x * y + z * w),     1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w),     2 * (y * z + x * w),     1 - 2 * (x * x + y * y)],
    ])


def matrix_to_quat_xyzw(R):
    """Returns (x, y, z, w) -- ROS ordering, to keep the CSV ROS-native."""
    t = np.trace(R)
    if t > 0.0:
        s = math.sqrt(t + 1.0) * 2.0
        w = 0.25 * s
        x = (R[2, 1] - R[1, 2]) / s
        y = (R[0, 2] - R[2, 0]) / s
        z = (R[1, 0] - R[0, 1]) / s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2.0
        w = (R[2, 1] - R[1, 2]) / s
        x = 0.25 * s
        y = (R[0, 1] + R[1, 0]) / s
        z = (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2.0
        w = (R[0, 2] - R[2, 0]) / s
        x = (R[0, 1] + R[1, 0]) / s
        y = 0.25 * s
        z = (R[1, 2] + R[2, 1]) / s
    else:
        s = math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2.0
        w = (R[1, 0] - R[0, 1]) / s
        x = (R[0, 2] + R[2, 0]) / s
        y = (R[1, 2] + R[2, 1]) / s
        z = 0.25 * s
    return (x, y, z, w)


def matrix_to_rpy(R):
    """Inverse of rpy_to_matrix (Z-Y-X)."""
    sp = -R[2, 0]
    sp = max(-1.0, min(1.0, sp))
    pitch = math.asin(sp)
    if abs(sp) > 0.99999:                       # gimbal lock
        roll = 0.0
        yaw = math.atan2(-R[0, 1], R[1, 1])
    else:
        roll = math.atan2(R[2, 1], R[2, 2])
        yaw = math.atan2(R[1, 0], R[0, 0])
    return roll, pitch, yaw


def make_tf(R, t):
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = np.asarray(t, dtype=float).reshape(3)
    return T


# ---------------------------------------------------------------------------
# THE frame-convention boundary.  PX4 (NED/FRD) -> pipeline (ENU/FLU).
# ---------------------------------------------------------------------------

# Maps a vector expressed in NED to the same vector expressed in ENU.
# (n,e,d) -> (e,n,-d).  Self-inverse.
R_ENU_NED = np.array([[0.0, 1.0, 0.0],
                      [1.0, 0.0, 0.0],
                      [0.0, 0.0, -1.0]])

# Maps a vector expressed in FRD (body fwd-right-down) to FLU (fwd-left-up).
# Self-inverse.
R_FLU_FRD = np.array([[1.0, 0.0, 0.0],
                      [0.0, -1.0, 0.0],
                      [0.0, 0.0, -1.0]])


def px4_pose_to_enu_flu(pos_ned, q_ned_frd_wxyz):
    """The ONLY NED->ENU / FRD->FLU conversion in this pipeline.

    `pos_ned`         : (north, east, down) from vehicle_local_position
    `q_ned_frd_wxyz`  : vehicle_attitude.q, rotating FRD body -> NED earth

    Returns T_world_body as a 4x4, with world = PX4-local ENU and
    body = FLU (which is the frame the SDF camera extrinsics hang off).
    """
    n, e, d = pos_ned
    p_enu = np.array([e, n, -d])                       # ENU = (East, North, Up)

    R_ned_frd = quat_wxyz_to_matrix(q_ned_frd_wxyz)
    # Re-express the same physical rotation in ENU/FLU:
    #   R_enu_flu = R_ENU<-NED . R_NED<-FRD . R_FRD<-FLU
    R_enu_flu = R_ENU_NED @ R_ned_frd @ R_FLU_FRD

    return make_tf(R_enu_flu, p_enu)


# ---------------------------------------------------------------------------
# Camera extrinsics: T_body_optical, built in two explicit stages.
# ---------------------------------------------------------------------------

# Gazebo's camera-link convention is BODY-style: +X along the optical axis,
# +Y left, +Z up.  OpenCV/solvePnP is OPTICAL-style: +X right, +Y down,
# +Z forward.  This is the fixed rotation between them (REP-103), i.e.
# the columns are the optical axes expressed in the camera-link frame:
#     optical +X (right)   = camlink -Y
#     optical +Y (down)    = camlink -Z
#     optical +Z (forward) = camlink +X
R_CAMLINK_OPTICAL = np.array([[0.0, 0.0, 1.0],
                              [-1.0, 0.0, 0.0],
                              [0.0, -1.0, 0.0]])


def build_T_body_optical(xyz=CAM_XYZ_IN_BODY, rpy=CAM_RPY_IN_BODY):
    """T_body_optical from the SDF link pose + the optical-frame insertion.

    Kept as two multiplied stages so the reason for each is visible:
      T_body_camlink   -- verbatim from <pose relative_to="base_link">
      T_camlink_optical -- the convention fix that is easy to forget and is
                           diagnostic-checklist item #1 when the estimate
                           swings as the drone tilts.
    """
    T_body_camlink = make_tf(rpy_to_matrix(*rpy), xyz)
    T_camlink_optical = make_tf(R_CAMLINK_OPTICAL, (0.0, 0.0, 0.0))
    return T_body_camlink @ T_camlink_optical


# ---------------------------------------------------------------------------
# Intrinsics
# ---------------------------------------------------------------------------

def analytic_intrinsics(hfov=CAM_HFOV_RAD, width=CAM_WIDTH, height=CAM_HEIGHT):
    """Gazebo's camera is an exact pinhole, so K follows from the spec alone.

        fx = fy = (width/2) / tan(hfov/2)
        cx = width/2 ;  cy = height/2
    """
    fx = (width / 2.0) / math.tan(hfov / 2.0)
    K = np.array([[fx, 0.0, width / 2.0],
                  [0.0, fx, height / 2.0],
                  [0.0, 0.0, 1.0]])
    D = np.zeros((5, 1))                       # perfect pinhole -> no distortion
    return K, D


# ---------------------------------------------------------------------------
# Pose buffer -- the seam where real timestamp sync gets added later.
# ---------------------------------------------------------------------------

class ClockOffset:
    """Estimates the offset between the PX4 clock and the image (Gazebo) clock.

    These are NOT guaranteed to share an epoch, and nothing warns you when they
    do not. Measured on this rig: PX4 stamps in Unix-epoch microseconds
    (1.788e9 s) while the gz camera stamps sim-time-since-world-start (160 s)
    -- a gap of ~1.788 BILLION seconds. A nearest-neighbour pose lookup across
    that gap silently returns an arbitrary pose that can sit frozen for tens of
    seconds, which looks exactly like a transform bug downstream.

    Both streams are timestamped at the source and arrive at known local wall
    times, so for a pose sample (t_px4 seen at wall t_px4_rx) and an image
    (t_img seen at wall t_img_rx):

        offset ~= (t_px4 - t_px4_rx) - (t_img - t_img_rx)

    which cancels the epochs and leaves only the difference in transport
    latency (sub-ms here). A running median over many samples kills the jitter.
    `t_img + offset` is then directly comparable with PX4 stamps.
    """

    def __init__(self, maxlen=400, min_samples=20):
        self._s = deque(maxlen=maxlen)
        self._min = min_samples
        self.offset = None
        self.spread = None

    def update(self, t_px4, t_px4_rx, t_img, t_img_rx):
        self._s.append((t_px4 - t_px4_rx) - (t_img - t_img_rx))
        if len(self._s) >= self._min:
            a = np.fromiter(self._s, dtype=float)
            self.offset = float(np.median(a))
            # robust spread; if this is large the estimate is not trustworthy
            self.spread = float(np.percentile(a, 84) - np.percentile(a, 16))

    @property
    def ready(self):
        return self.offset is not None

    def to_px4_time(self, t_img):
        return t_img + self.offset


class PoseBuffer:
    """Time-indexed store of T_world_body.

    Today `lookup()` returns the nearest sample.  When the platform starts
    moving and sync begins to matter, replace the body of `lookup()` with
    lerp/slerp between the bracketing samples -- no caller changes.
    """

    def __init__(self, maxlen=2000):
        self._buf = deque(maxlen=maxlen)        # (t_sec, T 4x4)
        self._lock = threading.Lock()

    def add(self, t_sec, T):
        with self._lock:
            self._buf.append((t_sec, T))

    def lookup(self, t_sec):
        """Return (T, t_sample, dt) or None. `dt` = t_sample - t_query."""
        with self._lock:
            if not self._buf:
                return None
            best = min(self._buf, key=lambda e: abs(e[0] - t_sec))
        return best[1], best[0], best[0] - t_sec

    def __len__(self):
        with self._lock:
            return len(self._buf)


# ---------------------------------------------------------------------------
# Detection
# ---------------------------------------------------------------------------

def marker_object_points(size):
    """The 4 object points for SOLVEPNP_IPPE_SQUARE, built explicitly and
    centred on the marker origin, in the order cv2.aruco returns corners
    (top-left, top-right, bottom-right, bottom-left).

    Marker frame: +X right, +Y up, +Z out of the marker face.
    """
    h = size / 2.0
    return np.array([[-h,  h, 0.0],
                     [ h,  h, 0.0],
                     [ h, -h, 0.0],
                     [-h, -h, 0.0]], dtype=np.float64)


# solvePnP solver order.  IPPE_SQUARE is the planar-square-specific solver and
# is what we want, but a square marker has a genuine TWO-FOLD (mirror)
# ambiguity: two poses reproject to almost the same quad, one with the marker
# face towards the camera and one with it turned away.  Near fronto-parallel
# (i.e. exactly the nadir landing geometry) the two are nearly indistinguishable
# by reprojection error alone and OpenCV can:
#   * return the MIRROR branch  -> position ~ok but orientation 180 deg wrong, or
#   * go singular and return ok=True with a NaN rvec/tvec (~2.7% of exact-nadir
#     views, measured in test_transform_chain.py).
# So we enumerate BOTH branches with solvePnPGeneric and disambiguate on
# physics rather than trusting the solver's pick.
_PNP_FLAGS = (
    ("IPPE_SQUARE", cv2.SOLVEPNP_IPPE_SQUARE),
    ("IPPE", cv2.SOLVEPNP_IPPE),
    ("ITERATIVE", cv2.SOLVEPNP_ITERATIVE),
)


def solve_marker_pose(obj_points, img_points, K, D):
    """Return (rvec, tvec, solver_name) or None.

    A candidate pose is physically admissible only if:
      * rvec/tvec are finite                       (guards the NaN case above)
      * tvec[2] > 0                                (marker in front of the camera)
      * R_optical_marker[2, 2] < 0                 (the marker's +Z, which points
        out of its printed face, tilts back towards the camera -- we cannot see
        the front of a marker that faces away)
    Among the admissible candidates, the lowest reprojection error wins.
    """
    for name, flag in _PNP_FLAGS:
        try:
            n, rvecs, tvecs, errs = cv2.solvePnPGeneric(
                obj_points, img_points, K, D, flags=flag)
        except cv2.error:
            continue
        best = None
        for i in range(n):
            rvec = np.asarray(rvecs[i], dtype=np.float64).reshape(3, 1)
            tvec = np.asarray(tvecs[i], dtype=np.float64).reshape(3, 1)
            if not (np.all(np.isfinite(rvec)) and np.all(np.isfinite(tvec))):
                continue
            if tvec[2, 0] <= 0.0:
                continue
            R, _ = cv2.Rodrigues(rvec)
            if R[2, 2] >= 0.0:                 # mirror branch -- face turned away
                continue
            err = float(np.asarray(errs).reshape(-1)[i]) if errs is not None \
                else float("inf")
            if best is None or err < best[0]:
                best = (err, rvec, tvec)
        if best is not None:
            return best[1], best[2], name
    return None


def imgmsg_to_gray(msg):
    """Minimal cv_bridge replacement (cv_bridge is not needed and drops frames)."""
    enc = msg.encoding
    ch = {"rgb8": 3, "bgr8": 3, "rgba8": 4, "bgra8": 4, "mono8": 1}.get(enc)
    if ch is None:
        raise ValueError("unsupported encoding %r" % enc)
    buf = np.frombuffer(msg.data, dtype=np.uint8)
    expected = msg.height * msg.step
    if buf.size < expected:
        raise ValueError("short image buffer")
    img = buf[:expected].reshape(msg.height, msg.step)[:, :msg.width * ch]
    img = img.reshape(msg.height, msg.width, ch)
    if enc == "mono8":
        return img[:, :, 0]
    code = {"rgb8": cv2.COLOR_RGB2GRAY, "bgr8": cv2.COLOR_BGR2GRAY,
            "rgba8": cv2.COLOR_RGBA2GRAY, "bgra8": cv2.COLOR_BGRA2GRAY}[enc]
    return cv2.cvtColor(img, code)


CSV_FIELDS = [
    # timing
    "t_image", "t_pose", "dt_pose_image", "wall_time",
    # detection
    "marker_id", "reproj_err_px", "pnp_solver",
    # T_world_marker  (world = PX4 local ENU)
    "marker_x", "marker_y", "marker_z",
    "marker_qx", "marker_qy", "marker_qz", "marker_qw",
    "marker_roll_deg", "marker_pitch_deg", "marker_yaw_deg",
    # same thing in Gazebo world coords (only if --gz-spawn-pose given)
    "marker_gz_x", "marker_gz_y", "marker_gz_z",
    # T_world_body at that instant
    "drone_x", "drone_y", "drone_z",
    "drone_qx", "drone_qy", "drone_qz", "drone_qw",
    "drone_roll_deg", "drone_pitch_deg", "drone_yaw_deg",
    # marker in the camera optical frame (range diagnostics)
    "cam_x", "cam_y", "cam_z", "range_m",
    # --- simulator ground truth (blank unless --groundtruth-topic delivers) ---
    # Same chain, same instant, but built on the SIMULATOR's body pose instead
    # of the EKF's. On a GNSS-denied airframe the EKF dead-reckons on optical
    # flow and drifts metres, which lands in marker_* and reads exactly like a
    # transform bug. These columns are the drift-free reference to regress
    # against; the analysis prefers them when present.
    "gt_dt_pose_image",
    "gt_marker_x", "gt_marker_y", "gt_marker_z",
    "gt_marker_roll_deg", "gt_marker_pitch_deg", "gt_marker_yaw_deg",
    "gt_drone_x", "gt_drone_y", "gt_drone_z",
    "gt_drone_roll_deg", "gt_drone_pitch_deg", "gt_drone_yaw_deg",
    "gt_range_m",
    # raw pixel corners, in detector order
    "c0x", "c0y", "c1x", "c1y", "c2x", "c2y", "c3x", "c3y",
]


class ArucoWorldPoseNode(Node):

    def __init__(self, args):
        super().__init__("aruco_world_pose")
        self.args = args

        self.K, self.D = analytic_intrinsics(args.hfov, args.width, args.height)
        self.get_logger().info(
            "analytic K: fx=fy=%.4f cx=%.1f cy=%.1f  (hfov=%.4f rad, %dx%d)"
            % (self.K[0, 0], self.K[0, 2], self.K[1, 2],
               args.hfov, args.width, args.height))
        self.get_logger().info(
            "marker size = %.6f m  (box %.3f m x black fraction %.4f)"
            % (args.marker_size, MARKER_BOX_SIZE, MARKER_TEXTURE_BLACK_FRAC))

        self.T_body_optical = build_T_body_optical(
            tuple(args.cam_xyz), tuple(args.cam_rpy))
        self.get_logger().info(
            "T_body_optical:\n%s"
            % np.array2string(self.T_body_optical, precision=4, suppress_small=True))

        dictionary = cv2.aruco.getPredefinedDictionary(
            getattr(cv2.aruco, args.dictionary))
        params = cv2.aruco.DetectorParameters()
        # Sub-pixel refinement: the difference between ~1 px and ~0.1 px corner
        # noise is the difference between cm and mm at these ranges.  This is
        # diagnostic-checklist item #4 -- tune here before touching transforms.
        params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        params.cornerRefinementWinSize = 5
        params.cornerRefinementMaxIterations = 50
        params.cornerRefinementMinAccuracy = 0.01
        self.detector = cv2.aruco.ArucoDetector(dictionary, params)
        self.obj_points = marker_object_points(args.marker_size)

        self.pose_buf = PoseBuffer()
        self._last_att = None          # (t_sec, q_wxyz)
        self._last_pose_stamp = None   # (t_px4_sec, wall_rx_sec)
        self.clock = ClockOffset()
        self._clock_logged = False
        self._info_checked = False
        self._n_frames = 0
        self._n_det = 0
        self._n_nopose = 0
        self._n_pnp_fallback = 0
        self._n_pnp_fail = 0
        self._n_reject_noatt = 0
        self._n_reject_invalid = 0
        self._n_stale = 0
        self._last_stat = time.time()
        self._last_buf = 0
        self._last_flush = 0.0

        # --- CSV ---
        # Never silently clobber a previous run's data: restarting the logger
        # used to truncate the file the analysis was about to read.
        if os.path.exists(args.csv) and os.path.getsize(args.csv) > 0:
            bak = "%s.%s.bak" % (args.csv, time.strftime("%Y%m%d-%H%M%S"))
            os.rename(args.csv, bak)
            self.get_logger().warn("existing %s moved aside to %s"
                                   % (args.csv, bak))
        self.csv_file = open(args.csv, "w", newline="")
        self.csv = csv.DictWriter(self.csv_file, fieldnames=CSV_FIELDS)
        self.csv.writeheader()
        self.csv_file.flush()      # so the file is never a confusing 0 bytes

        # --- QoS: must mirror fast_camera_bridge.py exactly or nothing arrives ---
        img_qos = QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT,
                             history=HistoryPolicy.KEEP_LAST, depth=1)
        info_qos = QoSProfile(reliability=ReliabilityPolicy.RELIABLE,
                              durability=DurabilityPolicy.TRANSIENT_LOCAL,
                              history=HistoryPolicy.KEEP_LAST, depth=1)
        # PX4 uXRCE-DDS publishes BEST_EFFORT / TRANSIENT_LOCAL.
        px4_qos = QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT,
                             durability=DurabilityPolicy.TRANSIENT_LOCAL,
                             history=HistoryPolicy.KEEP_LAST, depth=5)

        self.create_subscription(Image, args.image_topic, self.on_image, img_qos)
        self.create_subscription(CameraInfo, args.info_topic, self.on_info, info_qos)

        # PX4 versions its DDS topic names per firmware build, so resolve them
        # against the live graph instead of trusting dds_topics.yaml.
        att_topic = args.attitude_topic or px4_topics.resolve(
            self, "/fmu/out/vehicle_attitude")
        pos_topic = args.local_position_topic or px4_topics.resolve(
            self, "/fmu/out/vehicle_local_position", timeout=3.0)
        odom_topic = args.odometry_topic or px4_topics.resolve(
            self, "/fmu/out/vehicle_odometry", timeout=3.0)
        self._pos_topic, self._att_topic = pos_topic, att_topic
        self._odom_topic = odom_topic
        self._t0 = time.time()
        self._warned_silent = False
        # Preferred pose source. vehicle_odometry carries position AND
        # attitude under ONE timestamp_sample, so it needs no pairing between
        # two independently-arriving topics and cannot go half-stale.
        # local_position + attitude is the fallback.
        self._source = args.pose_source
        self._n_odom = 0
        self._n_locpos = 0
        self._switched = False
        self.get_logger().info(
            "pose source '%s' (odom=%s, locpos=%s + %s)"
            % (self._source, odom_topic, pos_topic, att_topic))
        self.create_subscription(VehicleOdometry, odom_topic,
                                 self.on_odometry, px4_qos)
        self.create_subscription(VehicleAttitude, att_topic,
                                 self.on_attitude, px4_qos)
        self.create_subscription(VehicleLocalPosition, pos_topic,
                                 self.on_local_position, px4_qos)

        # --- simulator ground truth -------------------------------------
        # Gazebo's OdometryPublisher is already ENU/FLU, so nothing here goes
        # through px4_pose_to_enu_flu(): that stays the one and only NED->ENU
        # boundary. Kept in its own buffer so a missing/late truth stream can
        # never disturb the primary estimate path.
        self.gt_buf = PoseBuffer()
        self._gt_body_offset = np.array(args.gt_body_offset, dtype=float)
        self._n_gt = 0
        self._n_gt_paired = 0
        if args.groundtruth_topic:
            gt_qos = QoSProfile(reliability=ReliabilityPolicy.RELIABLE,
                                history=HistoryPolicy.KEEP_LAST, depth=10)
            self.create_subscription(Odometry, args.groundtruth_topic,
                                     self.on_groundtruth, gt_qos)
            self.get_logger().info("ground-truth pose from %s (reference for "
                                   "the drift regression)" % args.groundtruth_topic)
        else:
            self.get_logger().warn(
                "no ground-truth topic: the drift regression will fall back to "
                "the EKF pose, which on this airframe drifts and can read as a "
                "transform bug")

        self.create_timer(5.0, self.on_stats)
        self.get_logger().info("logging to %s" % os.path.abspath(args.csv))

    # -- camera_info cross-check ------------------------------------------
    def on_info(self, msg):
        if self._info_checked:
            return
        self._info_checked = True
        k = np.array(msg.k).reshape(3, 3)
        fx_a, fy_a = self.K[0, 0], self.K[1, 1]
        cx_a, cy_a = self.K[0, 2], self.K[1, 2]
        fx_p, fy_p, cx_p, cy_p = k[0, 0], k[1, 1], k[0, 2], k[1, 2]
        self.get_logger().info(
            "camera_info: fx=%.4f fy=%.4f cx=%.2f cy=%.2f  %dx%d"
            % (fx_p, fy_p, cx_p, cy_p, msg.width, msg.height))

        tol = self.args.intrinsics_tol
        bad = []
        if msg.width != self.args.width or msg.height != self.args.height:
            bad.append("resolution %dx%d vs analytic %dx%d"
                       % (msg.width, msg.height, self.args.width, self.args.height))
        for name, a, p in (("fx", fx_a, fx_p), ("fy", fy_a, fy_p),
                           ("cx", cx_a, cx_p), ("cy", cy_a, cy_p)):
            if abs(a - p) > tol:
                bad.append("%s analytic=%.4f published=%.4f (d=%.4f)"
                           % (name, a, p, a - p))
        d = np.array(msg.d) if len(msg.d) else np.zeros(5)
        if np.any(np.abs(d) > 1e-9):
            bad.append("camera_info reports non-zero distortion %s -- "
                       "Gazebo pinhole assumption broken" % d.tolist())

        if bad:
            # Flag loudly rather than silently trusting either source.
            self.get_logger().error(
                "INTRINSICS MISMATCH (analytic vs camera_info): %s" % "; ".join(bad))
            if self.args.use_camera_info:
                self.K = k
                self.get_logger().warn("using PUBLISHED K (--use-camera-info)")
            else:
                self.get_logger().warn(
                    "continuing with ANALYTIC K; pass --use-camera-info to "
                    "switch, but fix the discrepancy -- a wrong K shows up as "
                    "a height-correlated bias.")
        else:
            self.get_logger().info(
                "intrinsics cross-check OK (all within %.3f px, D == 0)" % tol)

    # -- PX4 pose ----------------------------------------------------------
    def on_attitude(self, msg):
        self._last_att = (msg.timestamp * 1e-6, list(msg.q))

    def on_local_position(self, msg):
        self._n_locpos += 1
        if self._source != "local_position":
            return
        if self._last_att is None:
            self._n_reject_noatt += 1
            return
        if not (msg.xy_valid and msg.z_valid):
            self._n_reject_invalid += 1
            return
        _, q = self._last_att
        T = px4_pose_to_enu_flu((msg.x, msg.y, msg.z), q)
        # Use timestamp_sample (when the data was measured) rather than
        # timestamp (when it was published) -- it is the one that lines up
        # with the image capture instant.
        ts = (msg.timestamp_sample or msg.timestamp) * 1e-6
        self.pose_buf.add(ts, T)
        self._last_pose_stamp = (ts, time.time())

    def on_odometry(self, msg):
        self._n_odom += 1
        if self._source != "odometry":
            return
        if msg.pose_frame != VehicleOdometry.POSE_FRAME_NED:
            self._n_reject_invalid += 1
            return
        p = msg.position
        q = msg.q
        if not (np.all(np.isfinite(p)) and np.all(np.isfinite(q))):
            self._n_reject_invalid += 1
            return
        T = px4_pose_to_enu_flu((p[0], p[1], p[2]), q)
        ts = (msg.timestamp_sample or msg.timestamp) * 1e-6
        self.pose_buf.add(ts, T)
        self._last_pose_stamp = (ts, time.time())

    def on_groundtruth(self, msg):
        """Simulator truth. Already ENU/FLU -- no frame conversion here.

        Gazebo's OdometryPublisher reports the COMPOSED MODEL ORIGIN, and for
        this airframe that is not base_link: x500_base carries
        `<pose>0 0 .25</pose>` and is pulled in with merge='true', so base_link
        sits 0.25 m above the model frame. Every other frame here (camera
        extrinsics, lidar, flow) is referenced to base_link, so the raw stream
        is a quarter-metre low. Left uncorrected that shows up twice: as a
        constant z error, and -- because the lever swings with the airframe --
        as a *false* roll/pitch correlation that the drift test reports as
        "rotation part of T_body_cam is wrong". Measured against the SDF marker
        and the solvePnP range on two independent flights: -0.253 and -0.256 m.
        The plugin ignores <robot_base_frame>, so the correction is applied here.
        """
        self._n_gt += 1
        p = msg.pose.pose.position
        q = msg.pose.pose.orientation
        pos = (p.x, p.y, p.z)
        quat = (q.x, q.y, q.z, q.w)
        if not (all(math.isfinite(v) for v in pos)
                and all(math.isfinite(v) for v in quat)):
            return
        # quat_wxyz_to_matrix takes (w,x,y,z); ROS carries (x,y,z,w).
        R = quat_wxyz_to_matrix((q.w, q.x, q.y, q.z))
        # Body-frame offset, so it rotates with the airframe.
        T = make_tf(R, np.array(pos) + R @ self._gt_body_offset)
        ts = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        self.gt_buf.add(ts, T)

    # -- image -------------------------------------------------------------
    def on_image(self, msg):
        self._n_frames += 1
        t_image = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9

        try:
            gray = imgmsg_to_gray(msg)
        except ValueError as exc:
            self.get_logger().warn("image decode: %s" % exc, throttle_duration_sec=5.0)
            return

        # Track the PX4<->image clock relationship on EVERY frame, detected or
        # not, so the estimate is warm before the first detection.
        if self._last_pose_stamp is not None:
            t_px4, t_px4_rx = self._last_pose_stamp
            self.clock.update(t_px4, t_px4_rx, t_image, time.time())
            if self.clock.ready and not self._clock_logged:
                self._clock_logged = True
                if abs(self.clock.offset) < 1.0:
                    self.get_logger().info(
                        "PX4 and image clocks share an epoch "
                        "(offset %+.4f s, spread %.4f s)"
                        % (self.clock.offset, self.clock.spread))
                else:
                    self.get_logger().warn(
                        "PX4 and image clocks are on DIFFERENT epochs: offset "
                        "%+.3f s (spread %.4f s). PX4 stamps look like Unix "
                        "epoch, gz image stamps like sim-time-since-start. "
                        "Correcting every lookup by this offset."
                        % (self.clock.offset, self.clock.spread))

        corners, ids, _ = self.detector.detectMarkers(gray)
        if ids is None or len(ids) == 0:
            return

        if not self.clock.ready:
            self._n_nopose += 1
            self.get_logger().warn(
                "clock offset not yet estimated (need %d frame/pose pairs); "
                "dropping detection" % self.clock._min,
                throttle_duration_sec=5.0)
            return

        # NOT "use the latest pose": look the pose up by the image timestamp,
        # mapped into the PX4 clock. For this static-marker task the buffer
        # returns the nearest sample; the call site is already correct for
        # interpolated lookup later.
        found = self.pose_buf.lookup(self.clock.to_px4_time(t_image))
        if found is None:
            self._n_nopose += 1
            self.get_logger().warn("no PX4 pose buffered yet; dropping detection",
                                   throttle_duration_sec=5.0)
            return
        T_world_body, t_pose, dt = found
        if abs(dt) > self.args.max_pose_dt:
            self._n_stale += 1
            self.get_logger().warn(
                "STALE POSE: nearest is %.3f s from the image (limit %.3f). "
                "The pose stream is not keeping up with the camera -- fix that "
                "before trusting any output. See the rate line below."
                % (dt, self.args.max_pose_dt),
                throttle_duration_sec=5.0)
            return

        for cid, quad in zip(ids.flatten(), corners):
            if self.args.marker_ids and int(cid) not in self.args.marker_ids:
                continue
            self._process(int(cid), quad.reshape(4, 2).astype(np.float64),
                          T_world_body, t_image, t_pose, dt)

    def _process(self, marker_id, img_pts, T_world_body, t_image, t_pose, dt):
        # IPPE_SQUARE is the planar-marker-specific solver.  estimatePoseSingle-
        # Markers is gone in OpenCV >= 4.7 and is not used anywhere here.
        solved = solve_marker_pose(self.obj_points, img_pts, self.K, self.D)
        if solved is None:
            self._n_pnp_fail += 1
            return
        rvec, tvec, solver_name = solved
        if solver_name != _PNP_FLAGS[0][0]:
            self._n_pnp_fallback += 1
            self.get_logger().warn(
                "IPPE_SQUARE returned a non-finite pose (fronto-parallel "
                "degeneracy); fell back to %s" % solver_name,
                throttle_duration_sec=10.0)

        proj, _ = cv2.projectPoints(self.obj_points, rvec, tvec, self.K, self.D)
        reproj = float(np.sqrt(np.mean(np.sum(
            (proj.reshape(4, 2) - img_pts) ** 2, axis=1))))
        if reproj > self.args.max_reproj:
            self.get_logger().warn("reproj %.2f px > %.2f, dropping"
                                   % (reproj, self.args.max_reproj),
                                   throttle_duration_sec=5.0)
            return

        R_opt_marker, _ = cv2.Rodrigues(rvec)
        T_optical_marker = make_tf(R_opt_marker, tvec.reshape(3))

        # --- the chain ---
        T_world_marker = T_world_body @ self.T_body_optical @ T_optical_marker

        mp = T_world_marker[:3, 3]
        mq = matrix_to_quat_xyzw(T_world_marker[:3, :3])
        mr, mpi, my = matrix_to_rpy(T_world_marker[:3, :3])

        dp = T_world_body[:3, 3]
        dq = matrix_to_quat_xyzw(T_world_body[:3, :3])
        dr, dpi, dy = matrix_to_rpy(T_world_body[:3, :3])

        cam = T_optical_marker[:3, 3]

        row = {
            "t_image": "%.6f" % t_image,
            "t_pose": "%.6f" % t_pose,
            "dt_pose_image": "%.6f" % dt,
            "wall_time": "%.6f" % (self.get_clock().now().nanoseconds * 1e-9),
            "marker_id": marker_id,
            "reproj_err_px": "%.4f" % reproj,
            "pnp_solver": solver_name,
            "marker_x": "%.6f" % mp[0], "marker_y": "%.6f" % mp[1],
            "marker_z": "%.6f" % mp[2],
            "marker_qx": "%.6f" % mq[0], "marker_qy": "%.6f" % mq[1],
            "marker_qz": "%.6f" % mq[2], "marker_qw": "%.6f" % mq[3],
            "marker_roll_deg": "%.4f" % math.degrees(mr),
            "marker_pitch_deg": "%.4f" % math.degrees(mpi),
            "marker_yaw_deg": "%.4f" % math.degrees(my),
            "drone_x": "%.6f" % dp[0], "drone_y": "%.6f" % dp[1],
            "drone_z": "%.6f" % dp[2],
            "drone_qx": "%.6f" % dq[0], "drone_qy": "%.6f" % dq[1],
            "drone_qz": "%.6f" % dq[2], "drone_qw": "%.6f" % dq[3],
            "drone_roll_deg": "%.4f" % math.degrees(dr),
            "drone_pitch_deg": "%.4f" % math.degrees(dpi),
            "drone_yaw_deg": "%.4f" % math.degrees(dy),
            "cam_x": "%.6f" % cam[0], "cam_y": "%.6f" % cam[1],
            "cam_z": "%.6f" % cam[2],
            "range_m": "%.6f" % float(np.linalg.norm(cam)),
        }
        # --- same chain, simulator body pose ---------------------------
        # gz odometry and the gz image header share the sim-time epoch, so this
        # lookup needs NO clock offset -- unlike the PX4 one above.
        gt_keys = ("gt_dt_pose_image", "gt_marker_x", "gt_marker_y", "gt_marker_z",
                   "gt_marker_roll_deg", "gt_marker_pitch_deg", "gt_marker_yaw_deg",
                   "gt_drone_x", "gt_drone_y", "gt_drone_z", "gt_drone_roll_deg",
                   "gt_drone_pitch_deg", "gt_drone_yaw_deg", "gt_range_m")
        gt_found = self.gt_buf.lookup(t_image) if len(self.gt_buf) else None
        if gt_found is not None and abs(gt_found[2]) <= self.args.max_pose_dt:
            T_world_body_gt, _, gt_dt = gt_found
            T_world_marker_gt = (T_world_body_gt @ self.T_body_optical
                                 @ T_optical_marker)
            gp = T_world_marker_gt[:3, 3]
            gmr, gmp, gmy = matrix_to_rpy(T_world_marker_gt[:3, :3])
            gdp = T_world_body_gt[:3, 3]
            gdr, gdpi, gdy = matrix_to_rpy(T_world_body_gt[:3, :3])
            row.update({
                "gt_dt_pose_image": "%.6f" % gt_dt,
                "gt_marker_x": "%.6f" % gp[0], "gt_marker_y": "%.6f" % gp[1],
                "gt_marker_z": "%.6f" % gp[2],
                "gt_marker_roll_deg": "%.4f" % math.degrees(gmr),
                "gt_marker_pitch_deg": "%.4f" % math.degrees(gmp),
                "gt_marker_yaw_deg": "%.4f" % math.degrees(gmy),
                "gt_drone_x": "%.6f" % gdp[0], "gt_drone_y": "%.6f" % gdp[1],
                "gt_drone_z": "%.6f" % gdp[2],
                "gt_drone_roll_deg": "%.4f" % math.degrees(gdr),
                "gt_drone_pitch_deg": "%.4f" % math.degrees(gdpi),
                "gt_drone_yaw_deg": "%.4f" % math.degrees(gdy),
                "gt_range_m": "%.6f" % float(np.linalg.norm(cam)),
            })
            self._n_gt_paired += 1
        else:
            for k in gt_keys:
                row[k] = ""

        if self.args.gz_spawn_pose is not None:
            sx, sy, sz = self.args.gz_spawn_pose
            row["marker_gz_x"] = "%.6f" % (mp[0] + sx)
            row["marker_gz_y"] = "%.6f" % (mp[1] + sy)
            row["marker_gz_z"] = "%.6f" % (mp[2] + sz)
        else:
            row["marker_gz_x"] = row["marker_gz_y"] = row["marker_gz_z"] = ""
        for i in range(4):
            row["c%dx" % i] = "%.3f" % img_pts[i, 0]
            row["c%dy" % i] = "%.3f" % img_pts[i, 1]

        self.csv.writerow(row)
        self._n_det += 1
        now = time.time()
        if self._n_det % 20 == 0 or now - self._last_flush > 2.0:
            self.csv_file.flush()
            self._last_flush = now

    def on_stats(self):
        # A topic can have a publisher and still deliver nothing (message-hash
        # mismatch); say so explicitly instead of just sitting at zero.
        if not self._warned_silent:
            el = time.time() - self._t0
            a = px4_topics.warn_if_silent(self, self._pos_topic,
                                          len(self.pose_buf) > 0, el)
            b = px4_topics.warn_if_silent(self, self._att_topic,
                                          self._last_att is not None, el)
            self._warned_silent = a or b
        now = time.time()
        el = max(now - self._last_stat, 1e-6)
        added = len(self.pose_buf) - self._last_buf
        pose_hz = added / el if len(self.pose_buf) < self.pose_buf._buf.maxlen else -1
        self._last_stat, self._last_buf = now, len(self.pose_buf)
        tot = max(now - self._t0, 1e-6)
        self.get_logger().info(
            "frames=%d det=%d stale_pose_drops=%d no_pose=%d pnp_fb=%d "
            "pnp_fail=%d | pose_buf=%d (~%.1f Hz) | rx: odom=%.1f Hz "
            "locpos=%.1f Hz gt=%.1f Hz | rejects: no_att=%d invalid=%d "
            "| gt_paired=%d/%d"
            % (self._n_frames, self._n_det, self._n_stale, self._n_nopose,
               self._n_pnp_fallback, self._n_pnp_fail, len(self.pose_buf),
               pose_hz, self._n_odom / tot, self._n_locpos / tot,
               self._n_gt / tot,
               self._n_reject_noatt, self._n_reject_invalid,
               self._n_gt_paired, self._n_det))
        if self.clock.ready:
            self.get_logger().info(
                "clock offset px4-image = %+.4f s (spread %.4f s)"
                % (self.clock.offset, self.clock.spread))

        # A pose stream slower than the camera guarantees stale lookups and
        # silently poisons every estimate, so shout about it rather than
        # burying it in a counter.
        if pose_hz >= 0 and pose_hz < self.args.min_pose_hz and tot > 8.0:
            self.get_logger().error(
                "POSE RATE %.1f Hz is below --min-pose-hz %.1f. Estimates will "
                "be built on stale poses and the drift analysis will be "
                "meaningless. rx rates: odometry=%.1f Hz, local_position=%.1f Hz"
                % (pose_hz, self.args.min_pose_hz,
                   self._n_odom / tot, self._n_locpos / tot))
            # Auto-switch to whichever source is actually delivering.
            if not self._switched and tot > 10.0:
                if self._source == "odometry" and self._n_locpos > self._n_odom * 2:
                    self._source, self._switched = "local_position", True
                elif self._source == "local_position" and self._n_odom > self._n_locpos * 2:
                    self._source, self._switched = "odometry", True
                if self._switched:
                    self.get_logger().warn(
                        "switching pose source to '%s' (it is delivering "
                        "more messages)" % self._source)

    def destroy_node(self):
        try:
            self.csv_file.flush()
            self.csv_file.close()
        except Exception:
            pass
        super().destroy_node()


def parse_args(argv):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--image-topic", default="/drone/camera/down/image_raw")
    p.add_argument("--info-topic", default="/drone/camera/down/camera_info")
    p.add_argument("--local-position-topic", default=None,
                   help="override; default auto-detects "
                        "/fmu/out/vehicle_local_position[_vN]")
    p.add_argument("--attitude-topic", default=None,
                   help="override; default auto-detects "
                        "/fmu/out/vehicle_attitude[_vN]")
    p.add_argument("--csv", default="marker_log.csv")
    p.add_argument("--dictionary", default=ARUCO_DICT_NAME,
                   help="ArUco dictionary; the imav2026_scaled textures are "
                        "DICT_4X4_50 (verified by decoding the .jpg files)")
    p.add_argument("--marker-ids", type=int, nargs="*", default=[0],
                   help="ids to log; empty = log every detected marker")
    p.add_argument("--marker-size", type=float, default=MARKER_SIZE,
                   help="side of the BLACK square in metres (default %.6f, "
                        "= 0.88 box * 800/960 texture)" % MARKER_SIZE)
    p.add_argument("--hfov", type=float, default=CAM_HFOV_RAD)
    p.add_argument("--width", type=int, default=CAM_WIDTH)
    p.add_argument("--height", type=int, default=CAM_HEIGHT)
    p.add_argument("--cam-xyz", type=float, nargs=3, default=list(CAM_XYZ_IN_BODY))
    p.add_argument("--cam-rpy", type=float, nargs=3, default=list(CAM_RPY_IN_BODY))
    p.add_argument("--gz-spawn-pose", type=float, nargs=3, default=None,
                   metavar=("X", "Y", "Z"),
                   help="Gazebo world pose the drone spawned at (PX4_GZ_MODEL_POSE). "
                        "PX4's local origin sits here, so adding it converts the "
                        "estimate into Gazebo world coords for an absolute check. "
                        "For this scenario: -4.4 -14.3 0.15")
    p.add_argument("--intrinsics-tol", type=float, default=0.5,
                   help="px tolerance for the camera_info cross-check")
    p.add_argument("--use-camera-info", action="store_true",
                   help="on mismatch, prefer the published K over the analytic one")
    p.add_argument("--max-reproj", type=float, default=5.0)
    p.add_argument("--max-pose-dt", type=float, default=0.05,
                   help="reject a detection if the nearest pose is further away "
                        "than this many seconds. Was 0.5, which was far too "
                        "loose: at 4 m range a 0.5 s stale pose during a turn "
                        "moves the estimate by tens of cm, silently.")
    p.add_argument("--pose-source", default="odometry",
                   choices=["odometry", "local_position"],
                   help="vehicle_odometry carries position+attitude under one "
                        "timestamp_sample (preferred); local_position pairs two "
                        "topics and can go half-stale")
    p.add_argument("--odometry-topic", default=None,
                   help="override; default auto-detects "
                        "/fmu/out/vehicle_odometry[_vN]")
    p.add_argument("--groundtruth-topic", default="/drone/ground_truth/odom",
                   help="simulator ground-truth odometry (nav_msgs/Odometry, "
                        "ENU/FLU, from fast_camera_bridge.py). Drift-free "
                        "reference for the drift regression. Pass '' to disable.")
    p.add_argument("--gt-body-offset", type=float, nargs=3,
                   default=[0.0, 0.0, 0.25],
                   help="body-frame offset from the pose the ground-truth "
                        "publisher reports (the composed MODEL origin) to "
                        "base_link. Default 0 0 0.25 is x500_base's own "
                        "<pose> tag. Pass 0 0 0 for a model without it.")
    p.add_argument("--min-pose-hz", type=float, default=10.0,
                   help="error loudly if the pose stream is slower than this")
    return p.parse_args(argv)


def main():
    args = parse_args(rclpy.utilities.remove_ros_args(sys.argv)[1:])
    rclpy.init()
    node = ArucoWorldPoseNode(args)
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        node.get_logger().info("wrote %d detections to %s"
                               % (node._n_det, os.path.abspath(args.csv)))
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
