#!/usr/bin/env python3
"""
Offline self-test of the transform chain in aruco_world_pose_node.py.

Renders the REAL aruco_marker_0.jpg texture from synthetic drone poses
(with roll/pitch/yaw/lateral/height excitation), runs the REAL detector and
the REAL chain, and checks the recovered marker world pose matches the one
that was rendered.  Needs no ROS, no Gazebo and no PX4 -- so a convention bug
is caught in a second instead of after a 5-minute flight.

    python3 test_transform_chain.py
"""
import math
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from aruco_world_pose_node import (  # noqa: E402
    GT_MARKER_GZ, MARKER_SIZE, R_ENU_NED, R_FLU_FRD, analytic_intrinsics,
    build_T_body_optical, make_tf, marker_object_points, matrix_to_quat_xyzw,
    matrix_to_rpy, px4_pose_to_enu_flu, quat_wxyz_to_matrix, rpy_to_matrix,
    solve_marker_pose)

# Resolve the marker texture from the environment rather than hardcoding a
# developer's home directory: $ARUCO_TEXTURE wins, then $PX4_DIR, then the
# usual clone location. Keeps the test runnable on any machine.
_TEX_REL = "Tools/simulation/gz/worlds/materials/textures/aruco_marker_0.jpg"
TEXTURE = os.environ.get("ARUCO_TEXTURE") or os.path.join(
    os.environ.get("PX4_DIR", os.path.expanduser("~/PX4-Autopilot")), _TEX_REL)
W, H = 1280, 720
FAIL = []


def check(name, ok, detail=""):
    print("  [%s] %s%s" % ("PASS" if ok else "FAIL", name,
                           ("  -- " + detail) if detail else ""))
    if not ok:
        FAIL.append(name)


def quat_from_rpy_wxyz(r, p, y):
    R = rpy_to_matrix(r, p, y)
    x, yq, z, w = matrix_to_quat_xyzw(R)
    return [w, x, yq, z]


# ---------------------------------------------------------------- unit checks
def test_rotation_helpers():
    print("\n== rotation helpers ==")
    for _ in range(200):
        r, p, y = np.random.uniform(-1.2, 1.2, 3)
        R = rpy_to_matrix(r, p, y)
        check_ok = np.allclose(R @ R.T, np.eye(3), atol=1e-12)
        if not check_ok:
            check("rpy_to_matrix orthonormal", False)
            return
        rr, pp, yy = matrix_to_rpy(R)
        if not np.allclose(rpy_to_matrix(rr, pp, yy), R, atol=1e-9):
            check("matrix_to_rpy round-trip", False)
            return
        x, yq, z, w = matrix_to_quat_xyzw(R)
        if not np.allclose(quat_wxyz_to_matrix([w, x, yq, z]), R, atol=1e-9):
            check("quat round-trip", False)
            return
    check("rpy/quat/matrix round-trips (200 random)", True)
    check("R_ENU_NED and R_FLU_FRD are self-inverse involutions",
          np.allclose(R_ENU_NED @ R_ENU_NED, np.eye(3))
          and np.allclose(R_FLU_FRD @ R_FLU_FRD, np.eye(3)))


def test_ned_enu_boundary():
    print("\n== NED/FRD -> ENU/FLU boundary ==")
    # Level, heading north. NED (n,e,d)=(1,2,-3) -> ENU (e,n,u)=(2,1,3).
    T = px4_pose_to_enu_flu((1.0, 2.0, -3.0), [1.0, 0.0, 0.0, 0.0])
    check("position NED->ENU", np.allclose(T[:3, 3], [2.0, 1.0, 3.0]),
          "got %s" % T[:3, 3].round(3).tolist())
    # Level & north-facing in NED => in ENU/FLU the body +X (forward) must
    # point East-North... specifically north = ENU +Y.
    fwd = T[:3, :3] @ np.array([1.0, 0.0, 0.0])
    up = T[:3, :3] @ np.array([0.0, 0.0, 1.0])
    check("heading north -> body +X is ENU +Y (north)",
          np.allclose(fwd, [0, 1, 0], atol=1e-9), "got %s" % fwd.round(3).tolist())
    check("level -> body +Z is ENU +Z (up)",
          np.allclose(up, [0, 0, 1], atol=1e-9), "got %s" % up.round(3).tolist())

    # Yaw +90 deg in NED = turn right = face East. In ENU that is +X.
    q = quat_from_rpy_wxyz(0, 0, math.pi / 2)      # NED yaw
    T = px4_pose_to_enu_flu((0, 0, 0), q)
    fwd = T[:3, :3] @ np.array([1.0, 0.0, 0.0])
    check("NED yaw +90 (east) -> body +X is ENU +X (east)",
          np.allclose(fwd, [1, 0, 0], atol=1e-9), "got %s" % fwd.round(3).tolist())

    # Aerospace/PX4 convention: POSITIVE pitch = nose up.  (Body +X in NED is
    # column 0 of Rz Ry Rx = (cos p cos y, cos p sin y, -sin p); NED z is Down,
    # so p > 0 gives a negative Down component, i.e. up.)
    q = quat_from_rpy_wxyz(0, 0.3, 0)
    T = px4_pose_to_enu_flu((0, 0, 0), q)
    fwd = T[:3, :3] @ np.array([1.0, 0.0, 0.0])
    check("NED pitch +0.3 (nose up) -> body +X gains ENU +Z", fwd[2] > 0.2,
          "fwd=%s" % fwd.round(3).tolist())
    q = quat_from_rpy_wxyz(0, -0.3, 0)
    fwd = px4_pose_to_enu_flu((0, 0, 0), q)[:3, :3] @ np.array([1.0, 0.0, 0.0])
    check("NED pitch -0.3 (nose down) -> body +X loses ENU +Z", fwd[2] < -0.2,
          "fwd=%s" % fwd.round(3).tolist())

    # Roll right in NED (+roll) must tip body +Y (left) upward... no: rolling
    # right drops the right wing, so body +Y (LEFT, in FLU) goes UP.
    q = quat_from_rpy_wxyz(0.3, 0, 0)
    T = px4_pose_to_enu_flu((0, 0, 0), q)
    left = T[:3, :3] @ np.array([0.0, 1.0, 0.0])
    check("NED roll +0.3 (right wing down) -> body +Y (left) gains ENU +Z",
          left[2] > 0.2, "left=%s" % left.round(3).tolist())


def test_extrinsics():
    print("\n== camera extrinsics ==")
    T = build_T_body_optical()
    R = T[:3, :3]
    check("camera sits 5 cm below body origin",
          np.allclose(T[:3, 3], [0, 0, -0.05]), "got %s" % T[:3, 3].tolist())
    check("optical +Z (view direction) is body -Z (down)",
          np.allclose(R @ [0, 0, 1], [0, 0, -1], atol=1e-4),
          "got %s" % (R @ [0, 0, 1]).round(4).tolist())
    check("optical +X (image right) is body -Y (right)",
          np.allclose(R @ [1, 0, 0], [0, -1, 0], atol=1e-4),
          "got %s" % (R @ [1, 0, 0]).round(4).tolist())
    check("optical +Y (image down) is body -X (aft)",
          np.allclose(R @ [0, 1, 0], [-1, 0, 0], atol=1e-4),
          "got %s" % (R @ [0, 1, 0]).round(4).tolist())
    check("rotation is orthonormal", np.allclose(R @ R.T, np.eye(3), atol=1e-7))


# ------------------------------------------------------- full render + solve
def render(T_world_body, T_world_marker, K, tex, marker_size):
    """Render the marker texture as the down-camera would see it.

    Independent of the node's chain: it composes the forward projection
    directly, so agreeing with the node is a real check, not a tautology.
    """
    T_body_optical = build_T_body_optical()
    T_world_optical = T_world_body @ T_body_optical
    T_optical_marker = np.linalg.inv(T_world_optical) @ T_world_marker

    # Texture spans the full 0.88 m box; the black square is `marker_size`.
    box = marker_size / (800.0 / 960.0)
    h = box / 2.0
    # marker frame: +X right, +Y up, +Z out of face
    obj = np.array([[-h, h, 0], [h, h, 0], [h, -h, 0], [-h, -h, 0]], np.float64)
    R = T_optical_marker[:3, :3]
    t = T_optical_marker[:3, 3]
    cam = (R @ obj.T).T + t
    if np.any(cam[:, 2] < 0.2):
        return None
    px = (K @ cam.T).T
    px = px[:, :2] / px[:, 2:3]
    if px.min() < -4000 or px.max() > 8000:
        return None

    th, tw = tex.shape[:2]
    src = np.array([[0, 0], [tw - 1, 0], [tw - 1, th - 1], [0, th - 1]], np.float32)
    M = cv2.getPerspectiveTransform(src, px.astype(np.float32))
    img = np.full((H, W), 128, np.uint8)
    cv2.warpPerspective(tex, M, (W, H), dst=img,
                        flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_TRANSPARENT)
    return img


def test_end_to_end():
    print("\n== end-to-end: render -> detect -> solvePnP -> world ==")
    tex = cv2.imread(TEXTURE, cv2.IMREAD_GRAYSCALE)
    if tex is None:
        check("texture readable", False, TEXTURE)
        return
    K, D = analytic_intrinsics()
    T_body_optical = build_T_body_optical()
    obj = marker_object_points(MARKER_SIZE)

    d = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    pr = cv2.aruco.DetectorParameters()
    pr.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    det = cv2.aruco.ArucoDetector(d, pr)

    # Marker on the ground at PX4-local ENU origin, matching the world:
    # the drone spawns directly above it, so it is at (0, 0, gt_z - spawn_z).
    gt = np.array([0.0, 0.0, GT_MARKER_GZ[2] - 0.15])
    # World yaw of the marker is unknown a priori (texture UV mapping), so the
    # test renders it at a known yaw and checks we recover THAT.
    marker_yaw = 1.5708
    T_world_marker = make_tf(rpy_to_matrix(0, 0, marker_yaw), gt)

    # Poses spanning the acceptance envelope: height, lateral, yaw, roll/pitch.
    poses = []
    rng = np.random.default_rng(0)
    for hgt in (2.0, 3.0, 4.5, 6.0):
        for lat in (0.0, 0.25 * hgt):
            for yaw in (0.0, 0.7, -1.9, 3.0):
                for rp in (0.0, 0.20, -0.30):
                    poses.append((lat, -0.6 * lat, hgt, rp, -0.7 * rp, yaw))
    for _ in range(120):
        hgt = rng.uniform(2.0, 6.5)
        poses.append((rng.uniform(-0.28, 0.28) * hgt, rng.uniform(-0.28, 0.28) * hgt,
                      hgt, rng.uniform(-0.35, 0.35), rng.uniform(-0.35, 0.35),
                      rng.uniform(-math.pi, math.pi)))

    errs, yaw_errs, rows, skipped = [], [], [], 0
    for (x, y, z, roll, pitch, yaw) in poses:
        # Build the ENU/FLU body pose directly (bypassing PX4) for rendering.
        T_world_body = make_tf(rpy_to_matrix(roll, pitch, yaw), (x, y, z))
        img = render(T_world_body, T_world_marker, K, tex, MARKER_SIZE)
        if img is None:
            skipped += 1
            continue
        corners, ids, _ = det.detectMarkers(img)
        if ids is None or 0 not in ids.flatten():
            skipped += 1
            continue
        quad = corners[list(ids.flatten()).index(0)].reshape(4, 2).astype(np.float64)
        solved = solve_marker_pose(obj, quad, K, D)
        if solved is None:
            skipped += 1
            continue
        rvec, tvec, _solver = solved
        R_om, _ = cv2.Rodrigues(rvec)
        T_om = make_tf(R_om, tvec.reshape(3))
        est = T_world_body @ T_body_optical @ T_om
        errs.append(est[:3, 3] - gt)
        _, _, ey = matrix_to_rpy(est[:3, :3])
        yaw_errs.append((math.degrees(ey - marker_yaw) + 180) % 360 - 180)
        rows.append((roll, pitch, x, y, z, est[:3, 3] - gt))

    check("no NaN escaped the solver into the result",
          bool(np.all(np.isfinite(np.array(errs)))) if errs else False)
    n = len(errs)
    check("enough renders detected (%d ok, %d skipped/out-of-frame)" % (n, skipped),
          n > 100)
    if n == 0:
        return
    e = np.array(errs)
    print("     |err| mean=%.5f m  max=%.5f m" % (np.linalg.norm(e, axis=1).mean(),
                                                  np.linalg.norm(e, axis=1).max()))
    print("     bias   x=%+.5f y=%+.5f z=%+.5f m" % tuple(e.mean(axis=0)))
    print("     std    x=%.5f y=%.5f z=%.5f m" % tuple(e.std(axis=0)))
    # What actually proves the chain is correct is the BIAS.  Per-sample spread
    # is corner-localisation noise amplified by range (PnP depth error grows
    # like range^2 / (f * marker_size)), and this synthetic renderer aliases
    # badly once the marker warps down to ~100 px -- an artefact of the test,
    # not of the node.  So: tight bound on bias, range-banded bound on spread.
    check("position BIAS < 5 mm on every axis (transform chain unbiased)",
          np.abs(e.mean(axis=0)).max() < 0.005,
          "bias %s m" % e.mean(axis=0).round(5).tolist())

    heights = np.array([r[4] for r in rows])
    near = heights <= 4.5
    if near.sum() > 10:
        m = np.linalg.norm(e[near], axis=1).max()
        check("error < 2 cm over the operational band (height <= 4.5 m, n=%d)"
              % near.sum(), m < 0.02, "max %.4f m" % m)
    far = ~near
    if far.sum():
        print("     (height > 4.5 m: n=%d, max |err| = %.4f m -- range-limited"
              " corner noise, see notes)"
              % (far.sum(), np.linalg.norm(e[far], axis=1).max()))

    ye = np.array(yaw_errs)
    # 180 deg here would mean the planar mirror branch leaked through.
    check("no mirror-branch flip (all yaw errors << 180 deg)",
          np.abs(ye).max() < 30.0, "max %.3f deg" % np.abs(ye).max())
    check("marker yaw recovered within 5 deg", np.abs(ye).max() < 5.0,
          "max %.3f deg" % np.abs(ye).max())

    # The real acceptance test: no correlation with attitude/lateral/height.
    arr = np.array([(r, p, x, y, z, *d) for r, p, x, y, z, d in rows])
    names = ["roll", "pitch", "drone_x", "drone_y", "height"]
    worst = 0.0
    for i, nm in enumerate(names):
        for j, ax in enumerate("xyz"):
            v, w_ = arr[:, i], arr[:, 5 + j]
            if v.std() < 1e-9 or w_.std() < 1e-9:
                continue
            c = abs(np.corrcoef(v, w_)[0, 1])
            worst = max(worst, c)
    check("no |corr| > 0.5 between error and roll/pitch/x/y/height",
          worst < 0.5, "worst |r| = %.3f" % worst)

    # Negative control: the wrong marker size MUST show up as a height trend.
    bad_obj = marker_object_points(0.88)
    bad = []
    for (roll, pitch, x, y, z, _) in rows[:80]:
        T_world_body = make_tf(rpy_to_matrix(roll, pitch, 0.0), (x, y, z))
        img = render(T_world_body, T_world_marker, K, tex, MARKER_SIZE)
        if img is None:
            continue
        corners, ids, _ = det.detectMarkers(img)
        if ids is None or 0 not in ids.flatten():
            continue
        quad = corners[list(ids.flatten()).index(0)].reshape(4, 2).astype(np.float64)
        solved = solve_marker_pose(bad_obj, quad, K, D)
        if solved is not None:
            rvec, tvec, _solver = solved
            R_om, _ = cv2.Rodrigues(rvec)
            est = T_world_body @ T_body_optical @ make_tf(R_om, tvec.reshape(3))
            bad.append((z, (est[:3, 3] - gt)[2]))
    if len(bad) > 20:
        b = np.array(bad)
        r = np.corrcoef(b[:, 0], b[:, 1])[0, 1]
        check("negative control: marker_size=0.88 DOES produce a height-"
              "correlated z bias", abs(r) > 0.9,
              "corr(height, z_err) = %+.3f, mean z err = %+.3f m"
              % (r, b[:, 1].mean()))


def test_nadir_degeneracy():
    """Regression guard for the IPPE_SQUARE fronto-parallel NaN."""
    print("\n== exact-nadir IPPE_SQUARE degeneracy ==")
    tex = cv2.imread(TEXTURE, cv2.IMREAD_GRAYSCALE)
    K, D = analytic_intrinsics()
    obj = marker_object_points(MARKER_SIZE)
    gt = np.array([0.0, 0.0, GT_MARKER_GZ[2] - 0.15])
    T_world_marker = make_tf(rpy_to_matrix(0, 0, 1.5708), gt)
    T_body_optical = build_T_body_optical()
    d = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    pr = cv2.aruco.DetectorParameters()
    pr.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    det = cv2.aruco.ArucoDetector(d, pr)

    raw_nan, n, errs, hs = 0, 0, [], []
    for h in np.arange(1.5, 7.0, 0.05):
        T_world_body = make_tf(np.eye(3), (0.0, 0.0, float(h)))
        img = render(T_world_body, T_world_marker, K, tex, MARKER_SIZE)
        if img is None:
            continue
        corners, ids, _ = det.detectMarkers(img)
        if ids is None or 0 not in ids.flatten():
            continue
        quad = corners[list(ids.flatten()).index(0)].reshape(4, 2).astype(np.float64)
        n += 1
        _ok, _rv, tv = cv2.solvePnP(obj, quad, K, D,
                                    flags=cv2.SOLVEPNP_IPPE_SQUARE)
        if not np.all(np.isfinite(tv)):
            raw_nan += 1
        solved = solve_marker_pose(obj, quad, K, D)
        if solved is None:
            continue
        rvec, tvec, _s = solved
        est = T_world_body @ T_body_optical @ make_tf(cv2.Rodrigues(rvec)[0],
                                                     tvec.reshape(3))
        errs.append(np.linalg.norm(est[:3, 3] - gt))
        hs.append(float(h))
    print("     %d nadir views, raw IPPE_SQUARE produced NaN in %d (%.1f%%)"
          % (n, raw_nan, 100.0 * raw_nan / max(n, 1)))
    check("guarded solver returns a finite pose for every nadir view",
          len(errs) == n, "%d/%d" % (len(errs), n))
    errs = np.array(errs)
    hs = np.array(hs)
    near = hs <= 4.5
    check("nadir error < 2 cm over the operational band (height <= 4.5 m)",
          bool(near.sum()) and errs[near].max() < 0.02,
          "max %.4f m over n=%d" % (errs[near].max(), near.sum()))
    print("     (height > 4.5 m: max %.4f m -- range-limited, expected)"
          % (errs[~near].max() if (~near).sum() else 0.0))


if __name__ == "__main__":
    print("OpenCV %s   marker_size = %.6f m" % (cv2.__version__, MARKER_SIZE))
    test_rotation_helpers()
    test_ned_enu_boundary()
    test_extrinsics()
    test_end_to_end()
    test_nadir_degeneracy()
    print("\n%s" % ("ALL CHECKS PASSED" if not FAIL
                    else "FAILED: " + ", ".join(FAIL)))
    sys.exit(1 if FAIL else 0)
