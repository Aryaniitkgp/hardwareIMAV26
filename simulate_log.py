#!/usr/bin/env python3
"""
Generate a marker_log.csv WITHOUT Gazebo, by rendering the real marker texture
along the real box_flight plan and running the real node math.

Two uses:
  1. Dry-run the whole pipeline (node math -> CSV -> analyze_marker_log.py)
     before spending a SITL session on it.
  2. INJECT A KNOWN BUG and confirm the analysis actually catches it.  A
     diagnostic that has never been shown to fire is not a diagnostic.

    python3 simulate_log.py --out sim_clean.csv
    python3 simulate_log.py --bug no-optical-rotation --out sim_bug1.csv
    python3 simulate_log.py --bug wrong-marker-size  --out sim_bug2.csv
    python3 simulate_log.py --bug wrong-cam-offset   --out sim_bug3.csv
"""
import argparse
import csv
import math
import sys

import cv2
import numpy as np

from aruco_world_pose_node import (CSV_FIELDS, GT_MARKER_GZ, MARKER_SIZE,
                                   analytic_intrinsics, build_T_body_optical,
                                   make_tf, marker_object_points,
                                   matrix_to_quat_xyzw, matrix_to_rpy,
                                   rpy_to_matrix, solve_marker_pose)
from box_flight import build_plan
from test_transform_chain import TEXTURE, render

SPAWN = np.array([-4.4, -14.3, 0.15])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="sim_marker_log.csv")
    ap.add_argument("--bug", default="none",
                    choices=["none", "no-optical-rotation", "wrong-marker-size",
                             "wrong-cam-offset"])
    ap.add_argument("--corner-noise", type=float, default=0.15,
                    help="std of extra pixel noise on corners, to mimic a real "
                         "detector on a rendered scene")
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    tex = cv2.imread(TEXTURE, cv2.IMREAD_GRAYSCALE)
    if tex is None:
        sys.exit("cannot read %s" % TEXTURE)
    K, D = analytic_intrinsics()

    # --- truth ---
    gt = np.array([0.0, 0.0, GT_MARKER_GZ[2] - SPAWN[2]])   # PX4 local ENU
    T_world_marker = make_tf(rpy_to_matrix(0, 0, 1.5708), gt)
    T_bo_truth = build_T_body_optical()

    # --- what the NODE believes (the bug lives here) ---
    if args.bug == "no-optical-rotation":
        # The classic: use the SDF camera-link pose directly as if it were the
        # optical frame, skipping the optical->body rotation entirely.
        T_bo_node = make_tf(rpy_to_matrix(0.0, 1.5707, 0.0), (0.0, 0.0, -0.05))
    elif args.bug == "wrong-cam-offset":
        T_bo_node = build_T_body_optical(xyz=(0.25, 0.0, -0.05))
    else:
        T_bo_node = T_bo_truth
    size_node = 0.88 if args.bug == "wrong-marker-size" else MARKER_SIZE
    obj_node = marker_object_points(size_node)

    det = cv2.aruco.ArucoDetector(
        cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50),
        _params())

    # --- fly the real plan, densely sampled, with attitude implied by accel ---
    plan = build_plan([3.0, 4.0, 5.0], 0.25, [0.0, 90.0, 180.0, -90.0, 0.0],
                      2.0, 0.3)
    traj = _trajectory(plan, rng)

    rows, t0 = [], 0.0
    for (t, x, y, z, roll, pitch, yaw) in traj:
        T_world_body = make_tf(rpy_to_matrix(roll, pitch, yaw), (x, y, z))
        img = render(T_world_body, T_world_marker, K, tex, MARKER_SIZE)
        if img is None:
            continue
        corners, ids, _ = det.detectMarkers(img)
        if ids is None or 0 not in ids.flatten():
            continue
        quad = corners[list(ids.flatten()).index(0)].reshape(4, 2).astype(np.float64)
        if args.corner_noise > 0:
            quad = quad + rng.normal(0, args.corner_noise, quad.shape)

        solved = solve_marker_pose(obj_node, quad, K, D)
        if solved is None:
            continue
        rvec, tvec, solver = solved
        T_om = make_tf(cv2.Rodrigues(rvec)[0], tvec.reshape(3))
        est = T_world_body @ T_bo_node @ T_om

        proj, _ = cv2.projectPoints(obj_node, rvec, tvec, K, D)
        reproj = float(np.sqrt(np.mean(np.sum(
            (proj.reshape(4, 2) - quad) ** 2, axis=1))))

        mp, mq = est[:3, 3], matrix_to_quat_xyzw(est[:3, :3])
        mr, mpi, my = matrix_to_rpy(est[:3, :3])
        dq = matrix_to_quat_xyzw(T_world_body[:3, :3])
        cam = T_om[:3, 3]
        row = {
            "t_image": "%.6f" % t, "t_pose": "%.6f" % t,
            "dt_pose_image": "0.000000", "wall_time": "%.6f" % t,
            "marker_id": 0, "reproj_err_px": "%.4f" % reproj,
            "pnp_solver": solver,
            "marker_x": "%.6f" % mp[0], "marker_y": "%.6f" % mp[1],
            "marker_z": "%.6f" % mp[2],
            "marker_qx": "%.6f" % mq[0], "marker_qy": "%.6f" % mq[1],
            "marker_qz": "%.6f" % mq[2], "marker_qw": "%.6f" % mq[3],
            "marker_roll_deg": "%.4f" % math.degrees(mr),
            "marker_pitch_deg": "%.4f" % math.degrees(mpi),
            "marker_yaw_deg": "%.4f" % math.degrees(my),
            "marker_gz_x": "%.6f" % (mp[0] + SPAWN[0]),
            "marker_gz_y": "%.6f" % (mp[1] + SPAWN[1]),
            "marker_gz_z": "%.6f" % (mp[2] + SPAWN[2]),
            "drone_x": "%.6f" % x, "drone_y": "%.6f" % y, "drone_z": "%.6f" % z,
            "drone_qx": "%.6f" % dq[0], "drone_qy": "%.6f" % dq[1],
            "drone_qz": "%.6f" % dq[2], "drone_qw": "%.6f" % dq[3],
            "drone_roll_deg": "%.4f" % math.degrees(roll),
            "drone_pitch_deg": "%.4f" % math.degrees(pitch),
            "drone_yaw_deg": "%.4f" % math.degrees(yaw),
            "cam_x": "%.6f" % cam[0], "cam_y": "%.6f" % cam[1],
            "cam_z": "%.6f" % cam[2],
            "range_m": "%.6f" % float(np.linalg.norm(cam)),
        }
        for i in range(4):
            row["c%dx" % i] = "%.3f" % quad[i, 0]
            row["c%dy" % i] = "%.3f" % quad[i, 1]
        rows.append(row)

    with open(args.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=CSV_FIELDS)
        w.writeheader()
        w.writerows(rows)
    print("bug=%-20s wrote %d rows to %s" % (args.bug, len(rows), args.out))


def _params():
    p = cv2.aruco.DetectorParameters()
    p.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    p.cornerRefinementWinSize = 5
    p.cornerRefinementMaxIterations = 50
    p.cornerRefinementMinAccuracy = 0.01
    return p


def _trajectory(plan, rng, dt=0.4, speed=1.6):
    """Interpolate the waypoint plan into a 2.5 Hz sampled flight, deriving
    roll/pitch from lateral acceleration the way a real multirotor tilts."""
    out, t = [], 0.0
    cur = np.array([plan[0].x, plan[0].y, plan[0].z])
    cur_yaw = plan[0].yaw
    for wp in plan:
        tgt = np.array([wp.x, wp.y, wp.z])
        d = np.linalg.norm(tgt - cur)
        n = max(int(d / (speed * dt)), 1)
        for i in range(1, n + 1):
            a = i / n
            # smootherstep -> non-zero accel at the ends, which is what tilts it
            s = a * a * (3 - 2 * a)
            p = cur + (tgt - cur) * s
            # accel ~ d2s/da2, tilt ~ accel (small-angle), capped at ~20 deg
            acc = (6 - 12 * a) * (tgt - cur) / max(n * dt, 1e-3) ** 2
            tilt = np.clip(acc[:2] / 9.81, -0.35, 0.35)
            yaw = cur_yaw + (wp.yaw - cur_yaw) * s
            # body-frame roll/pitch from world-frame tilt
            c, sn = math.cos(yaw), math.sin(yaw)
            fwd = tilt[0] * c + tilt[1] * sn
            lft = -tilt[0] * sn + tilt[1] * c
            out.append((t, p[0], p[1], p[2],
                        float(-lft + rng.normal(0, 0.01)),
                        float(fwd + rng.normal(0, 0.01)),
                        float(yaw)))
            t += dt
        for _ in range(max(int(wp.dwell / dt), 1)):
            out.append((t, tgt[0], tgt[1], tgt[2],
                        float(rng.normal(0, 0.015)), float(rng.normal(0, 0.015)),
                        float(wp.yaw)))
            t += dt
        cur, cur_yaw = tgt, wp.yaw
    return out


if __name__ == "__main__":
    main()
