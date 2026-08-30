#!/usr/bin/env python3
"""
Analysis for the static-marker world-pose validation (step 1).

The marker does not move, so every estimate of T_world_marker should land on
the same point.  Two things are being asked of the data:

  1. SPREAD  -- how tightly do the estimates cluster?  (reported, not gated;
     a few cm std is expected, we decide what is good enough once we see it)
  2. BIAS    -- does the estimate DRIFT with the drone's own roll, pitch,
     lateral position or height?  This is the real test.  A flat, noisy
     scatter is fine; a trend is a transform bug, and which variable it
     trends against says which part of the chain is wrong.

    python3 analyze_marker_log.py marker_log.csv
    python3 analyze_marker_log.py marker_log.csv --out report.png --marker-id 0
"""

import argparse
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt          # noqa: E402
import numpy as np                       # noqa: E402
import pandas as pd                      # noqa: E402

# Ground truth from imav2026_scaled.sdf (model "takeoff_platform"):
#   pose -4.4 -14.3 0.055, aruco visual +0.0572, box half-thickness +0.0011
GT_MARKER_GZ = np.array([-4.4, -14.3, 0.055 + 0.0572 + 0.0011])

# The regressors the acceptance criteria name, plus range as a bonus.
REGRESSORS = [
    ("drone_roll_deg",  "drone roll [deg]",   "deg"),
    ("drone_pitch_deg", "drone pitch [deg]",  "deg"),
    ("drone_x",         "drone east [m]",     "m"),
    ("drone_y",         "drone north [m]",    "m"),
    ("drone_z",         "drone height [m]",   "m"),
    ("range_m",         "slant range [m]",    "m"),
]

# Which chain component each regressor points at when a trend shows up.
DIAGNOSIS = {
    "drone_roll_deg":  "rotation part of T_body_cam is wrong, or the "
                       "optical->body rotation insertion is missing/wrong",
    "drone_pitch_deg": "rotation part of T_body_cam is wrong, or the "
                       "optical->body rotation insertion is missing/wrong",
    "drone_x":         "translation part of the T_body_cam extrinsics is wrong",
    "drone_y":         "translation part of the T_body_cam extrinsics is wrong",
    "drone_z":         "marker size constant does not match the rendered "
                       "marker, or the intrinsics do not match the image "
                       "(check the camera_info cross-check)",
    "range_m":         "marker size / intrinsics scale error (same family as "
                       "the height trend)",
}


def fit(x, y):
    """Least-squares slope + Pearson r, robust to a degenerate regressor."""
    if len(x) < 3 or np.std(x) < 1e-9 or np.std(y) < 1e-12:
        return 0.0, 0.0, 0.0
    slope, intercept = np.polyfit(x, y, 1)
    r = float(np.corrcoef(x, y)[0, 1])
    span = abs(slope) * (x.max() - x.min())     # swing explained across the data
    return float(slope), r, float(span)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("csv")
    ap.add_argument("--marker-id", type=int, default=0)
    ap.add_argument("--out", default="marker_validation.png")
    ap.add_argument("--pose-ref", choices=("auto", "groundtruth", "ekf"),
                    default="auto",
                    help="body pose the world transform is built on. 'auto' "
                         "(default) uses simulator ground truth when the gt_* "
                         "columns are populated, else the EKF. On a GNSS-denied "
                         "airframe the EKF dead-reckons and its drift lands in "
                         "marker_*, which reads as a transform bug.")
    ap.add_argument("--corr-thresh", type=float, default=0.4,
                    help="|Pearson r| above which a trend is called out")
    ap.add_argument("--span-thresh", type=float, default=0.02,
                    help="metres of explained swing above which a trend matters")
    args = ap.parse_args()

    import os
    if not os.path.exists(args.csv):
        sys.exit("no such file: %s" % args.csv)
    if os.path.getsize(args.csv) == 0:
        sys.exit("%s is empty (0 bytes).\n"
                 "The logger writes its header on startup and flushes as "
                 "detections arrive, so an empty file means it logged nothing.\n"
                 "Check the logger's stats line: if det=0 while frames>0, the "
                 "marker was never detected (too low? out of frame?); if "
                 "frames=0, fast_camera_bridge.py is not running." % args.csv)
    try:
        df = pd.read_csv(args.csv)
    except pd.errors.EmptyDataError:
        sys.exit("%s has no parseable columns -- it was probably truncated "
                 "mid-write." % args.csv)
    if df.empty:
        sys.exit("%s has a header but no detections logged." % args.csv)
    df = df[df["marker_id"] == args.marker_id].copy()
    if df.empty:
        sys.exit("no rows for marker_id=%d" % args.marker_id)
    df = df.sort_values("t_image").reset_index(drop=True)
    t = df["t_image"].to_numpy()
    t = t - t[0]

    # --- choose the body-pose reference ------------------------------------
    # The whole point of the drift test is "does the marker move when the drone
    # moves". That question is only meaningful if the drone pose is right. A
    # flow-only EKF drifts metres per flight, and every centimetre of that drift
    # is added straight onto marker_* -- so regressing against it measures the
    # estimator, not the transform chain.
    GT_MAP = {"marker_x": "gt_marker_x", "marker_y": "gt_marker_y",
              "marker_z": "gt_marker_z", "drone_x": "gt_drone_x",
              "drone_y": "gt_drone_y", "drone_z": "gt_drone_z",
              "drone_roll_deg": "gt_drone_roll_deg",
              "drone_pitch_deg": "gt_drone_pitch_deg",
              "drone_yaw_deg": "gt_drone_yaw_deg", "range_m": "gt_range_m"}
    have_gt = all(c in df.columns for c in GT_MAP.values())
    if have_gt:
        gt_ok = df[list(GT_MAP.values())].notna().all(axis=1)
        n_gt = int(gt_ok.sum())
    else:
        gt_ok, n_gt = None, 0

    use_gt = (args.pose_ref == "groundtruth"
              or (args.pose_ref == "auto" and n_gt >= max(20, 0.5 * len(df))))
    if args.pose_ref == "groundtruth" and n_gt == 0:
        sys.exit("--pose-ref groundtruth but no gt_* rows are populated. Run "
                 "the logger with --groundtruth-topic and make sure "
                 "fast_camera_bridge.py is bridging /drone/ground_truth/odom.")

    pose_ref_note = ""
    if use_gt:
        drift = None
        if n_gt:
            d = df[gt_ok]
            drift = float(np.hypot(
                (d.marker_x - d.gt_marker_x).to_numpy(),
                (d.marker_y - d.gt_marker_y).to_numpy()).max())
        df = df[gt_ok].copy().reset_index(drop=True)
        for canon, gtcol in GT_MAP.items():
            df[canon] = df[gtcol]
        t = df["t_image"].to_numpy(); t = t - t[0]
        pose_ref_note = ("SIMULATOR GROUND TRUTH (%d rows)%s" %
                         (n_gt, "" if drift is None else
                          "  |  peak EKF-vs-truth horizontal disagreement in "
                          "the marker estimate: %.2f m" % drift))
    else:
        pose_ref_note = ("EKF (%s)" %
                         ("no ground-truth columns in this log -- a drifting "
                          "estimate will read as a transform bug"
                          if n_gt == 0 else
                          "ground truth present but only %d rows" % n_gt))

    P = df[["marker_x", "marker_y", "marker_z"]].to_numpy()
    mean, std = P.mean(axis=0), P.std(axis=0)
    # "Error" for a static marker = deviation from the run's own mean.  Using
    # the mean rather than ground truth isolates DRIFT from any constant offset
    # (a constant offset is a calibration question; drift is a transform bug).
    E = P - mean

    print("=" * 74)
    print("ArUco -> world validation   %s   marker id %d"
          % (args.csv, args.marker_id))
    print("=" * 74)
    print("pose reference  : %s" % pose_ref_note)
    print("detections      : %d over %.1f s (%.1f Hz)"
          % (len(df), t[-1] if len(t) > 1 else 0.0,
             len(df) / t[-1] if len(t) > 1 and t[-1] > 0 else 0.0))
    print("drone height    : %.2f .. %.2f m" % (df.drone_z.min(), df.drone_z.max()))
    print("drone lateral   : east %.2f .. %.2f m, north %.2f .. %.2f m"
          % (df.drone_x.min(), df.drone_x.max(),
             df.drone_y.min(), df.drone_y.max()))
    print("drone roll/pitch: %+.1f .. %+.1f deg / %+.1f .. %+.1f deg"
          % (df.drone_roll_deg.min(), df.drone_roll_deg.max(),
             df.drone_pitch_deg.min(), df.drone_pitch_deg.max()))
    print("drone yaw       : %+.1f .. %+.1f deg"
          % (df.drone_yaw_deg.min(), df.drone_yaw_deg.max()))
    print("reproj error    : mean %.2f px, p95 %.2f px"
          % (df.reproj_err_px.mean(), df.reproj_err_px.quantile(0.95)))
    if "pnp_solver" in df:
        vc = df.pnp_solver.value_counts()
        print("pnp solver      : %s"
              % ", ".join("%s x%d" % (k, v) for k, v in vc.items()))
    if "dt_pose_image" in df:
        print("pose-image dt   : mean %+.3f s, |max| %.3f s"
              % (df.dt_pose_image.mean(), df.dt_pose_image.abs().max()))

    print("\n--- estimated marker position (PX4 local ENU) ---")
    print("            %10s %10s %10s" % ("x (east)", "y (north)", "z (up)"))
    print("mean   [m]  %10.4f %10.4f %10.4f" % tuple(mean))
    print("std    [m]  %10.4f %10.4f %10.4f" % tuple(std))
    print("p2p    [m]  %10.4f %10.4f %10.4f" % tuple(P.max(axis=0) - P.min(axis=0)))
    print("min    [m]  %10.4f %10.4f %10.4f" % tuple(P.min(axis=0)))
    print("max    [m]  %10.4f %10.4f %10.4f" % tuple(P.max(axis=0)))
    print("3D std [m]  %.4f      (RMS distance from the mean: %.4f)"
          % (np.sqrt((std ** 2).sum()),
             np.sqrt((np.linalg.norm(E, axis=1) ** 2).mean())))

    if "marker_yaw_deg" in df:
        yaw = np.deg2rad(df.marker_yaw_deg.to_numpy())
        yaw_mean = np.arctan2(np.sin(yaw).mean(), np.cos(yaw).mean())
        yaw_dev = np.rad2deg((yaw - yaw_mean + np.pi) % (2 * np.pi) - np.pi)
        print("marker yaw  [deg]  mean %+.2f, std %.2f"
              % (np.degrees(yaw_mean), yaw_dev.std()))

    # ---- independent check: the marker is lying FLAT on the ground, so the
    # estimated marker plane must come out horizontal.  This needs no drone
    # motion at all and isolates the rotation half of the chain: if the normal
    # is tilted or its yaw wanders, the bug is rotational, full stop.
    tilt = None
    if {"marker_qx", "marker_qy", "marker_qz", "marker_qw"} <= set(df.columns):
        q = df[["marker_qx", "marker_qy", "marker_qz", "marker_qw"]].to_numpy()
        qx, qy, qz, qw = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
        # third column of R(q) = the marker's own +Z (its face normal) in world
        nz = np.stack([2 * (qx * qz + qy * qw),
                       2 * (qy * qz - qx * qw),
                       1 - 2 * (qx * qx + qy * qy)], axis=1)
        # angle away from world vertical, folded so a flipped-but-level
        # frame (normal pointing down) still reads as 0
        cosang = np.clip(np.abs(nz[:, 2]), -1.0, 1.0)
        tilt = np.degrees(np.arccos(cosang))
        print("\n--- marker plane orientation (must be horizontal) ---")
        print("tilt from horizontal: mean %.2f deg, std %.2f deg, max %.2f deg"
              % (tilt.mean(), tilt.std(), tilt.max()))
        if tilt.mean() > 5.0 or tilt.std() > 5.0:
            # NB: a stale ATTITUDE tilts this too, so check pose quality below
            # before concluding the rotation chain is wrong.
            print("  *** the estimated marker plane is NOT horizontal. The "
                  "marker is flat on\n      the ground, so this is a ROTATION "
                  "error: check the optical->body\n      rotation insertion and "
                  "the rotation part of T_body_cam. Fix this\n      before "
                  "reading anything below.")
        else:
            print("  OK -- consistent with a marker lying flat on the ground.")

    # Ground truth is published in Gazebo world coordinates already, so the
    # marker built on it needs NO spawn-pose shift -- applying one would double
    # count. Only the EKF path, whose origin is the (unobservable) EKF init
    # point, needs marker_gz_* from --gz-spawn-pose.
    gm = None
    if use_gt:
        gm = P.mean(axis=0)
        origin_note = ("ground truth is absolute Gazebo world, so this needs no "
                       "spawn-pose\n      assumption and no EKF origin: it is a "
                       "direct check of the chain.")
    elif df.get("marker_gz_x") is not None and df.marker_gz_x.notna().any():
        gm = np.nanmean(df[["marker_gz_x", "marker_gz_y", "marker_gz_z"]].to_numpy(),
                        axis=0)
        origin_note = ("this offset also absorbs any error in the assumed spawn "
                       "pose and\n      in PX4's EKF origin, so judge DRIFT "
                       "first and absolute offset second.")
    if gm is not None:
        print("\n--- absolute check against the SDF (Gazebo world) ---")
        print("estimated   [m]  %10.4f %10.4f %10.4f" % tuple(gm))
        print("SDF truth   [m]  %10.4f %10.4f %10.4f" % tuple(GT_MARKER_GZ))
        print("offset      [m]  %10.4f %10.4f %10.4f   (|.| = %.4f)"
              % (*(gm - GT_MARKER_GZ), np.linalg.norm(gm - GT_MARKER_GZ)))
        if use_gt:
            print("horizontal  [m]  %10.4f          (x/y only -- see note)"
                  % float(np.hypot(*(gm - GT_MARKER_GZ)[:2])))
        print("note: %s" % origin_note)

    # ---------------- data quality gate --------------------------------------
    # Trend analysis is only meaningful if each detection was paired with a
    # pose from the SAME INSTANT. If poses are stale or repeated, the estimate
    # moves because the pose is wrong, not because the transform is -- and
    # every regressor then "correlates" at once, which reads like a transform
    # bug but is not one. Refuse to mis-diagnose that.
    quality_fail = []
    if "dt_pose_image" in df:
        adt = df.dt_pose_image.abs()
        if adt.max() > 0.1:
            quality_fail.append(
                "pose/image timestamps are up to %.3f s apart (mean %+.3f s)"
                % (adt.max(), df.dt_pose_image.mean()))
    if "t_pose" in df:
        uniq = df.t_pose.nunique()
        if uniq < 0.5 * len(df):
            quality_fail.append(
                "only %d distinct poses for %d detections -- the same pose is "
                "reused across many frames" % (uniq, len(df)))
        span = df.t_image.max() - df.t_image.min()
        if uniq > 1 and span > 0:
            gaps = np.diff(np.sort(df.t_pose.unique()))
            if len(gaps) and np.median(gaps) > 1.0:
                quality_fail.append(
                    "distinct poses arrive only every ~%.1f s (pose stream far "
                    "slower than the camera)" % np.median(gaps))

    if quality_fail:
        print("\n" + "!" * 74)
        print("DATA QUALITY FAILURE -- the pose stream, not the transform chain")
        print("!" * 74)
        for q in quality_fail:
            print("  * %s" % q)
        print("""
  Every estimate here was built by combining a CURRENT camera view with a
  STALE drone pose. The marker then appears to move exactly as the camera
  view moves, and the error correlates with roll, pitch, x, y, height and
  range ALL AT ONCE -- because those all change together as the drone flies.

  That pattern looks like a transform bug and is not one. The trend table
  below is printed for completeness but IS NOT VALID as a transform
  diagnosis. Fix the pose rate first, re-fly, then re-read this report.

  Check, in order:
    1. the logger's `rx: odom=.. Hz locpos=.. Hz` line -- is PX4 actually
       publishing pose at camera rate?
    2. --pose-source odometry (one message, one timestamp, no pairing)
    3. --max-pose-dt (default 0.05 s) -- drops rather than corrupts""")
        print("!" * 74)

    # ---------------- trend analysis: the actual acceptance test -------------
    print("\n--- drift vs drone state (%s) ---"
          % ("NOT VALID - see data quality failure above" if quality_fail
             else "the acceptance criterion"))
    print("%-18s %-9s %9s %9s %9s  %s"
          % ("regressor", "err axis", "slope", "pearson r", "swing[m]", ""))
    flagged = {}
    for key, label, unit in REGRESSORS:
        if key not in df:
            continue
        x = df[key].to_numpy()
        for j, ax in enumerate("xyz"):
            slope, r, span = fit(x, E[:, j])
            bad = abs(r) >= args.corr_thresh and span >= args.span_thresh
            if bad:
                flagged.setdefault(key, []).append((ax, slope, r, span))
            print("%-18s %-9s %9.5f %9.3f %9.4f  %s"
                  % (key, "marker_" + ax, slope, r, span,
                     "<-- TREND" if bad else ""))

    # A pure RANGE-SCALE error (wrong marker size, or wrong fx) moves the
    # estimate proportionally to the drone's displacement on ALL THREE axes
    # with the SAME slope, because it scales the whole camera->marker vector.
    # Reported separately, because otherwise it masquerades as three
    # independent extrinsics bugs.
    scale_note = None
    try:
        sx = fit(df["drone_x"].to_numpy(), E[:, 0])
        sy = fit(df["drone_y"].to_numpy(), E[:, 1])
        sz = fit(df["drone_z"].to_numpy(), E[:, 2])
        sl = np.array([sx[0], sy[0], sz[0]])
        rs = np.array([sx[1], sy[1], sz[1]])
        if np.all(np.abs(rs) > 0.8) and np.abs(sl).min() > 0.02 \
                and (sl.max() - sl.min()) < 0.25 * np.abs(sl).mean() + 0.02:
            k = 1.0 - float(sl.mean())        # estimated_range / true_range
            scale_note = (sl, k)
    except KeyError:
        pass

    print("\n" + "=" * 74)
    if scale_note is not None:
        sl, k = scale_note
        print("SIGNATURE: uniform RANGE-SCALE error.")
        print("  slopes vs drone x/y/z are all equal (%.4f, %.4f, %.4f), which "
              "is what a\n  pure scale error looks like -- NOT three separate "
              "extrinsics bugs." % tuple(sl))
        print("  estimated range / true range ~= %.4f" % k)
        print("  -> divide the marker-size constant by %.4f (or check fx: the "
              "same factor\n     applies if the intrinsics are wrong instead)."
              % k)
        print("  Reminder: the imav2026_scaled marker box is 0.88 m but the "
              "BLACK square is\n  only 0.88 * 800/960 = 0.733333 m. 0.88/0.7333 "
              "= 1.20.")
        print("=" * 74)
    if not flagged:
        print("VERDICT: no significant trend (|r| >= %.2f AND swing >= %.0f cm) "
              "against\n         roll, pitch, lateral position, height or range."
              % (args.corr_thresh, args.span_thresh * 100))
        print("         Residual is unstructured noise. 3D std = %.4f m."
              % np.sqrt((std ** 2).sum()))
        if np.sqrt((std ** 2).sum()) > 0.05:
            print("\n         Spread is > 5 cm though. Per the diagnostic list, "
                  "look at\n         corner refinement, image resolution and "
                  "detection range\n         BEFORE touching the transform chain.")
    else:
        if quality_fail:
            print("VERDICT: INCONCLUSIVE -- trends are present, but the pose "
                  "data failed the\n         quality gate above, which "
                  "produces exactly these trends on its own.\n         Fix the "
                  "pose stream and re-fly before touching the transform chain.")
        else:
            print("VERDICT: systematic trend detected -- this is a transform "
                  "bug, not noise.")
        for key, hits in flagged.items():
            print("\n  %s:" % key)
            for ax, slope, r, span in hits:
                print("    marker_%s drifts %.5f m per %s (r=%+.2f, %.1f cm "
                      "across the run)"
                      % (ax, slope, key.replace("drone_", "").replace("_deg", ""),
                         r, span * 100))
            print("    -> %s" % DIAGNOSIS[key])
    print("=" * 74)

    # ------------------------------- figure ---------------------------------
    fig = plt.figure(figsize=(16, 13))
    gs = fig.add_gridspec(4, 3, hspace=0.42, wspace=0.28)

    # row 0: the headline plot -- should be three flat lines
    for j, (ax_name, col) in enumerate(zip("xyz", ["marker_x", "marker_y", "marker_z"])):
        a = fig.add_subplot(gs[0, j])
        a.plot(t, df[col], ".", ms=2, color="#3b7dd8")
        a.axhline(mean[j], color="#d1495b", lw=1.2,
                  label="mean %.4f" % mean[j])
        a.axhspan(mean[j] - std[j], mean[j] + std[j], color="#d1495b", alpha=0.15,
                  label="+/-1 sd (%.4f)" % std[j])
        a.set_title("marker %s vs time  (should be FLAT)" % ax_name)
        a.set_xlabel("t [s]")
        a.set_ylabel("%s [m]" % ax_name)
        a.legend(fontsize=7)
        a.grid(alpha=0.3)

    # row 1: context -- drone track, top-down scatter, spread histogram
    a = fig.add_subplot(gs[1, 0])
    a.plot(t, df.drone_z, label="height [m]", lw=1)
    a.plot(t, df.drone_roll_deg, label="roll [deg]", lw=0.8)
    a.plot(t, df.drone_pitch_deg, label="pitch [deg]", lw=0.8)
    a.set_title("drone state during the run")
    a.set_xlabel("t [s]")
    a.legend(fontsize=7)
    a.grid(alpha=0.3)

    a = fig.add_subplot(gs[1, 1])
    a.plot(df.drone_x, df.drone_y, "-", lw=0.5, color="#999", label="drone track")
    a.scatter(P[:, 0], P[:, 1], s=6, c=df.drone_z, cmap="viridis",
              label="marker estimates")
    a.plot(mean[0], mean[1], "r+", ms=14, mew=2, label="mean")
    a.set_aspect("equal", adjustable="datalim")
    a.set_title("top-down: estimates (coloured by height) vs drone track")
    a.set_xlabel("east [m]")
    a.set_ylabel("north [m]")
    a.legend(fontsize=7)
    a.grid(alpha=0.3)

    a = fig.add_subplot(gs[1, 2])
    for j, ax_name in enumerate("xyz"):
        a.hist(E[:, j] * 100, bins=50, alpha=0.55, label="%s (sd %.1f cm)"
               % (ax_name, std[j] * 100))
    a.set_title("deviation from the run mean")
    a.set_xlabel("deviation [cm]")
    a.legend(fontsize=7)
    a.grid(alpha=0.3)

    # rows 2-3: the diagnostic scatters -- error vs each regressor
    panels = [k for k, _, _ in REGRESSORS if k in df]
    for i, key in enumerate(panels[:6]):
        a = fig.add_subplot(gs[2 + i // 3, i % 3])
        label = dict((k, l) for k, l, _ in REGRESSORS)[key]
        x = df[key].to_numpy()
        for j, (ax_name, c) in enumerate(zip("xyz", ["#3b7dd8", "#2a9d8f", "#e76f51"])):
            a.scatter(x, E[:, j] * 100, s=3, alpha=0.35, color=c)
            slope, r, span = fit(x, E[:, j])
            if np.std(x) > 1e-9:
                xs = np.linspace(x.min(), x.max(), 2)
                a.plot(xs, np.polyval(np.polyfit(x, E[:, j], 1), xs) * 100,
                       color=c, lw=1.4, label="%s r=%+.2f" % (ax_name, r))
        a.axhline(0, color="k", lw=0.6)
        a.set_title("error vs %s" % label, fontsize=10)
        a.set_xlabel(label)
        a.set_ylabel("error [cm]")
        a.legend(fontsize=7)
        a.grid(alpha=0.3)

    fig.suptitle("ArUco -> world-frame validation, static marker id %d   "
                 "(n=%d, 3D sd = %.1f cm)"
                 % (args.marker_id, len(df), np.sqrt((std ** 2).sum()) * 100),
                 fontsize=13)
    fig.savefig(args.out, dpi=110, bbox_inches="tight")
    print("\nwrote %s" % args.out)


if __name__ == "__main__":
    main()
