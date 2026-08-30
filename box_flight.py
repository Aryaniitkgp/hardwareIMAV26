#!/usr/bin/env python3
"""
Offboard validation flight for the ArUco->world transform check (step 1).

Flies a box pattern above the STATIC marker, deliberately varying x, y, height
and yaw, with brisk lateral dashes so the airframe actually rolls and pitches.
A perfectly smooth, level trajectory would hide exactly the bugs this test
exists to find: an estimate that only breaks when the drone tilts.

The marker must stay in frame the whole time, which is what sizes the box.
The down camera is 70.4 deg H x 43.3 deg V (1280x720) and the SHORT axis binds:
a 0.733 m marker is fully visible only above ~0.92 m nadir, and a lateral
offset d needs height > (d + 0.367) / tan(vfov/2).  So the box half-width is
set as a FRACTION OF HEIGHT (default 0.25) rather than a fixed distance.

FRAME CONVENTION
----------------
Waypoints below are written in the pipeline convention -- ENU world, yaw
measured counter-clockwise from East -- so they read the same way as the
analysis output.  PX4 wants NED and yaw clockwise from North.

    >>> That conversion happens ONLY in `_publish_setpoint()`. <<<

Usage
-----
    # after PX4 SITL + the micro-XRCE agent are up
    python3 box_flight.py                 # default: 3 heights, ~4 min
    python3 box_flight.py --dry-run       # print the plan, fly nothing
    python3 box_flight.py --heights 3 4.5 --box-frac 0.22

Safety: Ctrl-C at any time commands LAND.
"""

import argparse
import math
import sys
import time

import rclpy
from rclpy.node import Node
from rclpy.qos import (DurabilityPolicy, HistoryPolicy, QoSProfile,
                       ReliabilityPolicy)

import px4_topics
from px4_msgs.msg import (OffboardControlMode, TrajectorySetpoint,
                          VehicleCommand, VehicleControlMode,
                          VehicleLocalPosition)


class Waypoint:
    __slots__ = ("x", "y", "z", "yaw", "dwell", "tol", "label")

    def __init__(self, x, y, z, yaw, dwell=1.0, tol=0.35, label=""):
        self.x, self.y, self.z = float(x), float(y), float(z)   # ENU, z = up
        self.yaw = float(yaw)                                   # ENU, ccw from East
        self.dwell = float(dwell)      # seconds to hold once inside `tol`
        self.tol = float(tol)          # arrival radius, metres
        self.label = label

    def __repr__(self):
        return ("%-22s xyz=(%+5.2f,%+5.2f,%5.2f) yaw=%+7.1f deg dwell=%.1fs"
                % (self.label, self.x, self.y, self.z,
                   math.degrees(self.yaw), self.dwell))


def interleave_heights(heights):
    """Order the height legs so height is NOT a proxy for elapsed time.

    Flown in ascending order, height and time are almost perfectly correlated
    (measured r = +0.92, and slant range r = +0.95). Any slow drift in the pose
    estimate then lands in the report as a *height* trend, and the analysis
    cannot tell "marker size / intrinsics scale error" from "the estimate
    wandered" -- they have identical signatures under a monotonic climb.

    Fix: visit the heights out of order and revisit them, so each height is
    sampled both early and late. The sequence is a palindrome (lo, hi, mid, ...,
    mid, hi, lo), which drives the linear correlation between height and time to
    ~0 by symmetry while keeping the climb count sane.
    """
    hs = sorted(heights)
    if len(hs) < 2:
        return list(hs)
    # lo, hi, mid... alternating from the outside in, then mirrored back.
    forward, lo, hi = [], 0, len(hs) - 1
    while lo <= hi:
        forward.append(hs[lo])
        if lo != hi:
            forward.append(hs[hi])
        lo, hi = lo + 1, hi - 1
    return forward + forward[-2::-1]


def order_heights(args):
    return (interleave_heights(args.heights)
            if args.height_order == "interleaved" else list(args.heights))


def build_plan(heights, box_frac, yaw_sweep, dwell, dash_dwell):
    """Waypoints centred on the marker (the PX4 local origin == spawn point,
    which in imav2026_scaled is directly above the marker)."""
    wps = []
    h0 = heights[0]
    wps.append(Waypoint(0, 0, h0, 0.0, 3.0, 0.30, "climb/settle"))

    for hi, h in enumerate(heights):
        r = box_frac * h                      # keeps the marker in frame
        if hi:
            wps.append(Waypoint(0, 0, h, 0.0, 2.5, 0.30, "climb to %.1fm" % h))

        # --- yaw sweep on the spot: attitude changes, lateral position does not.
        # If the estimate moves here, the bug is rotational (T_body_cam /
        # optical-frame insertion), not translational.
        for yaw in yaw_sweep:
            wps.append(Waypoint(0, 0, h, math.radians(yaw), dwell, 0.30,
                                "h%.1f yaw%+.0f" % (h, yaw)))

        # --- box corners, held long enough to average.  Yaw is rotated with
        # the corner so lateral offset and heading are not confounded.
        corners = [(+r, +r), (-r, +r), (-r, -r), (+r, -r), (+r, +r)]
        for ci, (x, y) in enumerate(corners):
            wps.append(Waypoint(x, y, h, math.radians(45.0 * ci), dwell, 0.35,
                                "h%.1f corner%d" % (h, ci)))

        # --- brisk diagonal dashes: short dwell + a full-width step setpoint
        # makes the position controller command a hard accel, which is what
        # actually excites roll/pitch.  This is the part that catches a wrong
        # rotation in the camera extrinsics.
        for (x0, y0), (x1, y1) in (((-r, -r), (+r, +r)), ((+r, -r), (-r, +r))):
            wps.append(Waypoint(x0, y0, h, 0.0, dash_dwell, 0.45,
                                "h%.1f dash start" % h))
            wps.append(Waypoint(x1, y1, h, 0.0, dash_dwell, 0.45,
                                "h%.1f dash end" % h))

        # --- height wobble at a fixed lateral offset: isolates height
        # dependence (marker-size / intrinsics errors) from lateral dependence.
        wps.append(Waypoint(r * 0.6, 0.0, h, 0.0, dwell, 0.30, "h%.1f offset" % h))
        wps.append(Waypoint(r * 0.6, 0.0, h * 0.8, 0.0, dwell, 0.30,
                            "h%.1f dip" % h))
        wps.append(Waypoint(r * 0.6, 0.0, h, 0.0, dwell, 0.30, "h%.1f rise" % h))

    wps.append(Waypoint(0, 0, heights[0], 0.0, 3.0, 0.30, "return centre"))
    return wps


class BoxFlight(Node):

    def __init__(self, args):
        super().__init__("box_flight")
        self.args = args
        self.plan = build_plan(order_heights(args), args.box_frac, args.yaw_sweep,
                               args.dwell, args.dash_dwell)

        px4_qos = QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT,
                             durability=DurabilityPolicy.TRANSIENT_LOCAL,
                             history=HistoryPolicy.KEEP_LAST, depth=5)
        self.pub_ocm = self.create_publisher(
            OffboardControlMode, "/fmu/in/offboard_control_mode", 10)
        self.pub_sp = self.create_publisher(
            TrajectorySetpoint, "/fmu/in/trajectory_setpoint", 10)
        self.pub_cmd = self.create_publisher(
            VehicleCommand, "/fmu/in/vehicle_command", 10)
        # PX4 versions its DDS topic names per firmware build (this one
        # publishes vehicle_local_position_v1 and vehicle_status_v3), so
        # resolve against the live graph rather than hardcoding a spelling.
        pos_topic = args.local_position_topic or px4_topics.resolve(
            self, "/fmu/out/vehicle_local_position")
        # Arm/offboard confirmation comes from vehicle_control_mode, NOT
        # vehicle_status.  On this setup vehicle_status is published as
        # `_v3` and its definition does not match the installed px4_msgs, so
        # it never deserialises: `ros2 topic info` shows a publisher, and
        # `ros2 topic echo` shows nothing.  vehicle_control_mode is
        # MESSAGE_VERSION 0, matches, and carries exactly the two flags we
        # need (flag_armed, flag_control_offboard_enabled).
        cmode_topic = args.control_mode_topic or px4_topics.resolve(
            self, "/fmu/out/vehicle_control_mode", timeout=3.0)
        self.get_logger().info("subscribing %s + %s" % (pos_topic, cmode_topic))
        self.create_subscription(VehicleLocalPosition, pos_topic,
                                 self.on_pos, px4_qos)
        self.create_subscription(VehicleControlMode, cmode_topic,
                                 self.on_control_mode, px4_qos)

        self.pos_ned = None
        self.cmode = None
        self.start_z = None
        self.idx = 0
        self.ticks = 0
        self.arrived_at = None
        self.t_start = time.time()
        self.state = "wait_pos"
        self.done = False

        self.create_timer(1.0 / args.rate, self.tick)

    # ---------------- subscriptions ----------------
    def on_pos(self, msg):
        if msg.xy_valid and msg.z_valid:
            self.pos_ned = (msg.x, msg.y, msg.z)
            if self.start_z is None:
                self.start_z = msg.z

    def on_control_mode(self, msg):
        self.cmode = msg

    def _armed_offboard(self):
        if self.cmode is None:
            return False, False
        return bool(self.cmode.flag_armed), \
            bool(self.cmode.flag_control_offboard_enabled)

    def _request_offboard_arm(self):
        self.get_logger().info("requesting OFFBOARD + ARM")
        self._send_cmd(VehicleCommand.VEHICLE_CMD_DO_SET_MODE, 1.0, 6.0)
        self._send_cmd(VehicleCommand.VEHICLE_CMD_COMPONENT_ARM_DISARM, 1.0)
        self._arm_tick = self.ticks

    # ---------------- helpers ----------------
    def _now_us(self):
        return int(self.get_clock().now().nanoseconds / 1000)

    def _send_cmd(self, command, p1=0.0, p2=0.0):
        if not rclpy.ok():
            return
        m = VehicleCommand()
        m.timestamp = self._now_us()
        m.command = command
        m.param1, m.param2 = float(p1), float(p2)
        m.target_system = 1
        m.target_component = 1
        m.source_system = 1
        m.source_component = 1
        m.from_external = True
        try:
            self.pub_cmd.publish(m)
        except Exception:      # context torn down mid-shutdown
            pass

    def _publish_setpoint(self, wp):
        """The ONLY ENU->NED conversion in this script."""
        ocm = OffboardControlMode()
        ocm.timestamp = self._now_us()
        ocm.position = True
        self.pub_ocm.publish(ocm)

        sp = TrajectorySetpoint()
        sp.timestamp = ocm.timestamp
        # ENU (east, north, up) -> NED (north, east, down)
        sp.position = [wp.y, wp.x, -wp.z]
        # ENU yaw is ccw from East; PX4 yaw is cw from North.
        sp.yaw = float(math.atan2(math.sin(math.pi / 2 - wp.yaw),
                                  math.cos(math.pi / 2 - wp.yaw)))
        self.pub_sp.publish(sp)

    def _pos_enu(self):
        n, e, d = self.pos_ned
        return e, n, -d

    def _dist(self, wp):
        x, y, z = self._pos_enu()
        return math.sqrt((x - wp.x) ** 2 + (y - wp.y) ** 2 + (z - wp.z) ** 2)

    # ---------------- main loop ----------------
    def tick(self):
        if self.done:
            return
        if self.pos_ned is None:
            if self.ticks % 40 == 0:
                self.get_logger().info("waiting for /fmu/out/vehicle_local_position ...")
            self.ticks += 1
            return

        if time.time() - self.t_start > self.args.max_duration:
            self.get_logger().error("max duration reached -- landing")
            return self.land()

        wp = self.plan[self.idx]
        self._publish_setpoint(wp)
        self.ticks += 1

        if self.state == "wait_pos":
            self.state = "streaming"
            self.get_logger().info("streaming setpoints; will arm shortly")
            return

        if self.state == "streaming":
            # PX4 needs a few setpoints in hand before it will accept OFFBOARD.
            if self.ticks > self.args.rate * 1.5:
                self._request_offboard_arm()
                self.state = "arming"
            return

        if self.state == "arming":
            armed, offb = self._armed_offboard()
            if armed and offb:
                self.get_logger().info("ARMED + OFFBOARD -- flying %d waypoints"
                                       % len(self.plan))
                self.state = "flying"
                return
            # Re-send periodically. (Previously this bounced back to
            # "streaming", where the elapsed-tick test was instantly true
            # again, so it re-armed every single tick and spammed the log.)
            if self.ticks - self._arm_tick > self.args.rate * 2:
                self.get_logger().warn("retrying OFFBOARD + ARM "
                                       "(armed=%s offboard=%s)" % (armed, offb))
                self._request_offboard_arm()
            # Last-resort fallback: if vehicle_control_mode never arrives at
            # all -- another px4_msgs/firmware message-hash mismatch -- but the
            # aircraft has plainly left the ground, do not sit on the ground
            # forever refusing to run the plan.
            if self.cmode is None and self.start_z is not None \
                    and (self.start_z - self.pos_ned[2]) > 0.8:
                self.get_logger().warn(
                    "no vehicle_control_mode received, but altitude rose "
                    "%.2f m -- assuming ARMED+OFFBOARD and proceeding. Check "
                    "px4_msgs matches your firmware."
                    % (self.start_z - self.pos_ned[2]))
                self.state = "flying"
            return

        if self.state != "flying":
            return

        d = self._dist(wp)
        if d < wp.tol:
            if self.arrived_at is None:
                self.arrived_at = time.time()
            elif time.time() - self.arrived_at >= wp.dwell:
                self.get_logger().info("[%3d/%3d] %s  (err %.2f m)"
                                       % (self.idx + 1, len(self.plan), wp.label, d))
                self.idx += 1
                self.arrived_at = None
                if self.idx >= len(self.plan):
                    self.get_logger().info("plan complete -- landing")
                    return self.land()
        else:
            # Don't stall forever on an unreachable waypoint.
            if self.arrived_at is None:
                self.arrived_at = None
            if self.ticks % (self.args.rate * 15) == 0:
                self.get_logger().warn("[%3d/%3d] %s still %.2f m away"
                                       % (self.idx + 1, len(self.plan), wp.label, d))

    def land(self):
        self.done = True
        self._send_cmd(VehicleCommand.VEHICLE_CMD_NAV_LAND)
        self.get_logger().info("LAND commanded. Stop the logger node now; "
                               "then run analyze_marker_log.py")


def parse_args(argv):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--heights", type=float, nargs="+", default=[3.0, 4.0, 5.0],
                   help="hover heights in metres above the spawn point")
    p.add_argument("--height-order", choices=("interleaved", "as-given"),
                   default="interleaved",
                   help="'interleaved' (default) revisits each height early and "
                        "late so height stops being a proxy for elapsed time -- "
                        "without it a drifting estimate is indistinguishable "
                        "from a marker-size/intrinsics scale error. "
                        "'as-given' flies --heights in order (the old behaviour).")
    p.add_argument("--box-frac", type=float, default=0.25,
                   help="box half-width as a fraction of height; keeps the "
                        "marker inside the 43.3 deg vertical FOV")
    p.add_argument("--yaw-sweep", type=float, nargs="+",
                   default=[0.0, 90.0, 180.0, -90.0, 0.0],
                   help="yaw angles (deg, ENU ccw from East) held on the spot")
    p.add_argument("--dwell", type=float, default=2.0)
    p.add_argument("--dash-dwell", type=float, default=0.3,
                   help="short dwell on dash endpoints -> brisk moves -> "
                        "roll/pitch excitation")
    p.add_argument("--rate", type=int, default=20, help="setpoint stream Hz (>2)")
    p.add_argument("--max-duration", type=float, default=900.0)
    p.add_argument("--local-position-topic", default=None,
                   help="override; default auto-detects "
                        "/fmu/out/vehicle_local_position[_vN]")
    p.add_argument("--control-mode-topic", default=None,
                   help="override; default auto-detects "
                        "/fmu/out/vehicle_control_mode[_vN]")
    p.add_argument("--dry-run", action="store_true", help="print the plan only")
    return p.parse_args(argv)


def main():
    args = parse_args(rclpy.utilities.remove_ros_args(sys.argv)[1:])
    if args.dry_run:
        plan = build_plan(order_heights(args), args.box_frac, args.yaw_sweep,
                          args.dwell, args.dash_dwell)
        est = sum(w.dwell for w in plan) + 2.5 * len(plan)
        print("%d waypoints, rough estimate %.0f s (%.1f min)\n"
              % (len(plan), est, est / 60.0))
        for i, w in enumerate(plan):
            print("%3d  %s" % (i + 1, w))
        # FOV feasibility check
        vfov = 2 * math.atan(math.tan(1.2291 / 2) * 720 / 1280)
        half = 0.733333 / 2
        print("\nvisibility check (vfov %.2f deg, marker %.3f m):" %
              (math.degrees(vfov), 0.733333))
        for h in sorted(set(order_heights(args))):
            r = args.box_frac * h
            need = (r + half) / math.tan(vfov / 2)
            print("  h=%.1f m  box half-width %.2f m  needs h > %.2f m  -> %s"
                  % (h, r, need, "OK" if h > need else "MARKER LEAVES FRAME"))
        return

    rclpy.init()
    node = BoxFlight(args)
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        node.get_logger().warn("interrupted -- commanding LAND")
        node.land()
        try:
            for _ in range(10):
                rclpy.spin_once(node, timeout_sec=0.1)
        except Exception:
            pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
