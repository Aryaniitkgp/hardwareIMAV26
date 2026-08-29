#!/usr/bin/env python3
"""
Resolve PX4 uXRCE-DDS topic names at runtime.

PX4 VERSIONS its DDS topics: the same uORB message is published as
`/fmu/out/vehicle_local_position`, `..._v1`, `..._v2`, ... depending on the
firmware revision.  Which suffix is live is a property of the RUNNING BINARY,
not of the source tree -- `src/modules/uxrce_dds_client/dds_topics.yaml` can
easily disagree with the px4 binary you are actually flying (it does on this
machine: the yaml says `vehicle_local_position`, the binary publishes
`vehicle_local_position_v1` and `vehicle_status_v3`).

Hardcoding either spelling breaks on the next PX4 bump, and it breaks SILENTLY:
the subscription is created, the topic name appears in `ros2 topic list`
because your own subscriber conjured it, and you sit there with
"Publisher count: 0" wondering why no data arrives.

So: probe the graph and pick the variant that actually has a publisher.
"""

import re
import time

import rclpy


def _version_of(name):
    m = re.search(r"_v(\d+)$", name)
    return int(m.group(1)) if m else 0


def resolve(node, base, timeout=15.0, poll=0.25):
    """Return the live topic name for `base`, or None.

    `base` is the unversioned name, e.g. "/fmu/out/vehicle_local_position".
    Prefers a variant with a live publisher; among several, the highest
    version wins.
    """
    pattern = re.compile(r"^" + re.escape(base) + r"(_v\d+)?$")
    deadline = time.time() + timeout
    seen = []
    while True:
        seen = sorted((n for n, _ in node.get_topic_names_and_types()
                       if pattern.match(n)), key=_version_of)
        live = [n for n in seen if node.count_publishers(n) > 0]
        if live:
            return max(live, key=_version_of)
        if time.time() >= deadline:
            break
        rclpy.spin_once(node, timeout_sec=poll)
    # Nothing publishing yet.  Fall back to the highest variant that at least
    # exists, else the bare base, so a node started before PX4 still works once
    # PX4 comes up -- but say so loudly.
    fallback = max(seen, key=_version_of) if seen else base
    node.get_logger().warn(
        "no publisher found for %s (or any _vN variant) after %.0fs; "
        "falling back to %s. Candidates seen: %s"
        % (base, timeout, fallback, seen or "none"))
    return fallback


def warn_if_silent(node, topic, received, elapsed_s):
    """Call periodically. Flags the failure mode `resolve()` cannot see.

    A topic can have a live publisher and still deliver NOTHING, when the
    publisher's message definition does not match the installed px4_msgs
    (a type-hash mismatch). It looks healthy from `ros2 topic info`
    (Publisher count: 1) and empty from `ros2 topic echo`. On this setup
    `/fmu/out/vehicle_status_v3` and `/fmu/out/failsafe_flags` both behave
    that way, while vehicle_control_mode / vehicle_local_position_v1 /
    vehicle_attitude are fine.
    """
    if received or elapsed_s < 5.0:
        return False
    if node.count_publishers(topic) > 0:
        node.get_logger().error(
            "%s has %d publisher(s) but has delivered NO messages in %.0fs -- "
            "this is almost certainly a message-hash mismatch between your "
            "px4_msgs build and the running firmware. Verify with: "
            "ros2 topic echo --once %s"
            % (topic, node.count_publishers(topic), elapsed_s, topic))
    else:
        node.get_logger().warn("%s still has no publisher after %.0fs"
                               % (topic, elapsed_s))
    return True


def resolve_all(node, bases, timeout=15.0):
    """Resolve several topics, logging what each mapped to."""
    out = {}
    for base in bases:
        name = resolve(node, base, timeout=timeout)
        out[base] = name
        if name != base:
            node.get_logger().info("topic %s -> %s (versioned by this PX4 build)"
                                   % (base, name))
        else:
            node.get_logger().info("topic %s" % name)
        timeout = min(timeout, 3.0)      # first one absorbs discovery latency
    return out
