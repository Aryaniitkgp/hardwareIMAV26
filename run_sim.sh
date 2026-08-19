#!/bin/bash
# Launch PX4 SITL + Gazebo on the NVIDIA GPU, headless by default.
#
# Without the three GPU vars below, this hybrid Intel/NVIDIA laptop renders
# the cameras on the Intel iGPU through Mesa software paths: EGL fails with
# "failed to create dri2 screen" and the simulator drops to ~0.27 real-time
# factor. Forcing the NVIDIA vendor library gets it back to ~1.0.
#
# Defaults to HEADLESS=1: this machine has only 7.5 GB RAM and typically
# ~1.8 GB available with Firefox/VS Code already open, and the gz GUI client
# alone costs ~700 MB on top of the ~900 MB server. Headless is the
# difference between fitting and swapping.
#
# Usage:
#   ./run_sim.sh                       # default pose, headless
#   ./run_sim.sh "0,2,0.5,0,0,-1.5708" # custom PX4_GZ_MODEL_POSE
#   HEADLESS=0 ./run_sim.sh            # with GUI (needs more RAM headroom)
#   SKIP_MEM_CHECK=1 ./run_sim.sh      # bypass the low-memory warning

set -e

export __NV_PRIME_RENDER_OFFLOAD=1
export __GLX_VENDOR_LIBRARY_NAME=nvidia
export __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/10_nvidia.json

HEADLESS="${HEADLESS:-1}"
export HEADLESS

# Measured cost: gz sim (server) alone runs ~900 MB, +~700 MB more if the
# GUI client is also up. 2000 MB is set as the floor for headless so there's
# still room left for the ROS 2 bridge and whatever else you launch next
# (stereo_odometry, the VIO converter, ...); GUI mode needs more on top of
# that so the threshold is raised accordingly.
MIN_AVAILABLE_MB=2000
if [ "$HEADLESS" != "1" ]; then
    MIN_AVAILABLE_MB=2700
fi

if [ -z "$SKIP_MEM_CHECK" ]; then
    available_mb=$(awk '/MemAvailable/ {print int($2/1024)}' /proc/meminfo)
    if [ "$available_mb" -lt "$MIN_AVAILABLE_MB" ]; then
        echo "WARNING: only ${available_mb} MB RAM available (want >= ${MIN_AVAILABLE_MB} MB for $([ "$HEADLESS" = "1" ] && echo headless || echo GUI) mode)."
        echo "This machine has 7.5 GB total RAM and can start swapping heavily under this load,"
        echo "which shows up as the whole desktop freezing for seconds at a time."
        echo
        echo "Biggest RAM users right now:"
        ps aux --sort=-%mem --no-headers | head -5 | awk '{printf "  %6.1f%%  %6s MB  %s\n", $4, int($6/1024), $11}'
        echo
        echo "Consider closing Firefox / extra VS Code windows first, or rerun with"
        echo "SKIP_MEM_CHECK=1 to launch anyway."
        read -r -p "Continue anyway? [y/N] " reply
        case "$reply" in
            [yY]|[yY][eE][sS]) ;;
            *) echo "Aborted."; exit 1 ;;
        esac
    fi
fi

POSE="${1:-0,2,0.5,0,0,-1.5708}"

cd /home/aryan/PX4-Autopilot || exit 1
echo "Launching (HEADLESS=$HEADLESS, pose=$POSE)..."
PX4_GZ_WORLD=landing_pad PX4_GZ_MODEL_POSE="$POSE" exec make px4_sitl gz_x500_dual_cam
