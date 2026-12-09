#!/usr/bin/env bash
# Build racestack's slam_node from its current source into a folder of your choice, without writing into the racestack
# checkout (mounted read-only). Same steps as racestack's ros/slam_install.sh, so the result is an ament prefix
# <build_dir>/prefix with package unicorn_slam_nodes (slam_node + race_sim_slam.launch.xml).
#
#   RACESTACK=<racestack checkout> scripts/fullstack/build_slam_node.sh <build_dir>
#   SLAM_BUILD=<build_dir> scripts/fullstack/run_fullstack.sh ...      (use it instead of racestack's target/slam-ros)
#
# Environment: STACK_IMAGE (default unicorn-rust:jazzy), JOBS (cargo jobs, default 4).
# The cargo registry cache is copied once from racestack's ros/.cargo-home into <build_dir>/cargo-home.
# Writes <build_dir>/build_info.txt (racestack and lidar2d-slam commits, binary sha256). About 8 min on 4 jobs.
set -euo pipefail
BUILD=$(realpath -m "${1:?build dir}")
HERE=$(cd "$(dirname "$0")/../.." && pwd)
PY=${PY:-$(command -v python || true)}
RACESTACK=${RACESTACK:-${UNICORN_RS:-$("$PY" -c "from unicorn_sim import paths; print(paths.racestack())" 2>/dev/null || true)}}
[ -n "$RACESTACK" ] && [ -f "$RACESTACK/ros/slam_install.sh" ] || { echo "RACESTACK must point at a racestack checkout (got '$RACESTACK')"; exit 2; }
RACESTACK=$(realpath "$RACESTACK")
STACK_IMAGE=${STACK_IMAGE:-unicorn-rust:jazzy}
mkdir -p "$BUILD"
[ -d "$BUILD/cargo-home" ] || { [ -d "$RACESTACK/ros/.cargo-home" ] && cp -a "$RACESTACK/ros/.cargo-home" "$BUILD/cargo-home" || mkdir -p "$BUILD/cargo-home"; }
docker run --rm --init --user "$(id -u):$(id -g)" -e HOME=/tmp -e CARGO_HOME=/slambuild/cargo-home \
    -e CARGO_TARGET_DIR=/slambuild -e JOBS="${JOBS:-4}" \
    -v "$(dirname "$RACESTACK"):/work:ro" -v "$BUILD:/slambuild" -w /work/unicorn-rs "$STACK_IMAGE" \
    bash -c 'source /opt/ros/jazzy/setup.bash; exec bash ros/slam_install.sh'
[ -x "$BUILD/release/slam_node" ] || { echo "[build] no slam_node in $BUILD/release"; exit 1; }
{
  echo "built: $(date '+%Y-%m-%d %H:%M %z')"
  echo "racestack: $(git -C "$RACESTACK" rev-parse HEAD) $(git -C "$RACESTACK" status --porcelain --untracked-files=no | wc -l) modified tracked files"
  echo "lidar2d-slam (crates/unicorn-slam): $(git -C "$RACESTACK/crates/unicorn-slam" rev-parse HEAD 2>/dev/null || echo '?')"
  echo "slam_node sha256: $(sha256sum "$BUILD/release/slam_node" | cut -d' ' -f1)"
} | tee "$BUILD/build_info.txt"
