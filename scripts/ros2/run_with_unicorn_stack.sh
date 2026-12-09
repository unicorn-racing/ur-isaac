#!/usr/bin/env bash
# Run the Rust racing stack (unicorn-rs, in its Docker image) on the Isaac simulator.
#
#   scripts/ros2/run_with_unicorn_stack.sh [map] [seconds]
#
# Environment:
#   SENSORS   sensors the simulator publishes        (default scan,imu)
#   DYNAMICS  physx | single_track                   (default physx)
#   SIM_ARGS  extra arguments for scripts/ros2_sim.py
#   LAUNCH_ARGS extra arguments for race_sim.launch.xml (e.g. "use_zoo_driver:=true")
#   SLAM=1    run race_sim_slam.launch.xml instead: slam_node localizes on the simulated scan and
#             wheel odometry, the unicorn-next driver drives on its pose, and the live localization
#             error against the true pose is written to live.json
#   OUT       output directory                       (default /tmp/isaac_race_<map>)
#   DOCKER_ARGS extra arguments for the stack's docker run (e.g. "-e UR_SLAM_GRAPH_LOG=1": slam_node's pose-graph
#             diagnostics in launch.log)
#   DOMAIN    ROS_DOMAIN_ID                          (default 71)
#   PY        python of the Isaac environment        (default: python of the active conda env)
#   RACESTACK    built racestack (unicorn-rs) checkout (or racestack: in ~/.config/ur-isaac/config.yaml)
#   STACK_MAPS  stack_master folder with maps/<map>/ and config/SIM/sim.yaml (default \$RACESTACK/../unicorn-racing-stack/stack_master)
set -euo pipefail
MAP=${1:-f}
DUR=${2:-60}
HERE=$(cd "$(dirname "$0")/../.." && pwd)
RACESTACK=${RACESTACK:-${UNICORN_RS:-$(python -c "from ur_isaac import paths; print(paths.racestack())" 2>/dev/null || true)}}
[ -n "$RACESTACK" ] && [ -d "$RACESTACK/ros" ] || { echo "RACESTACK must point at a built racestack (unicorn-rs) checkout (got '$RACESTACK')"; exit 2; }
RACESTACK=$(realpath "$RACESTACK")
PY=${PY:-$(command -v python)}
OUT=${OUT:-/tmp/isaac_race_$MAP}
DOMAIN=${DOMAIN:-71}
SENSORS=${SENSORS:-scan,imu}
DYNAMICS=${DYNAMICS:-physx}
STACK=${STACK_MAPS:-$RACESTACK/../unicorn-racing-stack/stack_master}
mkdir -p "$OUT"
NAME=isaac-race-$$

cleanup() {
  docker rm -f "$NAME" >/dev/null 2>&1 || true
  [ -n "${SIM_PID:-}" ] && kill "$SIM_PID" 2>/dev/null || true
}
trap cleanup EXIT INT TERM

# 1. simulator on the host
OMNI_KIT_ACCEPT_EULA=YES "$PY" "$HERE/scripts/ros2_sim.py" \
  --map "$STACK/maps/$MAP/$MAP.yaml" --sim-yaml "$STACK/config/SIM/sim.yaml" \
  --scan-topic /scan_raw --initialpose-topic /sim/initialpose \
  --sensors "$SENSORS" --dynamics "$DYNAMICS" --domain "$DOMAIN" \
  --seconds "$((DUR + 40))" --summary "$OUT/sim_summary.json" ${SIM_ARGS:-} > "$OUT/sim.log" 2>&1 &
SIM_PID=$!
echo "[run] simulator pid $SIM_PID, waiting for it to come up (log: $OUT/sim.log)"
for _ in $(seq 1 240); do
  grep -q "\[ros2_sim\] ready" "$OUT/sim.log" 2>/dev/null && break
  kill -0 "$SIM_PID" 2>/dev/null || { echo "[run] simulator exited early"; tail -20 "$OUT/sim.log"; exit 1; }
  sleep 1
done
grep "\[ros2_sim\] ready" "$OUT/sim.log" || { echo "[run] simulator did not become ready"; exit 1; }

# 2. the stack in its container
docker run --rm --name "$NAME" --init --network host --ipc host --user "$(id -u):$(id -g)" \
  -e HOME=/tmp -e RMW_IMPLEMENTATION=rmw_cyclonedds_cpp -e ROS_DOMAIN_ID="$DOMAIN" -e ROS_LOG_DIR=/tmp/roslog \
  -v "$RACESTACK:/work/unicorn-rs" -v "$(dirname "$STACK"):/work/unicorn-racing-stack:ro" -v "$OUT:/out" -w /work/unicorn-rs ${DOCKER_ARGS:-} "${STACK_IMAGE:-unicorn-rust:jazzy}" bash -c '
    source /opt/ros/jazzy/setup.bash; source ros/.msgs/install/setup.bash
    export AMENT_PREFIX_PATH=/work/unicorn-rs/ros/.install:$AMENT_PREFIX_PATH
    if [ "'"${SLAM:-0}"'" = 1 ]; then
      export AMENT_PREFIX_PATH=/work/unicorn-rs/target/slam-ros/prefix:$AMENT_PREFIX_PATH
      python3 ros/slam_live_monitor.py /out/live.json '"$DUR"' > /out/monitor.log 2>&1 &
      exec python3 ros/run_scenario.py --launch "unicorn_slam_nodes race_sim_slam.launch.xml" --duration '"$DUR"' \
        --out /out/scenario.json --log /out/launch.log --map '"$MAP"' \
        --args map:='"$MAP"' sim_backend:=isaac localization:=slam slam_odom_topic:=/vesc/odom \
               use_zoo_driver:=true zoo_driver:=next mux:=simple_mux_node '"${LAUNCH_ARGS:-}"'
    fi
    exec python3 ros/run_scenario.py --duration '"$DUR"' --out /out/scenario.json --log /out/launch.log \
      --map '"$MAP"' --args map:='"$MAP"' sim_backend:=isaac '"${LAUNCH_ARGS:-}"'' > "$OUT/scenario.log" 2>&1 || true

kill "$SIM_PID" 2>/dev/null || true
wait "$SIM_PID" 2>/dev/null || true
SIM_PID=
echo "[run] simulator status lines:"
grep "\[ros2_sim\] t=\|\[ros2_sim\] done" "$OUT/sim.log" | tail -6
echo "[run] results in $OUT (scenario.json, sim_summary.json, launch.log)"
