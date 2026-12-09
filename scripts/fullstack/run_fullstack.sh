#!/usr/bin/env bash
# The Rust racing stack (unicorn-rs, unchanged, Docker) from scratch on the Isaac car in hall v2 with a duct track.
#
#   scripts/fullstack/run_fullstack.sh check <out_dir> [seconds]   sim + scripted driving on the layout centre line (no stack)
#   scripts/fullstack/run_fullstack.sh map   <out_dir> [laps]      sim + slam_node mapping + map_drive; saves <out_dir>/$MAP.{pbstream,pgm,yaml}
#   OVERLAY=<prefix> scripts/fullstack/run_fullstack.sh race <out_dir> [seconds]
#                                                                  sim + race_sim_slam.launch.xml (slam_node localization on the
#                                                                  saved map -> /car_state/odom, the stack's planners/controller)
# Environment:
#   TRACK      duct layout (default hall_oval_v1)          MAP     map name (default hall_oval_slam)
#   DOMAIN     ROS_DOMAIN_ID (default 95)                  SEED    sim seed (default 1)
#   SENSORS    sim sensors (default scan,mid360,imu)       SIMCAR  car options (default O3 F + the car's sensors and maps)
#   SPEED      map/check drive speed [m/s] (default 1.2)   STARTUP race: seconds before engaging (default 20)
#   SIM_CPUS   taskset CPU list for the simulator          STACK_CPUS  docker --cpuset-cpus for the stack containers
#   SLAM_MAP   race: slam_node's map inside the container (default the overlay's .pbstream)
#   SIM_ARGS / LAUNCH_ARGS / SLAM_ARGS  extra arguments     PY  python of the Isaac env (default: active env)
#   RACESTACK   built racestack checkout, a real folder named unicorn-rs with a real ../unicorn-racing-stack next to it
#               (or racestack: in ~/.config/racing-sim/config.yaml, else ../unicorn-rs next to this sim checkout)
#   STACK_IMAGE the stack's Docker image (default unicorn-rust:jazzy, as racestack's README builds it)
#   SLAM_BUILD  slam_node build folder from scripts/fullstack/build_slam_node.sh (its prefix/ replaces racestack's
#               target/slam-ros/prefix for mapping and race; default: racestack's own build)
#   MAP_IMU=1   map: keep the IMU topic of slam_real_car_sim.yaml (default "": the 2026-11-16 build never starts mapping with it)
# Sim outputs: trace.csv (20 Hz, truth in F), sim_summary.json, sim.log. Stack outputs per phase (see below).
set -euo pipefail
PHASE=${1:?phase: check|map|race}
OUT=$(realpath -m "${2:?out dir}")
ARG3=${3:-}
HERE=$(cd "$(dirname "$0")/../.." && pwd)
RACESTACK=${RACESTACK:-${UNICORN_RS:-$(python -c "from unicorn_sim import paths; print(paths.racestack())" 2>/dev/null || true)}}
[ -n "$RACESTACK" ] && [ -d "$RACESTACK/ros" ] || { echo "RACESTACK must point at a built racestack (unicorn-rs) checkout (got '$RACESTACK')"; exit 2; }
RACESTACK=$(realpath "$RACESTACK")    # a real path: racestack's docker/run.sh mounts the parent folder
[ -d "$(dirname "$RACESTACK")/unicorn-racing-stack" ] || echo "[run] WARN: no real unicorn-racing-stack/ next to $RACESTACK (racestack's build needs it; docs/repos-stack.yaml)"
STACK_IMAGE=${STACK_IMAGE:-unicorn-rust:jazzy}
PY=${PY:-$(command -v python)}
TOOLPY=${TOOLPY:-$PY}
DOMAIN=${DOMAIN:-95}
TRACK=${TRACK:-hall_oval_v1}
MAP=${MAP:-hall_oval_slam}
SEED=${SEED:-1}
SENSORS=${SENSORS:-scan,mid360,imu}
SPEED=${SPEED:-1.2}
STARTUP=${STARTUP:-20}
SIMCAR=${SIMCAR:---dynamics physx --suspension real --o3 F --scan-like-real v3 --imu-noise cv7 --command-map car --imu-frame car}
LAYOUT=$HERE/unicorn_sim/worlds/duct/layouts/$TRACK.yaml
mkdir -p "$OUT"
TAG=rsim-fs-$PHASE-$$
TASKSET=""; [ -n "${SIM_CPUS:-}" ] && TASKSET="taskset -c $SIM_CPUS"
CPUSET=""; [ -n "${STACK_CPUS:-}" ] && CPUSET="--cpuset-cpus=$STACK_CPUS"
DOCK=(docker run --rm --init --network host --ipc host --user "$(id -u):$(id -g)" $CPUSET -e HOME=/tmp
      -e RMW_IMPLEMENTATION=rmw_cyclonedds_cpp -e ROS_DOMAIN_ID="$DOMAIN" -e ROS_LOG_DIR=/tmp/roslog
      -v "$RACESTACK:/work/unicorn-rs:ro" -v "$HERE:/hm:ro" -v "$OUT:/out" -w /work/unicorn-rs)
SLAMPFX=/work/unicorn-rs/target/slam-ros/prefix
if [ -n "${SLAM_BUILD:-}" ]; then      # its prefix links slam_node as /slambuild/release/slam_node (CARGO_TARGET_DIR at build)
  SLAM_BUILD=$(realpath "$SLAM_BUILD")
  [ -x "$SLAM_BUILD/release/slam_node" ] && [ -d "$SLAM_BUILD/prefix" ] || { echo "SLAM_BUILD has no release/slam_node + prefix/ (got '$SLAM_BUILD')"; exit 2; }
  DOCK+=(-v "$SLAM_BUILD:/slambuild:ro"); SLAMPFX=/slambuild/prefix
  echo "[run] slam_node from $SLAM_BUILD ($(sha256sum "$SLAM_BUILD/release/slam_node" | cut -c1-12))"
fi
ENVSH='source /opt/ros/jazzy/setup.bash; source ros/.msgs/install/setup.bash;
export AMENT_PREFIX_PATH=${OVL:+$OVL:}'"$SLAMPFX"':/work/unicorn-rs/ros/.install:$AMENT_PREFIX_PATH'
PIDS=()
cleanup() {
  for c in $(docker ps -q --filter "name=$TAG"); do docker rm -f "$c" >/dev/null 2>&1 || true; done
  [ -n "${SIM_PID:-}" ] && kill "$SIM_PID" 2>/dev/null || true
  for p in "${PIDS[@]:-}"; do [ -n "$p" ] && kill "$p" 2>/dev/null || true; done
}
trap cleanup EXIT INT TERM

start_sim() {   # $1 = seconds, rest = extra sim args
  local secs=$1; shift
  echo "[run] load: $(cut -d' ' -f1-3 /proc/loadavg)" | tee "$OUT/load_start.txt"
  OMNI_KIT_ACCEPT_EULA=YES PYTHONPATH="$HERE${PYTHONPATH:+:$PYTHONPATH}" $TASKSET "$PY" "$HERE/scripts/ros2_sim.py" \
    --track "$TRACK" --sensors "$SENSORS" $SIMCAR --domain "$DOMAIN" --seed "$SEED" --seconds "$secs" \
    --trace "$OUT/trace.csv" --summary "$OUT/sim_summary.json" "$@" ${SIM_ARGS:-} > "$OUT/sim.log" 2>&1 &
  SIM_PID=$!
  echo "[run] simulator pid $SIM_PID (log: $OUT/sim.log)"
  for _ in $(seq 1 600); do
    grep -q "\[ros2_sim\] ready" "$OUT/sim.log" 2>/dev/null && return 0
    kill -0 "$SIM_PID" 2>/dev/null || { echo "[run] simulator exited early"; tail -20 "$OUT/sim.log"; exit 1; }
    sleep 1
  done
  echo "[run] simulator did not become ready"; exit 1
}

stop_sim() {
  [ -n "${SIM_PID:-}" ] || return 0
  kill -INT "$SIM_PID" 2>/dev/null || true
  for _ in $(seq 1 60); do kill -0 "$SIM_PID" 2>/dev/null || break; sleep 1; done
  kill "$SIM_PID" 2>/dev/null || true
  wait "$SIM_PID" 2>/dev/null || true
  SIM_PID=
  echo "[run] load at end: $(cut -d' ' -f1-3 /proc/loadavg)" | tee "$OUT/load_end.txt"
  grep "\[ros2_sim\] t=\|\[ros2_sim\] done" "$OUT/sim.log" | tail -4 | cut -c1-400
}

case "$PHASE" in
check)
  DUR=${ARG3:-20}
  start_sim "$((DUR + 15))" --no-map-publish
  "${DOCK[@]}" --name "$TAG-snap" "$STACK_IMAGE" bash -c "$ENVSH; python3 /hm/scripts/fullstack/scan_snapshot.py \
      --out /out/snapshot_start.json" > "$OUT/snapshot.log" 2>&1 || true
  "${DOCK[@]}" --name "$TAG-drive" "$STACK_IMAGE" bash -c "$ENVSH; python3 /hm/scripts/fullstack/map_drive.py \
      --layout /hm/unicorn_sim/worlds/duct/layouts/$TRACK.yaml --speed $SPEED --laps 100 --settle 2 & P=\$!; sleep $DUR; kill \$P; wait \$P" \
      > "$OUT/drive.log" 2>&1 || true
  stop_sim
  ;;
map)
  LAPS=${ARG3:-2}
  mkdir -p "$OUT/slam"
  # slam_node mapping parameters: the stack's real-car-in-sim config (ros/config/slam_real_car_sim.yaml) in mapping mode
  "$TOOLPY" -I - "$RACESTACK/ros/config/slam_real_car_sim.yaml" "$OUT/slam_mapping.yaml" "/out/slam/$MAP" "${MAP_IMU:-0}" <<'EOF'
import sys, yaml
y = yaml.safe_load(open(sys.argv[1]))
p = y["slam_node"]["ros__parameters"]
p.update(mode="mapping", map_output=sys.argv[3], scan_topic="/scan", floor_mask=True, publish_to_tf=False,
         odom_out_topic="/slam/odom", map_publish_period_s=10.0)
if sys.argv[4] != "1":
    p["imu_topic"] = ""
yaml.safe_dump(y, open(sys.argv[2], "w"), sort_keys=False)
EOF
  start_sim 3000 --no-map-publish --scan-topic /scan
  "${DOCK[@]}" -d --name "$TAG-slam" "$STACK_IMAGE" bash -c "$ENVSH; exec ros2 run unicorn_slam_nodes slam_node \
      --ros-args --params-file /out/slam_mapping.yaml ${SLAM_ARGS:-} > /out/slam.log 2>&1" >/dev/null
  sleep 3
  "${DOCK[@]}" --name "$TAG-drive" "$STACK_IMAGE" bash -c "$ENVSH; python3 /hm/scripts/fullstack/map_drive.py \
      --layout /hm/unicorn_sim/worlds/duct/layouts/$TRACK.yaml --speed $SPEED --laps $LAPS --settle 3 --write-map \
      --log /out/map_drive.json" > "$OUT/drive.log" 2>&1 || true
  docker logs "$TAG-slam" > "$OUT/slam_container.log" 2>&1 || true
  docker rm -f "$TAG-slam" >/dev/null 2>&1 || true
  stop_sim
  ls -la "$OUT/slam" || true
  ;;
race)
  DUR=${ARG3:-150}
  : "${OVERLAY:?OVERLAY not set (make_fullstack_overlay.py prefix)}"
  OVERLAY=$(realpath "$OVERLAY")
  MAPYAML=$OVERLAY/share/stack_master/maps/$MAP/$MAP.yaml
  start_sim "$((DUR + STARTUP + 60))" --map "$MAPYAML" --scan-topic /scan_raw --initialpose-topic /sim/initialpose \
      --odom-topic /sim/truth/odom --no-map-tf
  # racestack' ros/run_scenario.py reads /work/unicorn-racing-stack/stack_master/maps/f/global_waypoints.json (fixed path, used
  # only for an opponent car): give it this map's raceline so the racestack checkout alone is enough
  WPMOUNT=(-v "$OVERLAY/share/stack_master/maps/$MAP/global_waypoints.json:/work/unicorn-racing-stack/stack_master/maps/f/global_waypoints.json:ro")
  "${DOCK[@]}" --name "$TAG-stack" -v "$OVERLAY:/overlay:ro" "${WPMOUNT[@]}" -e OVL=/overlay "$STACK_IMAGE" bash -c "$ENVSH;
      python3 /hm/scripts/fullstack/record_odom.py --out /out/odom_est_truth.csv --seconds $((DUR + STARTUP + 5)) &
      python3 /hm/scripts/fullstack/init_pose.py --pose ${INIT_POSE:-0,0,0} --check-topic /car_state/odom --tol ${INIT_TOL:-1.0} --timeout $((STARTUP + 40)) \
          --log /out/init_pose.json > /out/init_pose.log 2>&1 &
      exec python3 ros/run_scenario.py --launch 'unicorn_slam_nodes race_sim_slam.launch.xml' --duration $DUR --startup $STARTUP \
        --out /out/scenario.json --log /out/launch.log --map $MAP --args map:=$MAP sim_backend:=isaac use_zoo_driver:=false \
        mux:=simple_mux_node slam_map:=${SLAM_MAP:-/overlay/share/stack_master/maps/$MAP/$MAP.pbstream} slam_params:=/overlay/slam_fullstack.yaml \
        slam_floor_mask:=true ${LAUNCH_ARGS:-}" > "$OUT/scenario.log" 2>&1 || true
  stop_sim
  ;;
*) echo "phase must be check, map or race"; exit 2 ;;
esac
echo "[run] results in $OUT"
