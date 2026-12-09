#!/usr/bin/env bash
# The whole racestack pipeline on the sim car, as on the real car (docs/fullstack_sim.md): mapping run -> map clean-up
# -> raceline (the stack's own planner) -> overlay -> race on the stack's own localization -> lap table and figures.
#
#   RACESTACK=<built racestack checkout> scripts/fullstack/run_stack_all.sh <out_dir> [race seconds]    (= racing-sim stack all)
#
# Needs: Docker image $STACK_IMAGE (default unicorn-rust:jazzy), a built racestack (target/release/unicorn-globalplan, ros/.install,
# target/slam-ros/prefix; TUTORIAL 2-2), one free GPU slot. About 8 min.
# Environment: SPEED_SCALE (default 0.4), LAPS (mapping laps, default 2), TRACK (default hall_oval_v1), plus the
# variables of run_fullstack.sh (DOMAIN, SEED, SIM_CPUS, STACK_CPUS, SLAM_BUILD, MAP_IMU, ...). LOCALIZE_ON=raw: race on the raw
# SLAM map even when a .pbstream was written.
set -euo pipefail
OUT=$(realpath -m "${1:?out dir}")
RACE_S=${2:-130}
HERE=$(cd "$(dirname "$0")/../.." && pwd)
PY=${PY:-$(command -v python)}
RACESTACK=${RACESTACK:-${UNICORN_RS:-$("$PY" -c "from unicorn_sim import paths; print(paths.racestack())" 2>/dev/null || true)}}
[ -n "$RACESTACK" ] && RACESTACK=$(realpath "$RACESTACK")
GLOBALPLAN=""                 # racestack README `cargo build --release` -> target/release; older lab builds: target/unicorn-globalplan/release
for g in target/release/unicorn-globalplan target/unicorn-globalplan/release/unicorn-globalplan; do
  [ -n "$RACESTACK" ] && [ -x "$RACESTACK/$g" ] && { GLOBALPLAN=$RACESTACK/$g; break; }
done
[ -n "$GLOBALPLAN" ] || {
  echo "RACESTACK must point at a built racestack checkout with target/release/unicorn-globalplan (cargo build --release; got '$RACESTACK')"; exit 2; }
export RACESTACK PY
MAP=${MAP:-hall_oval_slam}
FS=$HERE/scripts/fullstack
mkdir -p "$OUT"
echo "[stack] 1/5 mapping run (slam_node mapping + scripted driver, ${LAPS:-2} laps)"
"$FS/run_fullstack.sh" map "$OUT/a_map" "${LAPS:-2}"
[ -f "$OUT/a_map/slam/$MAP.pgm" ] || { echo "[stack] no map written (see $OUT/a_map/slam.log)"; exit 1; }
echo "[stack] 2/5 map clean-up + raceline"
"$PY" "$FS/make_stack_map.py" "$OUT/a_map/slam/$MAP" "$OUT/c_map/$MAP" --clean component
"$GLOBALPLAN" --stack-root "$RACESTACK/ros/.install/share" --map "$MAP" \
    --map-dir "$OUT/c_map/$MAP" --output "$OUT/c_map/$MAP/global_waypoints.json" > "$OUT/globalplan.log" 2>&1 \
    || { echo "[stack] raceline planner failed (see $OUT/globalplan.log)"; exit 1; }
echo "[stack] 3/5 overlay (speed x ${SPEED_SCALE:-0.4}, the car's controller and state machine values)"
"$PY" "$FS/make_fullstack_overlay.py" "$OUT/overlay" --map-dir "$OUT/c_map/$MAP" --speed-scale "${SPEED_SCALE:-0.4}" \
    --controller-from "$HERE/config/stack/controller.yaml" --sm-from "$HERE/config/stack/state_machine_params.yaml"
M=$OUT/overlay/share/stack_master/maps/$MAP
cp "$OUT/a_map/slam/$MAP.pgm" "$M/${MAP}_raw.pgm"
sed "s/image: $MAP.pgm/image: ${MAP}_raw.pgm/" "$OUT/a_map/slam/$MAP.yaml" > "$M/${MAP}_raw.yaml"
# slam_node localizes on the mapping run's .pbstream (its pose graph, written by builds from 2026-11-16 on), else on the raw
# SLAM map (the 2026-11-16 04:39 build writes no .pbstream). LOCALIZE_ON=raw forces the raw map.
if [ -f "$M/$MAP.pbstream" ] && [ "${LOCALIZE_ON:-pbstream}" != raw ]; then SLAM_MAP=/overlay/share/stack_master/maps/$MAP/$MAP.pbstream
else SLAM_MAP=/overlay/share/stack_master/maps/$MAP/${MAP}_raw.yaml; fi
echo "[stack] 4/5 race ($RACE_S s on the stack's own localization, map $(basename "$SLAM_MAP"))"
SEED=${SEED:-1} OVERLAY=$OUT/overlay SLAM_MAP=$SLAM_MAP "$FS/run_fullstack.sh" race "$OUT/d_race" "$RACE_S"
echo "[stack] 5/5 analysis"
"$PY" "$FS/analyze_fullstack.py" "$OUT" --runs d_race --layout "${TRACK:-hall_oval_v1}" --speed-scale "${SPEED_SCALE:-0.4}" || true
echo "[stack] done: $OUT (laps.md, fig_topview.png, gif_lap.gif)"
