#!/usr/bin/env bash
# Speed tuning on one map: re-run only the race (no new mapping, no new raceline) of a finished run_stack_all.sh output
# at several speed scales, each with its own overlay, then the lap table of each.
#
#   RACESTACK=... TRACK=<layout> MAP=<map name> scripts/fullstack/race_sweep.sh <run_stack_all out dir> "0.5 0.6 0.7" [race s]
#
# Writes <out>/sweep/s<scale>/{overlay,d_race,laps.md,...}. Extra overlay options (e.g. a controller file) through
# CONTROLLER_FROM (default config/stack/controller.yaml) and SM_FROM. Same environment as run_stack_all.sh.
set -euo pipefail
BASE=$(realpath "${1:?run_stack_all out dir}")
SCALES=${2:?scales}
RACE_S=${3:-130}
HERE=$(cd "$(dirname "$0")/../.." && pwd)
FS=$HERE/scripts/fullstack
PY=${PY:-$(command -v python)}
MAP=${MAP:-hall_oval_slam}
CTRL=${CONTROLLER_FROM:-$HERE/config/stack/controller.yaml}
SM=${SM_FROM:-$HERE/config/stack/state_machine_params.yaml}
TAGSUF=${TAG_SUFFIX:-}
for S in $SCALES; do
  OUT=$BASE/sweep/s${S}${TAGSUF}
  mkdir -p "$OUT"
  ln -sfn "$BASE/a_map" "$OUT/a_map" 2>/dev/null || true
  "$PY" "$FS/make_fullstack_overlay.py" "$OUT/overlay" --map-dir "$BASE/c_map/$MAP" --speed-scale "$S" \
      --controller-from "$CTRL" --sm-from "$SM" > "$OUT/overlay.log" 2>&1
  M=$OUT/overlay/share/stack_master/maps/$MAP
  cp "$BASE/a_map/slam/$MAP.pgm" "$M/${MAP}_raw.pgm"
  sed "s/image: $MAP.pgm/image: ${MAP}_raw.pgm/" "$BASE/a_map/slam/$MAP.yaml" > "$M/${MAP}_raw.yaml"
  if [ -f "$M/$MAP.pbstream" ] && [ "${LOCALIZE_ON:-pbstream}" != raw ]; then SLAM_MAP=/overlay/share/stack_master/maps/$MAP/$MAP.pbstream
  else SLAM_MAP=/overlay/share/stack_master/maps/$MAP/${MAP}_raw.yaml; fi
  echo "[sweep] scale $S: race ${RACE_S} s -> $OUT"
  SEED=${SEED:-1} OVERLAY=$OUT/overlay SLAM_MAP=$SLAM_MAP bash "$FS/run_fullstack.sh" race "$OUT/d_race" "$RACE_S" > "$OUT/race.log" 2>&1 || true
  "$PY" "$FS/analyze_fullstack.py" "$OUT" --runs d_race --layout "${TRACK:-hall_oval_v1}" > "$OUT/analyze.log" 2>&1 || true
  grep -A12 -i "lap" "$OUT/laps.md" 2>/dev/null | head -14 || true
done
