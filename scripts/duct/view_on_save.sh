#!/usr/bin/env bash
# Keep the WebRTC view of a duct layout up to date: (re)start scripts/view_world.py with --track whenever the layout's
# track.json changes (the duct editor's Save). Run in tmux on the machine with the GPU.
#   PUBLIC_IP=<ip> scripts/duct/view_on_save.sh <layout name> [extra view_world.py args]
set -u
LAY=${1:?layout}; shift
cd "$(dirname "$0")/../.."
TJ=$(python - "$LAY" <<'PY'
import sys; from unicorn_sim.worlds.duct.layout import load_layout; print(load_layout(sys.argv[1]).track_path)
PY
)
HALL=$(python - "$LAY" <<'PY'
import sys; from unicorn_sim.worlds.duct.layout import load_layout; print(load_layout(sys.argv[1]).hall)
PY
)
while true; do
  M=$(stat -c %Y "$TJ")
  python scripts/view_world.py --world "$HALL" --track "$LAY" --path track --livestream 1 "$@" &
  P=$!
  echo "[view_on_save] started (pid $P) for $TJ"
  while kill -0 $P 2>/dev/null && [ "$(stat -c %Y "$TJ")" = "$M" ]; do sleep 2; done
  kill $P 2>/dev/null; sleep 4; kill -9 $P 2>/dev/null
  echo "[view_on_save] $TJ changed: restarting"
done
