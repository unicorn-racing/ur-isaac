#!/usr/bin/env bash
# Install everything the simulator needs into one new conda environment (no sudo):
#   Python 3.12, Isaac Sim 6.2.0 (pip), Isaac Lab v3.0.0 (git tag, cloned into the workspace),
#   and this repo (ur_isaac: car, sensors, worlds, the ur-isaac command). The car and hall USDs come separately
#   (ur-isaac fetch-assets, repo sim-assets).
#
#   bash sim/install.sh [workspace]          workspace = the folder holding sim/ (default: sim/..)
#
# Environment: UR_ISAAC_ENV  conda env name (default ur-isaac; the old RACING_SIM_ENV is still read)
#              ISAACLAB_DIR    an existing Isaac Lab v3.0.0 checkout to use instead of cloning one
# Takes 15-40 min and about 30 GB (most of it the Isaac Sim wheels). Logs to <workspace>/install-<env>.log.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
WS=$(realpath "${1:-$HERE/..}")
ENV=${UR_ISAAC_ENV:-${RACING_SIM_ENV:-ur-isaac}}
LOG=$WS/install-$ENV.log
# packages in ~/.local/lib/python3.12 (pip install --user) would leak into the env: keep them out, here and on activate
export PYTHONNOUSERSITE=1
say() { echo "[install $(date +%H:%M:%S)] $*" | tee -a "$LOG"; }
: > "$LOG"

command -v conda >/dev/null || { echo "conda not found: install Miniforge first (https://github.com/conda-forge/miniforge)"; exit 1; }
command -v git >/dev/null || { echo "git not found"; exit 1; }
for t in gcc g++ make; do command -v $t >/dev/null || { echo "$t not found: Isaac Lab builds a few packages (Ubuntu: sudo apt install build-essential)"; exit 1; }; done
command -v nvidia-smi >/dev/null || { echo "nvidia-smi not found: an NVIDIA driver (535+) is needed"; exit 1; }
FREE=$(df -BG --output=avail "$WS" | tail -1 | tr -dc 0-9)
[ "$FREE" -ge 40 ] || { echo "only ${FREE} GB free in $WS; about 40 GB are needed"; exit 1; }

if conda env list | awk '{print $1}' | grep -qx "$ENV"; then
  say "conda env $ENV exists already: reusing it"
else
  say "1/5 conda env $ENV (python 3.12)"
  conda create -y -q -n "$ENV" python=3.12 >> "$LOG" 2>&1
fi
PREFIX=$(conda run -n "$ENV" python -c "import sys; print(sys.prefix)")
PY=$PREFIX/bin/python
"$PY" -m pip install -q --upgrade pip >> "$LOG" 2>&1

say "2/5 Isaac Sim 6.2.0 (pip, the longest step)"
"$PY" -m pip install 'isaacsim[all,extscache]==6.2.0' --extra-index-url https://pypi.nvidia.com >> "$LOG" 2>&1

ISAACLAB=${ISAACLAB_DIR:-$WS/IsaacLab}
if [ ! -d "$ISAACLAB/source/isaaclab" ]; then
  say "3/5 Isaac Lab v3.0.0 (git clone into $ISAACLAB)"
  git clone -q --depth 1 --branch v3.0.0 https://github.com/isaac-sim/IsaacLab.git "$ISAACLAB" >> "$LOG" 2>&1
else
  say "3/5 Isaac Lab: using $ISAACLAB ($(cat "$ISAACLAB/VERSION" 2>/dev/null))"
fi
[ "$(cat "$ISAACLAB/VERSION")" = "3.0.0" ] || { echo "$ISAACLAB is not Isaac Lab 3.0.0"; exit 1; }
# isaaclab.sh runs "sudo apt-get install cmake build-essential" when no cmake is on PATH: a pip cmake in the env avoids sudo
"$PY" -m pip install -q cmake >> "$LOG" 2>&1
say "    isaaclab.sh --install (core + newton + rsl-rl + kit viewer)"
(cd "$ISAACLAB" && env CONDA_PREFIX="$PREFIX" CONDA_DEFAULT_ENV="$ENV" PATH="$PREFIX/bin:$PATH" OMNI_KIT_ACCEPT_EULA=YES \
   ./isaaclab.sh --install 'newton,rl[rsl-rl],visualizer[kit]') >> "$LOG" 2>&1

say "4/5 sim (ur_isaac, ur-isaac command)"
"$PY" -m pip install -q -e "$HERE" >> "$LOG" 2>&1

say "5/5 env variables (OMNI_KIT_ACCEPT_EULA=YES, PYTHONNOUSERSITE=1 on conda activate)"
conda env config vars set -n "$ENV" OMNI_KIT_ACCEPT_EULA=YES PYTHONNOUSERSITE=1 >> "$LOG" 2>&1
"$PY" - <<'EOF' | tee -a "$LOG"
import importlib.metadata as md
for p in ("isaacsim", "isaaclab", "isaaclab_physx", "torch", "ur-isaac"):
    try:
        print(f"  {p:16s} {md.version(p)}")
    except md.PackageNotFoundError:
        print(f"  {p:16s} MISSING")
EOF
say "done. Next: conda activate $ENV && ur-isaac check"
