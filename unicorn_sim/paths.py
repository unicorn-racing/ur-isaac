"""Where unicorn-sim (repo `sim`) finds its assets and the racing stack. No machine-specific path is hard-coded.

Assets (the car and sensor USDs, the Mid-360 scan pattern, the hall twin USD, textures, object assets; archive
``sim-assets-<version>.tar.zst``):
  1. ``$RACING_SIM_ASSETS`` if set,
  2. else ``assets:`` in ``$XDG_CONFIG_HOME/racing-sim/config.yaml`` (``~/.config/racing-sim/config.yaml``;
     ``scripts/fetch_assets.sh`` writes it),
  3. else ``~/.local/share/racing-sim/assets``.
The racing stack (a built checkout of ``unicorn-racing/racestack``, folder named ``unicorn-rs`` with the lab's original
stack ``unicorn-racing-stack`` as a real folder next to it, as docs/repos-stack.yaml clones them):
  1. ``$RACESTACK`` (old name ``$UNICORN_RS`` also read), 2. else ``racestack:`` in the same config file,
  3. else ``unicorn-rs`` next to this sim checkout (``~/racing_ws/unicorn-rs`` after QUICKSTART + TUTORIAL 2-2).
The path is resolved with realpath (racestack's docker/run.sh mounts the parent of the real folder).
"""
from __future__ import annotations

import os

PACKAGE_DIR = os.path.dirname(os.path.abspath(__file__))
PARAMS_DIR = os.path.join(PACKAGE_DIR, "params")
ASSETS_VERSION = "0.1.1-beta"
DEFAULT_ASSETS = os.path.expanduser("~/.local/share/racing-sim/assets")


def config_file() -> str:
    base = os.environ.get("XDG_CONFIG_HOME") or os.path.expanduser("~/.config")
    return os.path.join(base, "racing-sim", "config.yaml")


def _config() -> dict:
    p = config_file()
    if not os.path.isfile(p):
        return {}
    out = {}
    with open(p) as f:              # "key: value" lines only (no yaml dependency before Kit starts)
        for line in f:
            line = line.split("#", 1)[0].strip()
            if ":" in line:
                k, v = line.split(":", 1)
                out[k.strip()] = os.path.expanduser(v.strip().strip("'\""))
    return out


def assets_root() -> str:
    return os.environ.get("RACING_SIM_ASSETS") or _config().get("assets") or DEFAULT_ASSETS


STACK_IMAGE_DEFAULT = "unicorn-rust:jazzy"
RACESTACK_SIBLING = "unicorn-racing-stack"


def racestack() -> str:
    """Real path of the racestack checkout ("" if none is set and there is no ../unicorn-rs next to this sim checkout)."""
    rs = os.environ.get("RACESTACK") or os.environ.get("UNICORN_RS") or _config().get("racestack") or ""
    if not rs:
        cand = os.path.join(os.path.dirname(PACKAGE_DIR), "..", "unicorn-rs")
        rs = cand if os.path.isdir(cand) else ""
    return os.path.realpath(os.path.expanduser(rs)) if rs else ""


def stack_image() -> str:
    return os.environ.get("STACK_IMAGE") or _config().get("stack_image") or STACK_IMAGE_DEFAULT


def globalplan_bin(rs: str) -> str:
    """The raceline planner: `cargo build --release` (racestack README) puts it in target/release; older lab builds used
    target/unicorn-globalplan/release. "" if neither exists."""
    for p in ("target/release/unicorn-globalplan", "target/unicorn-globalplan/release/unicorn-globalplan"):
        if os.access(os.path.join(rs, p), os.X_OK):
            return os.path.join(rs, p)
    return ""


def racestack_problems(rs: str) -> list:
    """What `racing-sim stack` needs from the racestack checkout and does not find: list of (level, text), level WARN or FAIL."""
    if not rs or not os.path.isdir(os.path.join(rs, "ros")):
        return [("FAIL", f"not a racestack checkout: {rs!r} (docs/repos-stack.yaml; export RACESTACK=<work folder>/unicorn-rs)")]
    out = []
    if os.path.basename(rs) != "unicorn-rs":
        out.append(("WARN", f"folder is named {os.path.basename(rs)!r}, racestack's scripts expect 'unicorn-rs' "
                            "(docker/run.sh works in /work/unicorn-rs; rename the real folder, not a symlink)"))
    sib = os.path.join(os.path.dirname(rs), RACESTACK_SIBLING)
    if not os.path.isdir(sib):
        out.append(("WARN", f"no {RACESTACK_SIBLING}/ next to it ({sib}): racestack's build and tests read it "
                            "(docs/repos-stack.yaml clones it; it must be a real folder)"))
    elif os.path.islink(sib):
        out.append(("WARN", f"{sib} is a symlink: docker/run.sh mounts only the parent folder, so make it a real folder"))
    for rel, what in (("ros/.install/lib/unicorn_nodes", "ROS nodes (docker/run.sh ros/install.sh)"),   # a folder of links
                      ("ros/.msgs/install/setup.bash", "message packages (docker/run.sh ros/install.sh)")):
        if not os.path.exists(os.path.join(rs, rel)):
            out.append(("FAIL", f"{what} missing: {rel}"))
    # the prefix holds symlinks to container paths (/work/unicorn-rs/...): check the link and the binary on the host
    if not (os.path.lexists(os.path.join(rs, "target/slam-ros/prefix/lib/unicorn_slam_nodes/slam_node"))
            and os.path.isfile(os.path.join(rs, "target/slam-ros/release/slam_node"))):
        out.append(("WARN", "slam_node missing: target/slam-ros/prefix (`racing-sim stack map|race|all` need it; build: docker/run.sh "
                            "env CARGO_TARGET_DIR=/work/unicorn-rs/target/slam-ros bash ros/slam_install.sh)"))
    if not globalplan_bin(rs):
        out.append(("WARN", "unicorn-globalplan missing (cargo build --release); only `racing-sim stack all` needs it"))
    return out


def hall_usd(name: str = "hall_v2") -> str:
    return os.path.join(assets_root(), name, f"{name}_flat.usda")


def hall_layout_json(name: str = "hall_v2") -> str:
    return os.path.join(assets_root(), name, f"{name}_layout.json")


def hall_raycast_npz(name: str = "hall_v2") -> str:
    return os.path.join(assets_root(), name, f"{name}_flat_raycast.npz")


def car_dir() -> str:
    """Car assets: ``car/vehicles/UNICORN/UNICORN_5.usd`` references ``car/chassis/SRX/SRC_dw.usd`` and ``car/devices/...``."""
    return os.path.join(assets_root(), "car")


def car_usd(name: str = "UNICORN_5") -> str:
    """``UNICORN_5`` (SRC_dw chassis + sensor visuals), ``SRC_simple`` (the light slider chassis, no sensor visuals) or
    ``carbon`` (the carbon-plate car, ``vehicles/UNICORN_carbon.py``)."""
    if name == "carbon":
        return os.path.join(car_dir(), "chassis", "carbon", "carbon.usda")
    if name == "SRC_simple":
        return os.path.join(car_dir(), "chassis", "SRX", "SRC_simple.usd")
    return os.path.join(car_dir(), "vehicles", "UNICORN", f"{name}.usd")


def mid360_pattern_csv() -> str:
    """Recorded Livox Mid-360 scan pattern (one row per ray: time, azimuth, zenith)."""
    return os.path.join(car_dir(), "devices", "mid360", "patterns", "mid360-real-centr.csv")


def params_file(name: str = "vehicle_params_v2.yaml") -> str:
    return os.path.join(PARAMS_DIR, name)


def require(path: str, what: str) -> str:
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"{what} not found: {path}\n  assets root = {assets_root()} (RACING_SIM_ASSETS or {config_file()}).\n"
            "  Get the assets with: racing-sim fetch-assets <folder with sim-assets-*.tar.zst>")
    return path
