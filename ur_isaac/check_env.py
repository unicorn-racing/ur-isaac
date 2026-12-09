"""``ur-isaac check``: is this machine ready for the simulator (repo ``ur-isaac``)? Does not start the simulator (``--sim`` does, ~1 min).

Prints one line per item, [OK] / [WARN] / [FAIL], and exits 1 if any item failed.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata as md
import importlib.util
import os
import shutil
import subprocess
import sys

from ur_isaac import __version__, paths

RESULTS: list[tuple[str, str, str]] = []


def report(level: str, name: str, text: str) -> None:
    RESULTS.append((level, name, text))
    print(f"[{level}] {name}: {text}", flush=True)


def _run(cmd: list[str], timeout: float = 30.0, env=None) -> tuple[int, str]:
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, env=env)
        return p.returncode, (p.stdout + p.stderr).strip()
    except FileNotFoundError:
        return 127, f"{cmd[0]}: not found"
    except subprocess.TimeoutExpired:
        return 124, f"timed out after {timeout:.0f} s"


def check_gpu() -> None:
    code, out = _run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total,memory.used", "--format=csv,noheader,nounits"])
    if code != 0:
        report("FAIL", "GPU", f"nvidia-smi failed ({out[:200]}). An NVIDIA RTX GPU with driver 535+ is needed")
        return
    name, drv, total, used = (s.strip() for s in out.splitlines()[0].split(","))
    total, used = float(total) / 1024, float(used) / 1024
    major = int(drv.split(".")[0])
    report("OK" if major >= 535 else "FAIL", "GPU driver", f"{name}, driver {drv}" + ("" if major >= 535 else " (need 535+)"))
    report("OK" if total >= 12 else "WARN", "GPU memory",
           f"{total:.1f} GB total, {total - used:.1f} GB free now"
           + ("" if total >= 12 else " (less than 12 GB: the demo may run out of memory; see KNOWN_ISSUES.md)"))
    if total - used < 6:
        report("WARN", "GPU free", f"only {total - used:.1f} GB free: another process uses the GPU (nvidia-smi). "
                                   "The demo needs about 3-5 GB")


def check_python() -> None:
    v = sys.version_info
    report("OK" if (v.major, v.minor) == (3, 12) else "FAIL", "Python", f"{sys.version.split()[0]} ({sys.executable})"
           + ("" if (v.major, v.minor) == (3, 12) else " -- Isaac Sim 6.2 needs Python 3.12"))


def check_isaac() -> None:
    try:
        v = md.version("isaacsim")
        report("OK" if v.startswith("6.2.0") else "FAIL", "Isaac Sim", v + ("" if v.startswith("6.2.0") else " (need 6.2.0)"))
    except md.PackageNotFoundError:
        report("FAIL", "Isaac Sim", "not installed (pip install 'isaacsim[all,extscache]==6.2.0' --extra-index-url https://pypi.nvidia.com)")
    spec = importlib.util.find_spec("isaaclab")
    if spec is None or not spec.origin:
        report("FAIL", "Isaac Lab", "not installed (IsaacLab v3.0.0: ./isaaclab.sh --install)")
    else:
        root = os.path.abspath(os.path.join(os.path.dirname(spec.origin), "..", "..", ".."))
        vf = os.path.join(root, "VERSION")
        ver = open(vf).read().strip() if os.path.isfile(vf) else "?"
        try:
            pkg = md.version("isaaclab")
        except md.PackageNotFoundError:
            pkg = "?"
        ok = ver == "3.0.0"
        report("OK" if ok else "FAIL", "Isaac Lab", f"{ver} (package isaaclab {pkg}, {root})" + ("" if ok else " (need v3.0.0)"))
    for pkg in ("isaaclab_physx", "newton", "torch"):
        try:
            report("OK", pkg, md.version(pkg))
        except md.PackageNotFoundError:
            report("FAIL", pkg, "not installed")
    code, out = _run([sys.executable, "-c", "import torch;print(torch.cuda.is_available(), torch.version.cuda)"], 120)
    report("OK" if code == 0 and out.startswith("True") else "FAIL", "torch CUDA", out.splitlines()[-1] if out else str(code))
    if os.environ.get("OMNI_KIT_ACCEPT_EULA", "").upper() not in ("YES", "Y", "1", "TRUE"):
        report("WARN", "EULA", "OMNI_KIT_ACCEPT_EULA is not YES (ur-isaac sets it; plain python scripts/... need it)")


def check_packages() -> None:
    report("OK", "sim (ur_isaac)", f"{__version__} ({paths.PACKAGE_DIR})")
    for mod in ("yaml", "scipy", "matplotlib", "PIL", "rosbags"):
        if importlib.util.find_spec(mod) is None:
            report("WARN" if mod == "rosbags" else "FAIL", f"python module {mod}", "missing (pip install -e sim)")


def check_user_site() -> None:
    import site

    d = site.getusersitepackages()
    if site.ENABLE_USER_SITE and os.path.isdir(d) and any(f.endswith(".dist-info") for f in os.listdir(d)):
        report("WARN", "user site", f"packages in {d} are visible in this env and can shadow its own "
                                    "(conda env config vars set PYTHONNOUSERSITE=1, then re-activate)")


def check_ros() -> None:
    try:
        from ur_isaac.ros2 import find_bundled_ros

        ros = find_bundled_ros("jazzy")
    except Exception as e:  # noqa: BLE001
        report("FAIL", "ROS 2 in Isaac", f"{type(e).__name__}: {e}")
        return
    if os.environ.get("AMENT_PREFIX_PATH"):
        report("WARN", "ROS 2 in Isaac", "a system ROS 2 is sourced in this shell; the simulator will use it instead of "
                                         "Isaac's bundled Jazzy (open a clean shell if that is not what you want)")
    if ros is None:
        report("FAIL", "ROS 2 in Isaac", "Isaac Sim's bundled ROS 2 Jazzy not found (isaacsim-ros2 package)")
        return
    env = dict(os.environ)
    env["LD_LIBRARY_PATH"] = os.path.join(ros, "lib") + (":" + env["LD_LIBRARY_PATH"] if env.get("LD_LIBRARY_PATH") else "")
    env["PYTHONPATH"] = os.path.join(ros, "rclpy") + (":" + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    env.update(ROS_DISTRO="jazzy", RMW_IMPLEMENTATION="rmw_cyclonedds_cpp", ROS_DOMAIN_ID=env.get("ROS_DOMAIN_ID", "97"))
    env.pop("AMENT_PREFIX_PATH", None)
    code, out = _run([sys.executable, "-c", "import rclpy; rclpy.init(); n = rclpy.create_node('racing_sim_check'); "
                      "from ackermann_msgs.msg import AckermannDriveStamped; from sensor_msgs.msg import LaserScan; "
                      "n.destroy_node(); rclpy.shutdown(); print('ok')"], 60, env)
    report("OK" if code == 0 and out.endswith("ok") else "FAIL", "ROS 2 in Isaac",
           f"bundled Jazzy, rclpy + CycloneDDS + ackermann_msgs work ({ros})" if code == 0 else out[-300:])


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def check_assets() -> None:
    root = paths.assets_root()
    for usd, what in ((paths.hall_usd("hall_v2"), "hall USD"), (paths.car_usd("UNICORN_5"), "car USD")):
        if not os.path.isfile(usd):
            report("FAIL", "assets", f"{what} not found under {root} (ur-isaac fetch-assets <release folder>; "
                                     f"or set UR_ISAAC_ASSETS)")
            return
    ver = open(os.path.join(root, "VERSION")).read().strip() if os.path.isfile(os.path.join(root, "VERSION")) else "?"
    man = os.path.join(root, "MANIFEST.sha256")
    if not os.path.isfile(man):
        report("WARN", "assets", f"{root} (version {ver}): no MANIFEST.sha256, checksums not checked")
        return
    bad, n = [], 0
    for line in open(man):
        h, f = line.strip().split(None, 1)
        n += 1
        p = os.path.join(root, f)
        if not os.path.isfile(p) or sha256(p) != h:
            bad.append(f)
    arch = os.path.join(root, "ARCHIVE.sha256")
    arch_txt = (" archive " + open(arch).read().split()[0][:12]) if os.path.isfile(arch) else ""
    if bad:
        report("FAIL", "assets", f"{root}: {len(bad)} of {n} files missing or changed (e.g. {bad[:3]}); fetch again")
    else:
        report("OK" if ver == paths.ASSETS_VERSION else "WARN", "assets",
               f"{root} version {ver}, {n} files checked (sha256){arch_txt}"
               + ("" if ver == paths.ASSETS_VERSION else f" (this sim expects {paths.ASSETS_VERSION})"))


def check_docker() -> None:
    code, out = _run(["docker", "info", "--format", "{{.ServerVersion}}"], 20)
    if code != 0:
        report("WARN", "Docker", "not usable without sudo (" + out.splitlines()[-1][:120] + "). Only `ur-isaac stack` needs it")
        return
    image = paths.stack_image()
    code2, img = _run(["docker", "images", "-q", image], 20)
    rs = paths.racestack()
    report("OK", "Docker", f"server {out}")
    report("OK" if img else "WARN", "stack image", f"{image} found" if img else
           f"{image} not found (only `ur-isaac stack` needs it; build it as racestack's README says: docker build -t {image} docker/)")
    if not rs:
        report("WARN", "RACESTACK", "not set and no unicorn-rs next to sim (only `ur-isaac stack` needs it: TUTORIAL 2-2, "
               "docs/repos-stack.yaml, export RACESTACK=<work folder>/unicorn-rs)")
        return
    probs = paths.racestack_problems(rs)
    report("OK" if not probs else "WARN", "RACESTACK", rs + ("" if not probs else f" ({len(probs)} problem(s) below)"))
    for lv, text in probs:                           # the stack is optional: WARN here, `ur-isaac stack` stops on a FAIL
        report("WARN", "  racestack", ("not usable: " if lv == "FAIL" else "") + text)


def check_host() -> None:
    for p in (os.path.expanduser("~"), paths.assets_root()):
        q = p
        while not os.path.exists(q):
            q = os.path.dirname(q)
        free = shutil.disk_usage(q).free / 1e9
        report("OK" if free >= 20 else "WARN", "disk", f"{free:.0f} GB free at {q}" + ("" if free >= 20 else " (less than 20 GB)"))
    n = os.cpu_count() or 1
    l1 = os.getloadavg()[0]
    report("OK" if l1 < 0.5 * n else "WARN", "CPU load",
           f"load {l1:.1f} on {n} threads" + ("" if l1 < 0.5 * n else
           " -- other jobs are running: the sim will run slower than real time (KNOWN_ISSUES.md)"))


def check_sim() -> None:
    """Start the simulator for a few simulated seconds (the demo, 3 s, no recording)."""
    from ur_isaac.cli import run_demo

    code = run_demo(seconds=3.0, speed=1.0, track="hall_oval_v1", out="", record="", extra=[], quiet=True)
    report("OK" if code == 0 else "FAIL", "simulator", "hall v2 + ducts + O3 F car ran 3 s" if code == 0 else
           f"exit code {code} (see the log above)")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--sim", action="store_true", help="also start the simulator for 3 simulated seconds (~1-2 min)")
    a = ap.parse_args(argv)
    print(f"ur-isaac {__version__} environment check\n")
    check_gpu()
    check_python()
    check_isaac()
    check_packages()
    check_user_site()
    check_ros()
    check_assets()
    check_docker()
    check_host()
    if a.sim:
        check_sim()
    n_fail = sum(1 for r in RESULTS if r[0] == "FAIL")
    n_warn = sum(1 for r in RESULTS if r[0] == "WARN")
    print(f"\n{'READY' if not n_fail else 'NOT READY'}: {n_fail} failed, {n_warn} warnings")
    return 1 if n_fail else 0


if __name__ == "__main__":
    sys.exit(main())
