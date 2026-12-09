"""``ur-isaac``: one entry point for the simulator UR-Isaac (repo ``ur-isaac`` of unicorn-racing, formerly ``sim``).

    ur-isaac check [--sim]                       environment check (GPU, Isaac Sim/Lab, ROS 2 in Isaac, assets, Docker, disk)
    ur-isaac demo [--seconds 60] [--speed 2.0] [--track hall_oval_v1] [--record gif,bag] [--camera] [-- <ros2_sim args>]
                                                   hall v2 + duct track + O3 F car driven by a built-in pure-pursuit follower
    ur-isaac layout <layout.yaml> [--no-demo]    check a duct track layout, draw a top view PNG, then run the demo on it
    ur-isaac stack <check|map|race|all> <out>    the racestack stack (Docker) on the sim car (docs/fullstack_sim.md)
    ur-isaac fetch-assets <release folder>       copy, verify and unpack the asset archive
    ur-isaac version
"""
from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import threading
import time

from ur_isaac import __version__, paths

REPO = os.path.dirname(paths.PACKAGE_DIR)
ROS2_SIM = os.path.join(REPO, "scripts", "ros2_sim.py")
# the car as in docs/fullstack_sim.md: O3 variant F + the real car's sensor models and command/IMU conventions
CAR_ARGS = ["--dynamics", "physx", "--suspension", "real", "--o3", "F", "--scan-like-real", "v3", "--imu-noise", "cv7",
            "--command-map", "car", "--imu-frame", "car"]


def _need_repo() -> None:
    if not os.path.isfile(ROS2_SIM):
        raise SystemExit(f"{ROS2_SIM} not found: install ur-isaac from its git checkout with `pip install -e <ur-isaac>`")


def _gpu_free_gb() -> float | None:
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.total,memory.used", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=20).stdout
        t, u = (float(v) for v in out.splitlines()[0].split(","))
        return (t - u) / 1024
    except Exception:  # noqa: BLE001
        return None


def run_demo(seconds: float, speed: float, track: str, out: str, record: str, extra: list[str], camera: bool = False,
             quiet: bool = False, domain: int = 97) -> int:
    _need_repo()
    free = _gpu_free_gb()
    if free is not None and free < 4:
        print(f"[ur-isaac] warning: only {free:.1f} GB GPU memory free (nvidia-smi); the simulator may fail to start")
    sensors = "scan,mid360,imu" + (",camera" if camera else "")
    cmd = [sys.executable, ROS2_SIM, "--track", track, *CAR_ARGS, "--sensors", sensors, "--seconds", f"{seconds:g}",
           "--autodrive", f"{speed:g}", "--domain", str(domain)]
    log = None
    if out:
        os.makedirs(out, exist_ok=True)
        cmd += ["--record-dir", out, "--trace", os.path.join(out, "trace.csv"), "--summary", os.path.join(out, "summary.json")]
        log = open(os.path.join(out, "sim.log"), "w")
    cmd += extra
    env = dict(os.environ, OMNI_KIT_ACCEPT_EULA="YES", PYTHONUNBUFFERED="1")
    print("[ur-isaac] " + " ".join(cmd[1:]), flush=True)
    t0 = time.time()
    counts = {"late": 0}
    # own process group: helper processes Kit may leave behind (holding the output pipe) are stopped with it
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env, bufsize=1,
                         start_new_session=True)

    def pump():
        for line in p.stdout:
            if log:
                log.write(line)
                log.flush()
            # Kit is very chatty: show our own status lines and errors; the full log is <out>/sim.log
            if "the stamps jump forward" in line:      # one per late step when the CPU is busy; counted in summary.json
                counts["late"] += 1
                continue
            if line.startswith(("[ros2_sim]", "[demo]", "Traceback", "SystemExit")) or "Error" in line[:80] or \
                    (not quiet and "[Error]" in line):
                sys.stdout.write(line)
                sys.stdout.flush()

    reader = threading.Thread(target=pump, daemon=True)
    reader.start()
    try:
        code = p.wait()
    except KeyboardInterrupt:
        os.killpg(p.pid, signal.SIGINT)
        code = p.wait()
    reader.join(timeout=5.0)
    try:
        os.killpg(p.pid, signal.SIGTERM)       # leftovers of the simulator's process group, if any
    except ProcessLookupError:
        pass
    late = counts["late"]
    if log:
        log.close()
    print(f"[ur-isaac] simulator exited with {code} after {time.time() - t0:.0f} s", flush=True)
    if late:
        print(f"[ur-isaac] the simulator fell behind real time {late} times (CPU busy? see KNOWN_ISSUES.md); "
              "the run itself is not affected", flush=True)
    if code == 0 and out and record:
        from ur_isaac.demo import post

        res = post(out, record)
        print("[ur-isaac] recorded: " + json.dumps(res), flush=True)
    if code == 0 and out:
        s = json.load(open(os.path.join(out, "summary.json")))
        ad = s.get("autodrive", {})
        print(f"[ur-isaac] {s['sim_seconds']:.1f} s simulated in {s['wall_seconds']:.0f} s (real-time factor {s['rtf']:.2f}), "
              f"{s['distance_m']:.0f} m, top speed {s['v_max']:.2f} m/s, laps {ad.get('laps', 0)} {ad.get('lap_times_s', [])}, "
              f"duct contacts {s['wall_contacts']}", flush=True)
        print(f"[ur-isaac] results in {out}", flush=True)
    return code


def _default_out(kind: str) -> str:
    return os.path.abspath(os.path.join("ur-isaac-runs", f"{kind}-{time.strftime('%Y%m%d-%H%M%S')}"))


def main_legacy(argv=None) -> int:
    """``racing-sim``: the command's name before UR-Isaac 0.2, kept for one release."""
    print("[ur-isaac] note: the command 'racing-sim' is now 'ur-isaac'; 'racing-sim' is kept for one release",
          file=sys.stderr, flush=True)
    return main(argv)


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    extra: list[str] = []
    if "--" in argv:
        i = argv.index("--")
        argv, extra = argv[:i], argv[i + 1:]
    ap = argparse.ArgumentParser(prog="ur-isaac", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("check", help="environment check")
    c.add_argument("--sim", action="store_true", help="also run the simulator for 3 s")
    d = sub.add_parser("demo", help="car on the duct oval, driven by a built-in follower (no stack)")
    lo = sub.add_parser("layout", help="check + preview a duct layout, then run the demo on it")
    lo.add_argument("layout", help="layout yaml (or a name in ur_isaac/worlds/duct/layouts/)")
    lo.add_argument("--png", default="", help="preview image (default <out>/layout.png)")
    lo.add_argument("--min-clear", type=float, default=1.0, help="smallest allowed duct-to-hall distance [m]")
    lo.add_argument("--no-demo", action="store_true", help="only check and draw")
    for q in (d, lo):
        q.add_argument("--seconds", type=float, default=60.0, help="simulated seconds (default 60)")
        q.add_argument("--speed", type=float, default=2.0, help="follower speed [m/s] (default 2.0)")
        q.add_argument("--out", default="", help="output folder (default ./ur-isaac-runs/<kind>-<time>)")
        q.add_argument("--record", default="gif", help="after the run: gif, bag, gif,bag or '' (default gif)")
        q.add_argument("--camera", action="store_true", help="also simulate the front camera (slower)")
        q.add_argument("--domain", type=int, default=97, help="ROS_DOMAIN_ID of the published topics (default 97)")
    d.add_argument("--track", default="hall_oval_v1", help="duct layout name or yaml (default hall_oval_v1)")
    s = sub.add_parser("stack", help="run the racestack racing stack on the sim (docs/fullstack_sim.md)")
    s.add_argument("phase", choices=["check", "map", "race", "all"])
    s.add_argument("out", help="output folder")
    s.add_argument("arg", nargs="?", default="", help="check/race: seconds, map: laps")
    f = sub.add_parser("fetch-assets", help="copy + verify + unpack the asset archive")
    f.add_argument("source", help="folder (or host:folder) holding sim-assets-<version>.tar.zst")
    sub.add_parser("version")
    a = ap.parse_args(argv)

    if a.cmd == "version":
        print(f"ur-isaac {__version__} (repo ur-isaac, assets {paths.ASSETS_VERSION}, {REPO})")
        return 0
    if a.cmd == "check":
        from ur_isaac.check_env import main as check

        return check(["--sim"] if a.sim else [])
    if a.cmd == "fetch-assets":
        return subprocess.call(["bash", os.path.join(REPO, "scripts", "fetch_assets.sh"), a.source])
    if a.cmd == "demo":
        out = a.out or _default_out("demo")
        return run_demo(a.seconds, a.speed, a.track, out, a.record, extra, a.camera, domain=a.domain)
    if a.cmd == "layout":
        from ur_isaac.preview import layout_png

        out = a.out or _default_out("layout")
        os.makedirs(out, exist_ok=True)
        rep = layout_png(a.layout, a.png or os.path.join(out, "layout.png"), a.min_clear)
        print(json.dumps(rep, indent=1))
        if not rep["ok"]:
            print("[ur-isaac] layout has problems (see above); not running the demo")
            return 1
        if a.no_demo:
            return 0
        return run_demo(a.seconds, a.speed, os.path.abspath(a.layout) if os.path.isfile(a.layout) else a.layout,
                        out, a.record, extra, a.camera, domain=a.domain)
    if a.cmd == "stack":
        _need_repo()
        script = os.path.join(REPO, "scripts", "fullstack", "run_stack_all.sh" if a.phase == "all" else "run_fullstack.sh")
        env = dict(os.environ, PY=os.environ.get("PY", sys.executable))
        rs = paths.racestack()                       # realpath: docker/run.sh mounts the real parent folder
        probs = paths.racestack_problems(rs)
        for lv, text in probs:
            print(f"[ur-isaac] racestack {lv}: {text}", flush=True)
        if any(lv == "FAIL" for lv, _ in probs):
            print("[ur-isaac] RACESTACK is not usable (TUTORIAL 2-2)")
            return 2
        env["RACESTACK"] = rs
        env["STACK_IMAGE"] = paths.stack_image()
        cmd = ["bash", script] + ([] if a.phase == "all" else [a.phase]) + [a.out] + ([a.arg] if a.arg else [])
        return subprocess.call(cmd, env=env)
    return 2


if __name__ == "__main__":
    sys.exit(main())
