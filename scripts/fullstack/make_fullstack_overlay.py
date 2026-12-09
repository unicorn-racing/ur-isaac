"""Ament overlay prefix that gives the Rust stack (unicorn-rs, unchanged) a map made by its own SLAM + raceline tool.

    python -I scripts/fullstack/make_fullstack_overlay.py OUT_PREFIX --map-dir <c_map>/<name> --speed-scale 0.4 \
        [--speed-mode sector|bake] [--controller-from <11-23 overlay>/share/stack_master/config/controller.yaml] \
        [--sm-from <11-23 overlay>/share/stack_master/config/state_machine_params.yaml]

OUT_PREFIX/share/stack_master = the stack's own share (config, launch, scripts, package.xml, CMakeLists.txt) + the ament
marker + maps/<name>/ from --map-dir (<name>.png/.yaml/.pbstream, global_waypoints.json from unicorn-globalplan), plus:
* speed_scaling.yaml: one sector over every IQP waypoint. --speed-mode sector (default): scaling = --speed-scale with
  fix_sector_compounding true (the car's own path: sector_tuner -> /global_waypoints_scaled). bake: scaling 1.0 and the
  JSON's vx_mps (iqp and sp) multiplied by --speed-scale (the 11-23 way);
* ot_sectors.yaml: one sector, ot_flag false;
* config/controller.yaml: --controller-from (the car's 11-11 values, wheelbase 0.333) if given;
* config/state_machine_params.yaml: --sm-from (force_GBTRACK true, as the car on 11-11) if given, else force_GBTRACK true only;
* OUT_PREFIX/slam_fullstack.yaml: slam_node parameters = ros/config/slam_real_car_sim.yaml + the overrides that put the
  SLAM pose on the stack's /car_state/odom and map -> base_link TF (stack_workflow.md section 3).
Every change is listed in OUT_PREFIX/overlay.json.
"""
import argparse
import json
import os
import shutil
from pathlib import Path

import yaml

from ur_isaac import paths

U = Path(paths.racestack() or "/nonexistent-set-RACESTACK")
SRC = U / "ros" / ".install" / "share" / "stack_master"
SLAM_SIM = U / "ros" / "config" / "slam_real_car_sim.yaml"
SLAM_OVERRIDES = {"mode": "localization", "scan_topic": "/scan_raw", "odom_out_topic": "/car_state/odom",
                  "initial_pose_topic": "", "publish_to_tf": True, "publish_scaled_speed": False}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out")
    ap.add_argument("--map-dir", required=True)
    ap.add_argument("--speed-scale", type=float, default=0.4)
    ap.add_argument("--speed-mode", default="sector", choices=["sector", "bake"])
    ap.add_argument("--controller-from", default="")
    ap.add_argument("--sm-from", default="")
    ap.add_argument("--slam-extra", default="", help="k=v,k=v added to slam_fullstack.yaml (values parsed as yaml)")
    a = ap.parse_args()
    out = Path(a.out)
    md_src = Path(a.map_dir)
    name = md_src.name
    share = out / "share" / "stack_master"
    if share.exists():
        shutil.rmtree(share)
    share.mkdir(parents=True)
    for n in ("config", "launch", "scripts"):
        shutil.copytree(SRC / n, share / n, ignore=shutil.ignore_patterns("__pycache__"))
    for n in ("package.xml", "CMakeLists.txt"):
        shutil.copy2(SRC / n, share / n)
    marker = out / "share" / "ament_index" / "resource_index" / "packages"
    marker.mkdir(parents=True, exist_ok=True)
    (marker / "stack_master").write_text("")
    changes = {"map": name, "map_dir": str(md_src)}

    md = share / "maps" / name
    md.mkdir(parents=True)
    for ext in (".png", ".yaml", ".pbstream"):
        if (md_src / f"{name}{ext}").exists():
            shutil.copy2(md_src / f"{name}{ext}", md / f"{name}{ext}")
    wp = json.load(open(md_src / "global_waypoints.json"))
    n_wp = len(wp["global_traj_wpnts_iqp"]["wpnts"])
    k = a.speed_scale
    if a.speed_mode == "bake":
        for key in ("global_traj_wpnts_iqp", "global_traj_wpnts_sp"):
            for w in wp[key]["wpnts"]:
                w["vx_mps"] = w["vx_mps"] * k
        scaling = 1.0
    else:
        scaling = k
    json.dump(wp, open(md / "global_waypoints.json", "w"))
    sec = {"save_params": False, "global_limit": 1.0, "n_sectors": 1, "fix_sector_compounding": True,
           "Sector0": {"start": 0, "end": n_wp, "scaling": scaling, "only_FTG": False, "no_FTG": False}}
    yaml.safe_dump({"speed_sector_tuner": {"ros__parameters": sec}}, open(md / "speed_scaling.yaml", "w"), sort_keys=False)
    ot = {"save_params": False, "n_sectors": 1, "yeet_factor": 1.25, "spline_len": 30, "ot_sector_begin": 0.5,
          "Overtaking_sector0": {"start": 0, "end": n_wp, "ot_flag": False}}
    yaml.safe_dump({"ot_sector_tuner": {"ros__parameters": ot}}, open(md / "ot_sectors.yaml", "w"), sort_keys=False)
    vx = [w["vx_mps"] for w in wp["global_traj_wpnts_iqp"]["wpnts"]]
    changes["speed"] = {"mode": a.speed_mode, "scale": k, "n_iqp_waypoints": n_wp,
                        "raceline_vx_max_in_json": max(vx), "raceline_vx_min_in_json": min(vx),
                        "est_lap_time": wp.get("est_lap_time", {}).get("data")}

    if a.controller_from:
        shutil.copy2(a.controller_from, share / "config" / "controller.yaml")
        changes["controller"] = a.controller_from
    if a.sm_from:
        shutil.copy2(a.sm_from, share / "config" / "state_machine_params.yaml")
        changes["state_machine"] = a.sm_from
    else:
        sy = yaml.safe_load(open(SRC / "config" / "state_machine_params.yaml"))
        sy["state_machine"]["ros__parameters"]["force_GBTRACK"] = True
        yaml.safe_dump(sy, open(share / "config" / "state_machine_params.yaml", "w"), sort_keys=False)
        changes["state_machine"] = {"force_GBTRACK": True}

    sl = yaml.safe_load(open(SLAM_SIM))
    p = sl["slam_node"]["ros__parameters"]
    p.update(SLAM_OVERRIDES)
    for kv in filter(None, a.slam_extra.split(",")):
        kk, vv = kv.split("=", 1)
        p[kk] = yaml.safe_load(vv)
    yaml.safe_dump(sl, open(out / "slam_fullstack.yaml", "w"), sort_keys=False)
    changes["slam_params"] = {"base": str(SLAM_SIM), "overrides": SLAM_OVERRIDES,
                              "extra": a.slam_extra}
    json.dump(changes, open(out / "overlay.json", "w"), indent=1)
    print(json.dumps(changes, indent=1))


if __name__ == "__main__":
    main()
