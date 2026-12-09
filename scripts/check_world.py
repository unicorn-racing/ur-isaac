"""Drive the car in a world USD (hall or room twin) without ROS and check the 2D lidar against the real map.

    python scripts/check_world.py --usd <world>_flat.usda --start x,y,yaw --drive 2.0,0.0,3.0 --out <dir> \
        [--ref-cloud <cloud.npz with xyz in the world frame>]

The world is spawned as ``--world`` does in ``ros2_sim.py`` (``spawn_hall`` at /World/Hall, its floor collider off, the
RacingSim ground plane is the floor, the 2D lidar and the Mid-360 ray-cast /World/Hall/visual). ``--drive`` is one or
more ``speed,steer,seconds`` segments separated by ``;``. Every 0.1 s the scan is put into the world frame (laser origin
and yaw of the car). With ``--ref-cloud`` (the levelled map the world was built from) each scan point gets its distance
to the nearest map point within +-5 cm of the laser height. Where that is > 0.5 m the map was not seen at this height
(far parts of a room mapped by a walk: the walls' low parts hidden), so the statistics are over the covered points
(covered_share = their share): median and share within 5 / 10 cm say how well the twin's geometry at the lidar's height
matches the real room. any_height_* = the same against the map points at any height up to 2.6 m (a lenient bound). Writes check.json, scans.npz and check_plan.png.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from isaaclab.app import add_launcher_args, launch_simulation

parser = argparse.ArgumentParser()
parser.add_argument("--usd", required=True)
parser.add_argument("--start", default="0,0,0")
parser.add_argument("--drive", default="1.5,0.0,3.0", help="speed,steer,seconds[;speed,steer,seconds...]")
parser.add_argument("--ref-cloud", default="")
parser.add_argument("--out", required=True)
parser.add_argument("--chassis", default="", help="car module (default UNICORN_5)")
add_launcher_args(parser)
args = parser.parse_args()

import numpy as np  # noqa: E402
import torch  # noqa: E402

import isaaclab.sim as sim_utils  # noqa: E402

from unicorn_sim.sim.racing_sim import RacingSim, RacingSimCfg  # noqa: E402
from unicorn_sim.worlds.hall.hall_world import spawn_hall  # noqa: E402

HALL = "/World/Hall"


def main() -> None:
    os.makedirs(args.out, exist_ok=True)
    segs = [tuple(float(v) for v in s.split(",")) for s in args.drive.split(";") if s.strip()]
    start = tuple(float(v) for v in args.start.split(","))
    sim_cfg = sim_utils.SimulationCfg(dt=0.005, device=args.device or "cuda:0")
    with launch_simulation(sim_cfg, args):
        sim = sim_utils.SimulationContext(sim_cfg)
        kw = {"chassis": args.chassis} if args.chassis else {}
        rs = RacingSim(RacingSimCfg(map_yaml="", start_pose=start, sensors=("scan", "mid360"),
                                    raycast_extra_targets=(HALL + "/visual",), **kw), sim)
        n_col = spawn_hall(os.path.abspath(args.usd), prim_path=HALL, disable_ground=False)
        floor = sim_utils.get_current_stage().GetPrimAtPath(HALL + "/collision/floor_col")
        if floor.IsValid():
            floor.SetActive(False)
        sim.reset()
        rs.start()
        a0, da, nb = rs.scan_geometry()
        ang = a0 + da * np.arange(nb)
        poses, scans, origins, mid = [], [], [], []
        k = 0
        for v, st, secs in segs:
            for _ in range(int(round(secs / rs.dt))):
                rs.set_command(v, st)
                rs.step()
                k += 1
                if k % 20 == 0:
                    x, y, yaw = (float(t[0]) for t in rs.pose())
                    poses.append((rs.time, x, y, yaw))
                    scans.append(rs.scan()[0].cpu().numpy())
                    origins.append(rs.scan_origin()[0].cpu().numpy())
                if k % 200 == 0:
                    mid.append(len(rs.points()))
        P = np.array(poses); S = np.array(scans); O = np.array(origins)
        W = []
        for (t, x, y, yaw), r, o in zip(P, S, O):
            f = np.isfinite(r)
            W.append(np.c_[o[0] + r[f] * np.cos(yaw + ang[f]), o[1] + r[f] * np.sin(yaw + ang[f])])
        Wa = np.vstack(W) if W else np.zeros((0, 2))
        z_laser = float(O[:, 2].mean())
        info = {"usd": os.path.abspath(args.usd), "colliders": n_col, "start": start, "drive": segs, "scans": len(S),
                "laser_z": round(z_laser, 3), "finite_share": round(float(np.isfinite(S).mean()), 3),
                "path_m": round(float(np.linalg.norm(np.diff(P[:, 1:3], axis=0), axis=1).sum()), 3),
                "end_pose": [round(float(v), 3) for v in P[-1, 1:]], "mid360_points": mid}
        if args.ref_cloud:
            from scipy.spatial import cKDTree

            Q = np.load(args.ref_cloud)["xyz"]
            band = Q[np.abs(Q[:, 2] - z_laser) < 0.05][:, :2]
            d, _ = cKDTree(band).query(Wa, k=1)
            cov = d < 0.5                      # the map has points at this height near the hit (seen low enough)
            dc = d[cov] if cov.any() else np.array([np.nan])
            anyh = Q[(Q[:, 2] > 0.03) & (Q[:, 2] < 2.6)][:, :2]
            da, _ = cKDTree(anyh).query(Wa, k=1)
            info.update({"ref_band_points": len(band), "covered_share": round(float(cov.mean()), 3),
                         "covered_median_cm": round(float(np.median(dc)) * 100, 2),
                         "covered_within_5cm": round(float((dc < 0.05).mean()), 3),
                         "covered_within_10cm": round(float((dc < 0.10).mean()), 3),
                         "any_height_median_cm": round(float(np.median(da)) * 100, 2),
                         "any_height_within_5cm": round(float((da < 0.05).mean()), 3)})
        np.savez_compressed(os.path.join(args.out, "scans.npz"), poses=P, ranges=S, origins=O, angles=ang)
        json.dump(info, open(os.path.join(args.out, "check.json"), "w"), indent=1)
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(9, 14))
        if args.ref_cloud:
            b = band[np.random.default_rng(0).permutation(len(band))[:300000]]
            ax.scatter(b[:, 0], b[:, 1], s=0.05, c="0.6", label="map points at the laser height")
            ax.scatter(Wa[~cov, 0], Wa[~cov, 1], s=0.2, c="c", label="sim scan where the map has no points at this height")
            ax.scatter(Wa[cov, 0], Wa[cov, 1], s=0.2, c=np.clip(d[cov], 0, 0.2), cmap="plasma", label="sim scan (colour = distance, 0-20 cm)")
        else:
            ax.scatter(Wa[:, 0], Wa[:, 1], s=0.2, c="r")
        ax.plot(P[:, 1], P[:, 2], "b-", lw=1.5, label="car path")
        ax.set_aspect("equal"); ax.grid(True, lw=0.3); ax.legend(loc="upper right", markerscale=10)
        ax.set_title(" ".join(f"{k}={info[k]}" for k in ("covered_share", "covered_median_cm", "covered_within_5cm", "path_m") if k in info))
        fig.tight_layout(); fig.savefig(os.path.join(args.out, "check_plan.png"), dpi=70)
        print("[check_world]", json.dumps(info))


if __name__ == "__main__":
    main()
    os._exit(0)
