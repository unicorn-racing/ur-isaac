"""A person walking in a world, seen by a fixed RTX camera and the car's 2D lidar: frames (GIF) + scan plots.

    OMNI_KIT_ACCEPT_EULA=YES PYTHONPATH=$PWD python scripts/check_people.py --avatar <avatar.usda> --out <dir> \
        [--world room_i104] [--car 1.6,1.2,0] [--route "3.8,-0.5,1.5;3.8,3.0,1.5"] [--seconds 8]

The car stands at --car; the person walks --route (x,y,pause_s; ...) at --speed. Every --every s: an RTX frame from
--eye/--target (Isaac Lab Camera made before the reset) and the scan with the points within 0.6 m of the person
counted. Writes frames/*.png, walk.gif, scan_<k>.png, check.json.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from isaaclab.app import add_launcher_args, launch_simulation  # noqa: E402

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--avatar", required=True, help="avatar USD, or an NVIDIA character name with --kind reallusion")
parser.add_argument("--mocap", action="store_true", help="drive it with NVIDIA's motion-capture clips (MocapPerson)")
parser.add_argument("--kind", default="ours", choices=["ours", "reallusion"])
parser.add_argument("--world", default="room_i104")
parser.add_argument("--out", required=True)
parser.add_argument("--car", default="1.6,1.2,0")
parser.add_argument("--route", default="3.8,-0.5,1.5;3.8,3.0,1.5")
parser.add_argument("--speed", type=float, default=1.2)
parser.add_argument("--seconds", type=float, default=8.0)
parser.add_argument("--every", type=float, default=0.1)
parser.add_argument("--eye", default="0.3,-1.8,1.7")
parser.add_argument("--target", default="3.8,1.2,0.8")
parser.add_argument("--size", default="960x540")
add_launcher_args(parser)
args = parser.parse_args()
args.enable_cameras = True


def main() -> None:
    import isaaclab.sim as sim_utils
    import numpy as np
    import torch
    from PIL import Image

    vec = lambda s: tuple(float(v) for v in s.split(","))  # noqa: E731
    W, H = (int(v) for v in args.size.split("x"))
    os.makedirs(os.path.join(args.out, "frames"), exist_ok=True)
    sim_cfg = sim_utils.SimulationCfg(dt=0.005, device=args.device or "cuda:0")
    with launch_simulation(sim_cfg, args):
        sim = sim_utils.SimulationContext(sim_cfg)
        from isaaclab.sensors import Camera, CameraCfg   # after the app is up (an earlier pxr clashes with Kit's)

        from unicorn_sim.sim.racing_sim import RacingSim, RacingSimCfg
        from unicorn_sim.worlds.hall.hall_world import set_exposure, spawn_hall
        from unicorn_sim.worlds.hall.ros2_options import WORLD_EXPOSURE, WORLDS
        from unicorn_sim.worlds.people import LIB, MocapPerson, Pedestrian

        rs = RacingSim(RacingSimCfg(map_yaml="", start_pose=vec(args.car), sensors=("scan", "mid360"),
                                    raycast_extra_targets=("/World/Hall/visual",)), sim)
        spawn_hall(WORLDS[args.world], prim_path="/World/Hall", disable_ground=False)
        floor = sim_utils.get_current_stage().GetPrimAtPath("/World/Hall/collision/floor_col")
        if floor.IsValid():
            floor.SetActive(False)
        set_exposure(WORLD_EXPOSURE.get(args.world, 0.0))
        route = [vec(p) for p in args.route.split(";")]
        if args.mocap:
            usd = (f"{LIB}/Characters/{args.avatar}/{args.avatar}.usd" if args.kind == "reallusion" and not args.avatar.endswith(".usd")
                   and not args.avatar.endswith(".usda") else os.path.abspath(args.avatar))
            person = MocapPerson(rs, usd, "walker", route, kind=args.kind, speed=args.speed)
        else:
            person = Pedestrian(rs, os.path.abspath(args.avatar), "walker", route, speed=args.speed)
        cam = Camera(CameraCfg(prim_path="/World/CheckCam", update_period=0.0, height=H, width=W, data_types=["rgb"],
                               spawn=sim_utils.PinholeCameraCfg(focal_length=18.0, horizontal_aperture=20.955,
                                                                clipping_range=(0.05, 100.0))))
        sim.reset()
        rs.start()
        cam.set_world_poses_from_view(torch.tensor([vec(args.eye)], device=rs.device), torch.tensor([vec(args.target)], device=rs.device))
        a0, da, nb = rs.scan_geometry()
        ang = a0 + da * np.arange(nb)
        every = max(1, int(round(args.every / rs.dt)))
        recs, frames = [], []
        k = 0
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        while k * rs.dt < args.seconds:
            rs.set_command(0.0, 0.0)
            person.update(rs.time)
            rs.step()
            k += 1
            if k % every == 0:
                r = rs.scan()[0].cpu().numpy(); o = rs.scan_origin()[0].cpu().numpy()
                x, y, yaw = (float(t[0]) for t in rs.pose())
                f = np.isfinite(r)
                pts = np.c_[o[0] + r[f] * np.cos(yaw + ang[f]), o[1] + r[f] * np.sin(yaw + ang[f])]
                near = np.hypot(pts[:, 0] - person.x, pts[:, 1] - person.y) < 0.6
                m = rs.points()
                recs.append({"t": round(rs.time, 2), "person": [round(person.x, 3), round(person.y, 3), round(person.heading, 3)],
                             "walking": person.walking, "scan_points_on_person": int(near.sum()), "mid360_points": len(m)})
                for _ in range(2):
                    sim.render()
                cam.update(rs.dt, force_recompute=True)
                img = cam.data.output["rgb"][0, ..., :3]
                img = (img.torch if hasattr(img, "torch") else torch.as_tensor(img)).cpu().numpy().astype(np.uint8)
                fn = os.path.join(args.out, "frames", f"f_{len(frames):03d}.png")
                Image.fromarray(img).save(fn); frames.append(fn)
                if len(frames) % 10 == 1:
                    fig, ax = plt.subplots(figsize=(6, 6))
                    ax.scatter(pts[~near, 0], pts[~near, 1], s=2, c="0.5"); ax.scatter(pts[near, 0], pts[near, 1], s=6, c="r")
                    ax.plot(x, y, "b^"); ax.set_xlim(x - 1, x + 5); ax.set_ylim(y - 3, y + 3); ax.set_aspect("equal"); ax.grid(True)
                    ax.set_title(f"t {rs.time:.1f} s: 2D scan, red = on the person ({near.sum()} points)")
                    fig.savefig(os.path.join(args.out, f"scan_{len(frames):03d}.png"), dpi=70); plt.close(fig)
        ims = [Image.open(f).resize((W // 2, H // 2)) for f in frames]
        ims[0].save(os.path.join(args.out, "walk.gif"), save_all=True, append_images=ims[1:], duration=int(1000 * args.every), loop=0)
        walk = [r for r in recs if r["walking"]]
        info = {"avatar": os.path.abspath(args.avatar), "route": args.route, "speed": args.speed, "frames": len(frames),
                "scan_points_on_person_median_walking": float(np.median([r["scan_points_on_person"] for r in walk])) if walk else None,
                "records": recs}
        json.dump(info, open(os.path.join(args.out, "check.json"), "w"), indent=1)
        print("[check_people]", {k: v for k, v in info.items() if k != "records"}, flush=True)
        os._exit(0)


if __name__ == "__main__":
    main()
