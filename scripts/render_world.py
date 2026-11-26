"""RTX stills of a world USD (hall or room twin) in Isaac: fixed views and the car's front camera.

    OMNI_KIT_ACCEPT_EULA=YES PYTHONPATH=$PWD python scripts/render_world.py --usd <world>_flat.usda --out <dir> \
        --views "ex,ey,ez,tx,ty,tz;..." [--car x,y,yaw] [--size 1280x720]

The world is spawned as ``--world`` does in ``ros2_sim.py``. <dir>/view_<k>.png is a 18 mm camera at eye (ex, ey, ez)
looking at (tx, ty, tz); with --car the car stands at (x, y, yaw) and <dir>/car_front.png is its front camera. Checks
how the twin's materials and lights come out in RTX (Blender's Cycles renders are not what Isaac shows).
"""
from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from isaaclab.app import add_launcher_args, launch_simulation  # noqa: E402

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--usd", required=True)
parser.add_argument("--out", required=True)
parser.add_argument("--views", default="")
parser.add_argument("--car", default="0,0,0")
parser.add_argument("--size", default="1280x720")
parser.add_argument("--light-intensity", type=float, default=None, help="RacingSim dome light (default: its own)")
parser.add_argument("--exposure", type=float, default=0.0, help="RTX exposure in stops (filmIso = 100 * 2^stops)")
parser.add_argument("--light-scale", type=float, default=1.0, help="multiply the world's own lights (spawn_hall light_scale)")
add_launcher_args(parser)
args = parser.parse_args()
args.enable_cameras = True
if not any(a == "--device" or a.startswith("--device=") for a in sys.argv[1:]):
    args.device = "cpu"


def main() -> None:
    import isaaclab.sim as sim_utils
    import numpy as np
    from isaaclab_physx.physics import PhysxCfg
    from PIL import Image
    from unicorn_sim.sim.racing_sim import RacingSim, RacingSimCfg
    from unicorn_sim.worlds.hall.hall_world import spawn_hall

    W, H = (int(v) for v in args.size.lower().split("x"))
    os.makedirs(args.out, exist_ok=True)
    car = tuple(float(v) for v in args.car.split(","))
    sim_cfg = sim_utils.SimulationCfg(dt=0.005, device=args.device, physics=PhysxCfg())
    with launch_simulation(sim_cfg, args):
        sim = sim_utils.SimulationContext(sim_cfg)
        kw = {"light_intensity": args.light_intensity} if args.light_intensity is not None else {}
        rs = RacingSim(RacingSimCfg(map_yaml="", start_pose=car, sensors=("camera",), camera_size=(W, H),
                                    raycast_extra_targets=("/World/Hall/visual",), **kw), sim)
        spawn_hall(os.path.abspath(args.usd), prim_path="/World/Hall", disable_ground=False, light_scale=args.light_scale)
        floor = sim_utils.get_current_stage().GetPrimAtPath("/World/Hall/collision/floor_col")
        if floor.IsValid():
            floor.SetActive(False)
        import torch
        from isaaclab.sensors import Camera, CameraCfg

        # an Isaac Lab Camera made before sim.reset() (a bare replicator render product made after it gives empty frames)
        cam = Camera(CameraCfg(prim_path="/World/ViewCam", update_period=0.0, height=H, width=W, data_types=["rgb"],
                               spawn=sim_utils.PinholeCameraCfg(focal_length=18.0, horizontal_aperture=20.955,
                                                                clipping_range=(0.05, 200.0))))
        if args.exposure:
            from unicorn_sim.worlds.hall.hall_world import set_exposure

            set_exposure(args.exposure)
        sim.reset()
        rs.start()
        rs.set_command(0.0, 0.0)
        for _ in range(120):
            rs.step()
        Image.fromarray(np.asarray(rs.image())).save(os.path.join(args.out, "car_front.png"))
        for k, v in enumerate(s_ for s_ in args.views.split(";") if s_.strip()):
            ex, ey, ez, tx, ty, tz = (float(t) for t in v.split(","))
            cam.set_world_poses_from_view(torch.tensor([[ex, ey, ez]], device=rs.device, dtype=torch.float32),
                                          torch.tensor([[tx, ty, tz]], device=rs.device, dtype=torch.float32))
            for _ in range(20):
                sim.render()
            cam.update(rs.dt, force_recompute=True)
            img = cam.data.output["rgb"][0, ..., :3]
            img = (img.torch if hasattr(img, "torch") else torch.as_tensor(img)).cpu().numpy().astype(np.uint8)
            Image.fromarray(img).save(os.path.join(args.out, f"view_{k}.png"))
            print(f"[render_world] view {k} saved", flush=True)
        sys.stdout.flush()
        os._exit(0)


if __name__ == "__main__":
    main()
