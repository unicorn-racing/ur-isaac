"""RTX stills of a duct track in its hall from the car: the car's front camera (car height) and a chase view.

    OMNI_KIT_ACCEPT_EULA=YES PYTHONPATH=$PWD python scripts/fullstack/render_still.py --track hall_oval_v1 --out <dir> \
        [--s 0,12] [--size 1280x720] [--chase]

For each arc length on the centre line (--s, metres from the layout's start): the car is placed there and settles,
then <dir>/still_s<s>_front.png is the front camera (RacingSim's camera, 0.13 m-ish above the floor as on the car)
and, with --chase, <dir>/still_s<s>_chase.png a camera 1.6 m behind and 0.55 m above the car looking along it.
"""
from __future__ import annotations

import argparse
import math
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from isaaclab.app import add_launcher_args, launch_simulation  # noqa: E402

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--track", default="hall_oval_v1")
parser.add_argument("--out", required=True)
parser.add_argument("--s", default="0", help="comma list of arc lengths on the centre line [m]")
parser.add_argument("--size", default="1280x720")
parser.add_argument("--chase", action="store_true")
parser.add_argument("--chase-renders", type=int, default=8, help="RTX renders before the chase frame is read")
parser.add_argument("--duct-look", default="yellow", choices=["yellow", "grey"], help="duct colours (spawn.LOOKS)")
parser.add_argument("--settle-steps", type=int, default=120)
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
    from unicorn_sim.worlds.duct.layout import closed_polyline, load_layout, resample
    from unicorn_sim.worlds.duct.spawn import DUCT_PRIM, spawn_duct_track
    from unicorn_sim.worlds.hall.hall_world import spawn_hall
    from unicorn_sim.worlds.hall.ros2_options import HALL_PRIM, WORLDS

    lay = load_layout(args.track)
    W, H = (int(v) for v in args.size.lower().split("x"))
    os.makedirs(args.out, exist_ok=True)
    cl = np.array(resample(closed_polyline(lay.centerline_hall()), 0.05))
    L = 0.05 * (len(cl) - 1)
    sim_cfg = sim_utils.SimulationCfg(dt=0.005, device=args.device, physics=PhysxCfg())
    with launch_simulation(sim_cfg, args):
        sim = sim_utils.SimulationContext(sim_cfg)
        start = lay.start_pose()
        rs = RacingSim(RacingSimCfg(map_yaml="", start_pose=start, sensors=("camera",), camera_size=(W, H),
                                    suspension="real", raycast_extra_targets=(HALL_PRIM + "/visual", DUCT_PRIM + "/visual")), sim)
        spawn_hall(WORLDS[lay.hall], prim_path=HALL_PRIM, disable_ground=False)
        floor = sim_utils.get_current_stage().GetPrimAtPath(HALL_PRIM + "/collision/floor_col")
        if floor.IsValid():
            floor.SetActive(False)
        spawn_duct_track(lay, look=args.duct_look)
        chase = None
        if args.chase:    # before sim.reset(): made later, the camera renders nothing (chase_cam.py)
            sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
            from chase_cam import ChaseCam

            chase = ChaseCam(rs, W, H, focal_length=18.0, renders_per_frame=args.chase_renders,
                             hide_car_between=True)
        sim.reset()
        rs.start()
        for sv in (float(v) for v in args.s.split(",")):
            i = int(round((sv % L) / 0.05))
            x, y, hdeg = cl[i]
            yaw = math.radians(hdeg)
            rs.reset((float(x), float(y), yaw))
            rs.set_command(0.0, 0.0)
            for _ in range(args.settle_steps):
                rs.step()
            img = rs.image()
            Image.fromarray(np.asarray(img)).save(os.path.join(args.out, f"still_s{sv:g}_front.png"))
            print(f"[still] s={sv:g} pose=({x:.2f},{y:.2f},{hdeg:.1f}deg) front saved", flush=True)
            if chase is not None:
                eye = (x - 1.6 * math.cos(yaw), y - 1.6 * math.sin(yaw), 0.55)
                tgt = (x + 2.0 * math.cos(yaw), y + 2.0 * math.sin(yaw), 0.15)
                img = chase.render(sim, eye, tgt)
                Image.fromarray(img).save(os.path.join(args.out, f"still_s{sv:g}_chase.png"))
                print(f"[still] s={sv:g} chase saved", flush=True)
        sys.stdout.flush()
        os._exit(0)


if __name__ == "__main__":
    main()
