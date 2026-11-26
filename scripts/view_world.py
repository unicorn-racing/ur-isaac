"""Look around a world (hall or room twin) with the car in it, without ROS: for the WebRTC livestream.

    PUBLIC_IP=<this machine's address the viewer reaches> OMNI_KIT_ACCEPT_EULA=YES PYTHONPATH=$PWD \
        python scripts/view_world.py --world room_i104 [--drive "1.0,0.2,30"] [--seconds 0] --livestream 1

Then the "Isaac Sim WebRTC Streaming Client" (Linux, macOS) connects to PUBLIC_IP (signal TCP 49100, video UDP 47998;
one viewer at a time, no authentication: lab network or VPN only). The viewport is the Kit viewport: drag to orbit,
right-drag + WASD to fly. The car stands at --start, or drives the --drive segments ("speed,steer,seconds;...") over and
over (choose a free loop: nothing stops it from hitting furniture). --seconds 0 = until stopped (Ctrl-C / kill).
The world's RTX exposure is the one ros2_sim.py --world uses (WORLD_EXPOSURE), or --exposure.
"""
from __future__ import annotations

import argparse
import os
import sys
import time

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from isaaclab.app import add_launcher_args, launch_simulation  # noqa: E402

from unicorn_sim.worlds.hall.ros2_options import WORLD_EXPOSURE, WORLDS  # noqa: E402

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--world", default="room_i104", choices=list(WORLDS))
parser.add_argument("--usd", default="", help="another world USD (default: the --world one)")
parser.add_argument("--start", default="", help="x,y,yaw of the car (default per world)")
parser.add_argument("--drive", default="", help="speed,steer,seconds[;...] repeated; empty = the car stands")
parser.add_argument("--seconds", type=float, default=0.0)
parser.add_argument("--exposure", type=float, default=None)
parser.add_argument("--eye", default="", help="viewport eye x,y,z (default per world)")
parser.add_argument("--target", default="", help="viewport target x,y,z")
add_launcher_args(parser)
args = parser.parse_args()

# per world: car start, a free loop to drive, the first viewport
DEFAULTS = {"room_i104": {"start": "3.0,-15.5,0", "eye": "8.0,-17.0,3.0", "target": "1.0,-6.0,0.3"},
            "hall_v2": {"start": "9.5,4.3,0", "eye": "1.0,-3.0,4.0", "target": "10.0,5.0,0.3"},
            "hall_v1_flat": {"start": "9.5,4.3,0", "eye": "1.0,-3.0,4.0", "target": "10.0,5.0,0.3"}}


def main() -> None:
    import isaaclab.sim as sim_utils

    from unicorn_sim.sim.racing_sim import RacingSim, RacingSimCfg
    from unicorn_sim.worlds.hall.hall_world import set_exposure, spawn_hall

    d = DEFAULTS.get(args.world, {"start": "0,0,0", "eye": "-5,-5,4", "target": "0,0,0"})
    vec = lambda s: tuple(float(v) for v in s.split(","))  # noqa: E731
    start, eye, target = vec(args.start or d["start"]), vec(args.eye or d["eye"]), vec(args.target or d["target"])
    segs = [vec(s) for s in args.drive.split(";") if s.strip()]
    usd = os.path.abspath(args.usd or WORLDS[args.world])
    sim_cfg = sim_utils.SimulationCfg(dt=0.005, device=args.device or "cuda:0")
    with launch_simulation(sim_cfg, args):
        sim = sim_utils.SimulationContext(sim_cfg)
        rs = RacingSim(RacingSimCfg(map_yaml="", start_pose=start, sensors=("scan",),
                                    raycast_extra_targets=("/World/Hall/visual",)), sim)
        spawn_hall(usd, prim_path="/World/Hall", disable_ground=False)
        floor = sim_utils.get_current_stage().GetPrimAtPath("/World/Hall/collision/floor_col")
        if floor.IsValid():
            floor.SetActive(False)
        set_exposure(args.exposure if args.exposure is not None else WORLD_EXPOSURE.get(args.world, 0.0))
        sim.reset()
        rs.start()
        sim.set_camera_view(eye, target)
        print(f"[view_world] {usd} up; viewer: WebRTC client -> {os.environ.get('PUBLIC_IP', '127.0.0.1')}", flush=True)
        t0 = time.time()
        k = 0
        while True:
            if segs:
                period = sum(s[2] for s in segs)
                t = (k * rs.dt) % period
                for v, st, secs in segs:
                    if t < secs:
                        rs.set_command(v, st)
                        break
                    t -= secs
            else:
                rs.set_command(0.0, 0.0)
            rs.step(render=(k % 7 == 0))
            if k % 7 == 0:
                # real time: the livestream shows the world at its own pace
                lag = k * rs.dt - (time.time() - t0)
                if lag > 0:
                    time.sleep(lag)
            k += 1
            if args.seconds and time.time() - t0 > args.seconds:
                break
        os._exit(0)


if __name__ == "__main__":
    main()
