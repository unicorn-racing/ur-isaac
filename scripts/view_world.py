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
import math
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
parser.add_argument("--path", default="", help="closed loop x,y;x,y;... (smoothed) the car follows by pure pursuit "
                    "(unicorn_sim.demo.AutoDrive); 'ducts' = the I104 duct track of 2026-11-26 (room_i104)")
parser.add_argument("--speed", type=float, default=1.5, help="--path: speed [m/s]")
parser.add_argument("--people", default="", help="avatar USD (sim-assets tools/people/build_avatar.py): put the world's "
                    "default people in (PEOPLE: walkers on routes, standing ones), unicorn_sim.worlds.people")
parser.add_argument("--isaac-people", action="store_true", help="also NVIDIA's own people (Isaac 6.2 library) on the "
                    "world's ISAAC_PEOPLE routes, with NVIDIA's motion-capture walk (MocapPerson)")
parser.add_argument("--procedural", action="store_true", help="--people: our own procedural gait instead of NVIDIA's "
                    "motion-capture clips")
parser.add_argument("--track", default="", help="duct track layout (unicorn_sim/worlds/duct/layouts/<name>.yaml): its ducts "
                    "are built in the world; with --path track the car follows the layout's centre line")
parser.add_argument("--seconds", type=float, default=0.0)
parser.add_argument("--snap", default="", help="also save frames of the viewport camera (eye/target) every 0.2 s into this "
                    "folder and a GIF at the end (needs --seconds)")
parser.add_argument("--exposure", type=float, default=None)
parser.add_argument("--eye", default="", help="viewport eye x,y,z (default per world)")
parser.add_argument("--target", default="", help="viewport target x,y,z")
add_launcher_args(parser)
args = parser.parse_args()
if args.snap:
    args.enable_cameras = True

# room_i104: a loop inside where the duct track lay on 2026-11-26 (west duct x ~1.0, south duct y ~-1.2, the east diagonal
# duct, round the S-shaped duct at x 2.5-3.0, y 1.7-3.6), >= 0.6 m from where the ducts were
PATHS = {"ducts": "1.7,1.0;2.4,-0.3;4.0,-0.6;5.5,-0.6;6.1,-0.2;5.9,0.7;5.0,2.1;4.0,2.9;3.2,4.1;2.0,4.0;1.6,2.8"}

# per world: people (name, route [(x, y, pause_s)], speed); one point = stands there facing `heading`
PEOPLE = {"room_i104": [("walker", [(0.8, -1.6, 2.0), (0.8, 4.6, 2.0)], 1.2, 0.0),     # west of the old duct loop
                        ("stander", [(2.9, 2.6, 0.0)], 0.0, -1.2)]}                    # inside it, where the S duct lay

# per world: NVIDIA characters (Isaac/People/Characters/<name>) on routes, motion-capture walk
ISAAC_PEOPLE = {"room_i104": [("male_adult_construction_05_new", [(7.2, -1.8, 1.5), (7.2, 3.8, 1.5)], 1.3),
                              ("F_Business_02", [(0.2, 6.0, 2.0), (4.0, 6.0, 2.0)], 1.2),
                              ("M_Medical_01", [(4.6, -1.6, 0.0)], 0.0)]}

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
    drive = None
    if args.path:
        import numpy as np

        from unicorn_sim.demo import AutoDrive

        if args.path == "track":
            from unicorn_sim.worlds.duct.layout import load_layout
            P = np.asarray(load_layout(args.track).centerline_hall())[::6]
        else:
            P = np.array([vec(q) for q in PATHS.get(args.path, args.path).split(";") if q.strip()])
        for _ in range(4):        # Chaikin, closed
            Q = np.empty((2 * len(P), 2))
            Q[0::2] = 0.75 * P + 0.25 * np.roll(P, -1, 0); Q[1::2] = 0.25 * P + 0.75 * np.roll(P, -1, 0)
            P = Q
        drive = AutoDrive(P, args.speed, lookahead=0.8)
        if not args.start:
            h = P[1] - P[0]
            start = (float(P[0, 0]), float(P[0, 1]), float(np.arctan2(h[1], h[0])))
        if not args.eye:
            c = P.mean(0)
            eye, target = (c[0] + 5.0, c[1] - 5.0, 4.0), (c[0], c[1], 0.0)
    usd = os.path.abspath(args.usd or WORLDS[args.world])
    sim_cfg = sim_utils.SimulationCfg(dt=0.005, device=args.device or "cuda:0")
    with launch_simulation(sim_cfg, args):
        sim = sim_utils.SimulationContext(sim_cfg)
        targets = ("/World/Hall/visual",) + (("/World/Duct/visual",) if args.track else ())
        rs = RacingSim(RacingSimCfg(map_yaml="", start_pose=start, sensors=("scan",), raycast_extra_targets=targets), sim)
        if args.track:
            from unicorn_sim.worlds.duct.layout import load_layout
            from unicorn_sim.worlds.duct.spawn import spawn_duct_track
            print("[view_world] ducts", spawn_duct_track(load_layout(args.track)).get("capsules"), "capsules", flush=True)
        spawn_hall(usd, prim_path="/World/Hall", disable_ground=False)
        floor = sim_utils.get_current_stage().GetPrimAtPath("/World/Hall/collision/floor_col")
        if floor.IsValid():
            floor.SetActive(False)
        set_exposure(args.exposure if args.exposure is not None else WORLD_EXPOSURE.get(args.world, 0.0))
        people = []
        from unicorn_sim.worlds.people import LIB, MocapPerson, Pedestrian

        if args.people:
            for nm, route, sp, hd in PEOPLE.get(args.world, []):
                if args.procedural:
                    people.append(Pedestrian(rs, os.path.abspath(args.people), nm, route, speed=sp or 1.0, heading=hd))
                else:
                    people.append(MocapPerson(rs, os.path.abspath(args.people), nm, route, kind="ours", speed=sp or 1.0,
                                              heading=hd))
        if args.isaac_people:
            for i, (ch, route, sp) in enumerate(ISAAC_PEOPLE.get(args.world, [])):
                people.append(MocapPerson(rs, f"{LIB}/Characters/{ch}/{ch}.usd", f"isaac{i}", route, kind="reallusion",
                                          speed=sp or 1.0, heading=math.pi / 2))
        cam = None
        if args.snap:
            from isaaclab.sensors import Camera, CameraCfg

            os.makedirs(args.snap, exist_ok=True)
            cam = Camera(CameraCfg(prim_path="/World/SnapCam", update_period=0.0, height=540, width=960, data_types=["rgb"],
                                   spawn=sim_utils.PinholeCameraCfg(focal_length=16.0, horizontal_aperture=20.955,
                                                                    clipping_range=(0.05, 200.0))))
        sim.reset()
        rs.start()
        if cam is not None:
            import torch as _t
            cam.set_world_poses_from_view(_t.tensor([eye], device=rs.device, dtype=_t.float32),
                                          _t.tensor([target], device=rs.device, dtype=_t.float32))
        snaps = []
        sim.set_camera_view(eye, target)
        print(f"[view_world] {usd} up; viewer: WebRTC client -> {os.environ.get('PUBLIC_IP', '127.0.0.1')}", flush=True)
        t0 = time.time()
        k = 0
        while True:
            if drive is not None:
                x, y, yaw = (float(t[0]) for t in rs.pose())
                rs.set_command(*drive(k * rs.dt, x, y, yaw))
            elif segs:
                period = sum(s[2] for s in segs)
                t = (k * rs.dt) % period
                for v, st, secs in segs:
                    if t < secs:
                        rs.set_command(v, st)
                        break
                    t -= secs
            else:
                rs.set_command(0.0, 0.0)
            if k % 4 == 0:
                for pp in people:
                    pp.update(rs.time)
            rs.step(render=(k % 7 == 0))
            if k % 7 == 0:
                # real time: the livestream shows the world at its own pace
                lag = k * rs.dt - (time.time() - t0)
                if lag > 0:
                    time.sleep(lag)
            k += 1
            if k % 1000 == 0:
                x, y, yaw = (float(t[0]) for t in rs.pose())
                laps = f", laps {drive.lap_times}" if drive is not None else ""
                print(f"[view_world] t={k * rs.dt:6.1f} s pose=({x:.2f}, {y:.2f}, {yaw:.2f}){laps}", flush=True)
            if cam is not None and k % 40 == 0:
                sim.render()
                cam.update(rs.dt, force_recompute=True)
                im = cam.data.output["rgb"][0, ..., :3]
                im = (im.torch if hasattr(im, "torch") else _t.as_tensor(im)).cpu().numpy().astype("uint8")
                from PIL import Image as _I
                fn = os.path.join(args.snap, f"f_{len(snaps):03d}.png"); _I.fromarray(im).save(fn); snaps.append(fn)
            if args.seconds and time.time() - t0 > args.seconds:
                if snaps:
                    from PIL import Image as _I
                    ims = [_I.open(f).resize((480, 270)) for f in snaps]
                    ims[0].save(os.path.join(args.snap, "scene.gif"), save_all=True, append_images=ims[1:], duration=200, loop=0)
                break
        os._exit(0)


if __name__ == "__main__":
    main()
