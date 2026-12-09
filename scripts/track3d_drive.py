"""Drive the car slowly round a 3D track (hills, banked turns; ``unicorn_sim.worlds.track3d``) on ground truth.

The car (PhysX wheels on the track's triangle-mesh collider, no tire model: the O3 tire model assumes a flat floor)
follows the centre line by pure pursuit on its ground-truth (x, y, yaw) at a constant speed. Logged at 30 Hz: pose
(x, y, z, roll, pitch, yaw), speed, lateral offset from the centre line and the surface height under the car.
Optionally a chase camera fixed behind the car renders an RGB clip (RTX renderer: ``--chase``).

    python scripts/track3d_drive.py --out <dir> [--laps 1] [--speed 1.0] [--chase] [--headless]

Writes ``track3d.json`` (centre line with height and bank), ``drive.csv``, ``summary.json`` and with ``--chase``
``chase/NNNNN.jpg`` + ``chase.webp``.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from isaaclab.app import add_launcher_args, launch_simulation  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--laps", type=float, default=1.0)
ap.add_argument("--speed", type=float, default=1.0, help="constant target speed [m/s]")
ap.add_argument("--lookahead", type=float, default=0.9, help="pure pursuit look-ahead [m]")
ap.add_argument("--max-seconds", type=float, default=200.0)
ap.add_argument("--settle", type=float, default=1.0)
ap.add_argument("--physics-hz", type=int, default=240)
ap.add_argument("--fps", type=int, default=30)
ap.add_argument("--bank-max", type=float, default=None, help="override the track's bank at full curvature [deg]")
ap.add_argument("--hill-scale", type=float, default=1.0, help="scale all hill and roller heights")
ap.add_argument("--heightmap", default="", help="greyscale heightmap image for a terrain under the track")
ap.add_argument("--terrain-size", type=float, default=44.0, help="terrain patch edge [m]")
ap.add_argument("--terrain-height", type=float, default=1.5, help="terrain height range [m]")
ap.add_argument("--terrain-centre", default="13.2,9.2", help="terrain patch centre x,y [m]")
ap.add_argument("--terrain-texture", default="", help="albedo image tiled over the terrain (every 2 m)")
ap.add_argument("--no-hills", action="store_true", help="drop the spec's long hills (the terrain gives the climbs)")
ap.add_argument("--chase", action="store_true", help="render a chase-camera clip (RTX)")
ap.add_argument("--chase-every", type=int, default=2, help="render every N-th frame")
ap.add_argument("--chase-size", default="960,540")
ap.add_argument("--chase-back", type=float, default=1.3, help="chase camera behind the body origin [m]")
ap.add_argument("--chase-up", type=float, default=0.55, help="chase camera above the body origin [m]")
add_launcher_args(ap)
args = ap.parse_args()
if args.chase:
    args.enable_cameras = True      # the RTX renderer for the chase camera


def main() -> None:
    import isaaclab.sim as sim_utils
    from isaaclab_physx.physics import PhysxCfg

    sim_cfg = sim_utils.SimulationCfg(dt=1.0 / args.physics_hz, device=args.device, physics=PhysxCfg())
    with launch_simulation(sim_cfg, args):
        import numpy as np
        import torch

        from unicorn_sim.sim.racing_sim import RacingSim, RacingSimCfg
        from unicorn_sim.vehicles import UNICORN_5 as car
        from unicorn_sim.worlds.track3d.geometry import Track3D, Track3DSpec
        from unicorn_sim.worlds.track3d.spawn import spawn_track3d

        os.makedirs(args.out, exist_ok=True)
        spec = Track3DSpec()
        if args.bank_max is not None:
            spec.bank_max_deg = args.bank_max
        spec.rollers = [(c, a * args.hill_scale, w) for c, a, w in spec.rollers]
        spec.hills = [(c, a * args.hill_scale, w) for c, a, w in spec.hills]
        if args.no_hills:
            spec.hills = []
        hf = None
        if args.heightmap:
            from unicorn_sim.worlds.track3d.terrain import Heightfield

            cx, cy = (float(v) for v in args.terrain_centre.split(","))
            hf = Heightfield(args.heightmap, size_m=args.terrain_size, height_m=args.terrain_height, centre=(cx, cy))
        track = Track3D(spec, ground=hf)
        track.save(os.path.join(args.out, "track3d.json"))
        print("[track3d]", json.dumps(track.summary()), flush=True)

        x0, y0 = (float(v) for v in track.xy[0])
        start = (x0, y0, float(track.psi[0]))
        sim = sim_utils.SimulationContext(sim_cfg)
        rs = RacingSim(RacingSimCfg(map_yaml="", start_pose=start, sensors=("imu",), detection_box=True,
                                    dynamics="physx", suspension="real", ground_color=(0.20, 0.27, 0.13),
                                    lidar_ground="plane"), sim)
        spawn_track3d(track)
        if hf is not None:
            from unicorn_sim.worlds.track3d.spawn import spawn_terrain

            spawn_terrain(*hf.carved_mesh(track), texture=os.path.abspath(args.terrain_texture) if args.terrain_texture
                          else "")

        cam = None
        if args.chase:
            from isaaclab.sensors import Camera, CameraCfg

            W, H = (int(v) for v in args.chase_size.split(","))
            # fixed to the car body, behind and above, pitched down: a camera fixed in the world does not draw the
            # car (known issue, notes/2026-11-29-camera-stack.md); one on the car does. It rolls with the car, so the
            # banking shows as a tilted horizon.
            back, up = args.chase_back, args.chase_up
            th = math.atan2(up - 0.05, back + 0.6)
            cam = Camera(CameraCfg(prim_path="/World/envs/env_0/Robot/base_link/chase_cam", width=W, height=H,
                                   data_types=["rgb"], update_period=0.0,
                                   spawn=sim_utils.PinholeCameraCfg(focal_length=16.0, clipping_range=(0.05, 200.0)),
                                   offset=CameraCfg.OffsetCfg(pos=(-back, 0.0, up),
                                                              rot=(0.0, math.sin(th / 2), 0.0, math.cos(th / 2)),
                                                              convention="world")))
            os.makedirs(os.path.join(args.out, "chase"), exist_ok=True)
        sim.reset()
        rs.start()
        rs.reset(start)
        # the track is a thin mat (spec.base) above the floor: lift the car onto it
        root = torch.cat([rs.robot.data.root_link_pos_w.torch if hasattr(rs.robot.data.root_link_pos_w, "torch")
                          else torch.as_tensor(rs.robot.data.root_link_pos_w),
                          rs.robot.data.root_link_quat_w.torch if hasattr(rs.robot.data.root_link_quat_w, "torch")
                          else torch.as_tensor(rs.robot.data.root_link_quat_w)], 1).clone()
        root[:, 2] = car.INIT_HEIGHT + float(track.z_at(0, 0.0)) + 0.01
        rs.robot.write_root_pose_to_sim_index(root_pose=root)

        steps = args.physics_hz // args.fps
        n_max = int(args.max_seconds * args.fps)
        f = open(os.path.join(args.out, "drive.csv"), "w")
        f.write("frame,t,x,y,z,roll_deg,pitch_deg,yaw,vx,cmd_steer,s,lat_m,surf_z,body_minus_surf\n")
        n = len(track.xy)
        i_near = 0
        progress = 0.0
        prev_i = 0
        lap_len = track.length
        result = "timeout"
        wall0 = time.time()
        max_lat = 0.0
        min_clear, max_roll, max_pitch = 9.0, 0.0, 0.0
        frames_rendered = 0
        for k in range(n_max):
            t = k / args.fps
            x, y, yaw = (float(v[0]) for v in rs.pose())
            vx = float(rs.twist()[0][0])
            # nearest centre-line sample: a local search around the last one
            win = np.arange(i_near - 40, i_near + 41) % n
            d2 = (track.xy[win, 0] - x) ** 2 + (track.xy[win, 1] - y) ** 2
            i_near = int(win[np.argmin(d2)])
            di = (i_near - prev_i + n // 2) % n - n // 2
            progress += di * track.ds
            prev_i = i_near
            lat = float(np.dot(np.array([x, y]) - track.xy[i_near], track.nrm[i_near]))
            if t >= args.settle:
                tgt = track.xy[(i_near + int(round(args.lookahead / track.ds))) % n]
                alpha = math.atan2(tgt[1] - y, tgt[0] - x) - yaw
                alpha = (alpha + math.pi) % (2 * math.pi) - math.pi
                steer = math.atan2(2.0 * car.WHEELBASE * math.sin(alpha), args.lookahead)
                steer = max(-car.MAX_STEER, min(car.MAX_STEER, steer))
                speed = args.speed
            else:
                steer, speed = 0.0, 0.0
            rs.set_command(speed, steer)
            render = cam is not None and k % args.chase_every == 0
            for j in range(steps):
                rs.step(render=render and j == steps - 1)
            roll, pitch, zb = (float(v[0]) for v in rs.attitude())
            pos = rs.robot.data.root_link_pos_w
            pos = (pos.torch if hasattr(pos, "torch") else torch.as_tensor(pos))[0].cpu().numpy()
            surf = float(track.z_at(i_near, lat))
            f.write(f"{k},{t:.4f},{pos[0]:.4f},{pos[1]:.4f},{pos[2]:.4f},{math.degrees(roll):.2f},"
                    f"{math.degrees(pitch):.2f},{yaw:.4f},{vx:.3f},{steer:.4f},{progress:.3f},{lat:.3f},{surf:.4f},"
                    f"{pos[2] - surf:.4f}\n")
            if t >= args.settle:
                max_lat = max(max_lat, abs(lat))
                max_roll = max(max_roll, abs(math.degrees(roll)))
                max_pitch = max(max_pitch, abs(math.degrees(pitch)))
                min_clear = min(min_clear, pos[2] - surf)
            if cam is not None and render:
                cam.update(rs.dt, force_recompute=True)
                rgb = cam.data.output["rgb"]
                rgb = (rgb.torch if hasattr(rgb, "torch") else torch.as_tensor(rgb))[0].cpu().numpy()[..., :3]
                if k > 0:          # the first render shows the previous pose
                    from PIL import Image

                    Image.fromarray(rgb.astype(np.uint8)).save(os.path.join(args.out, "chase", f"{k:05d}.jpg"),
                                                               quality=88)
                    frames_rendered += 1
            if abs(math.degrees(roll)) > 60 or abs(math.degrees(pitch)) > 60:
                result = "flipped"
                break
            if abs(lat) > track.spec.width / 2 + 0.3:
                result = "left the track"
                break
            if progress >= args.laps * lap_len:
                result = "done"
                break
            if k % (10 * args.fps) == 0:
                print(f"[track3d] t {t:5.1f} s  s {progress:6.2f}/{args.laps * lap_len:.1f} m  z {pos[2]:.3f}  "
                      f"roll {math.degrees(roll):5.1f}  pitch {math.degrees(pitch):5.1f}  v {vx:.2f}  lat {lat:+.2f}",
                      flush=True)
        f.close()
        summ = {"result": result, "laps_target": args.laps, "distance_m": round(progress, 2), "sim_s": round(t, 2),
                "wall_s": round(time.time() - wall0, 1), "speed_cmd": args.speed, "max_abs_lat_m": round(max_lat, 3),
                "max_abs_roll_deg": round(max_roll, 1), "max_abs_pitch_deg": round(max_pitch, 1),
                "min_body_above_surface_m": round(float(min_clear), 3), "track": track.summary(),
                "frames_rendered": frames_rendered}
        json.dump(summ, open(os.path.join(args.out, "summary.json"), "w"), indent=1)
        print("[track3d] summary", json.dumps(summ), flush=True)
        if cam is not None and frames_rendered:
            from PIL import Image

            files = sorted(os.listdir(os.path.join(args.out, "chase")))
            ims = [Image.open(os.path.join(args.out, "chase", p)).convert("RGB").resize((640, 360)) for p in files]
            ims[0].save(os.path.join(args.out, "chase.webp"), save_all=True, append_images=ims[1:],
                        duration=int(1000 * args.chase_every / args.fps), loop=0, quality=70)


if __name__ == "__main__":
    main()
