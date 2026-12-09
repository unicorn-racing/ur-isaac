"""Find a camera pose on the detection box: RTX stills from many candidate heights and pitches at once.

The car (with ``detection_box``) stands on a duct track in a world; one Isaac Lab camera per candidate is attached to the
chassis at (x, 0, z) in the ROS base frame (rear-axle centre), pitched down by p degrees, with the car camera's
intrinsics. Writes <out>/cam_z<z>_p<p>.png, a contact sheet <out>/sheet.png and <out>/candidates.json (pixel rows of the
front wheels' projections and of the horizon, so the pick can be checked by numbers too).

    python scripts/camera_mount_search.py --out <dir> --world room_i104 --track i104_alu_v1 \
        [--x 0.065] [--z 0.12,0.18,0.24] [--pitch 0,10,20,30] [--start x,y,yaw]
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import math
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from isaaclab.app import add_launcher_args, launch_simulation  # noqa: E402

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--out", required=True)
parser.add_argument("--world", default="room_i104")
parser.add_argument("--track", default="i104_alu_v1")
parser.add_argument("--start", default="", help="car pose x,y,yaw in the hall frame (default: the layout's start)")
parser.add_argument("--x", type=float, default=0.065, help="camera x in the ROS base frame (box front face at +0.06)")
parser.add_argument("--z", default="0.12,0.18,0.24")
parser.add_argument("--pitch", default="0,10,20,30")
parser.add_argument("--size", default="640x480")
add_launcher_args(parser)
args = parser.parse_args()
args.enable_cameras = True


def main() -> None:
    import isaaclab.sim as sim_utils
    from isaaclab_physx.physics import PhysxCfg

    W, H = (int(v) for v in args.size.lower().split("x"))
    os.makedirs(args.out, exist_ok=True)
    zs = [float(v) for v in args.z.split(",")]
    ps = [float(v) for v in args.pitch.split(",")]
    sim_cfg = sim_utils.SimulationCfg(dt=0.005, device=args.device, physics=PhysxCfg())
    with launch_simulation(sim_cfg, args):
        # everything that imports pxr only after the app is up
        import numpy as np
        import torch
        from isaaclab.sensors import Camera
        from PIL import Image, ImageDraw

        from unicorn_sim.sim.racing_sim import RacingSim, RacingSimCfg
        from unicorn_sim.vehicles import UNICORN_5 as car
        from unicorn_sim.worlds.duct.layout import load_layout
        from unicorn_sim.worlds.duct.spawn import spawn_duct_track
        from unicorn_sim.worlds.hall.hall_world import set_exposure, spawn_hall
        from unicorn_sim.worlds.hall.ros2_options import HALL_PRIM, WORLD_EXPOSURE, WORLDS

        lay = load_layout(args.track)
        start = tuple(float(v) for v in args.start.split(",")) if args.start else tuple(lay.start_pose())
        sim = sim_utils.SimulationContext(sim_cfg)
        rs = RacingSim(RacingSimCfg(map_yaml="", start_pose=start, sensors=(), detection_box=True,
                                    raycast_extra_targets=(HALL_PRIM + "/visual",)), sim)
        spawn_hall(WORLDS[args.world], prim_path=HALL_PRIM, disable_ground=False)
        floor = sim_utils.get_current_stage().GetPrimAtPath(HALL_PRIM + "/collision/floor_col")
        if floor.IsValid():
            floor.SetActive(False)
        set_exposure(WORLD_EXPOSURE.get(args.world, 0.0))
        spawn_duct_track(lay, look="alu")
        cams = {}
        for z in zs:
            for p in ps:
                c = car.make_camera("/World/envs/env_0/Robot", width=W, height=H, mount=(args.x, 0.0, z), pitch_deg=p)
                c = dataclasses.replace(c, prim_path=f"/World/envs/env_0/Robot/base_link/cand_z{int(round(z * 100)):02d}_p{int(p):02d}",
                                        update_period=0.0)
                cams[(z, p)] = Camera(c)
        import isaaclab.sim as _su
        from isaaclab.sensors import CameraCfg

        def look_quat(eye, tgt):
            """(x, y, z, w) of a 'world'-convention camera (looks along +x, z up) at eye looking at tgt."""
            dx, dy, dz = (t - e for t, e in zip(tgt, eye))
            yaw = math.atan2(dy, dx)
            pit = math.atan2(-dz, math.hypot(dx, dy))                      # nose down positive (about +y)
            cy_, sy_, cp, sp = math.cos(yaw / 2), math.sin(yaw / 2), math.cos(pit / 2), math.sin(pit / 2)
            return (-sy_ * sp, cy_ * sp, sy_ * cp, cy_ * cp)               # Rz(yaw) * Ry(pit)

        attached = []
        box_c = car.DETECTION_BOX_CENTER
        for k, eye in enumerate(((-0.75, 0.55, 0.55), (0.10, 0.75, 0.20), (0.85, 0.45, 0.40))):
            tgt = (0.1, 0.0, box_c[2] - 0.05)
            cfg_k = CameraCfg(prim_path=f"/World/envs/env_0/Robot/base_link/outside_cam_{k}", update_period=0.0, height=H, width=W,
                              data_types=["rgb"], spawn=_su.PinholeCameraCfg(focal_length=14.0, horizontal_aperture=20.955,
                                                                            clipping_range=(0.02, 100.0)),
                              offset=CameraCfg.OffsetCfg(pos=car._usd(eye), rot=look_quat(eye, tgt), convention="world"))
            attached.append(Camera(cfg_k))
        chase = Camera(CameraCfg(prim_path="/World/ChaseCam", update_period=0.0, height=H, width=W, data_types=["rgb"],
                                 spawn=_su.PinholeCameraCfg(focal_length=18.0, horizontal_aperture=20.955, clipping_range=(0.02, 100.0))))
        sim.reset()
        rs.start()
        rs.set_command(0.0, 0.0)
        for _ in range(200):
            rs.step(render=True)
        fx, fy, cx, cy = car.camera_intrinsics(W, H)
        r = car.WHEEL_RADIUS
        out = []
        tiles = []
        for (z, p), cam in cams.items():
            cam.update(rs.dt, force_recompute=True)
            img = cam.data.output["rgb"][0, ..., :3]
            img = (img.torch if hasattr(img, "torch") else torch.as_tensor(img)).cpu().numpy().astype(np.uint8)
            name = f"cam_z{int(round(z * 100)):02d}_p{int(p):02d}"
            Image.fromarray(img).save(os.path.join(args.out, name + ".png"))
            # pinhole projection of the front wheels (contact point, centre, top) and the horizon, ROS base frame
            pr = math.radians(p)

            def proj(X, Y, Z):
                dx, dy, dz = X - args.x, Y, Z - z
                xc = dx * math.cos(pr) - dz * math.sin(pr)        # forward along the optical axis
                zc = dx * math.sin(pr) + dz * math.cos(pr)        # up
                if xc <= 0:
                    return None
                return (round(cx - fx * dy / xc, 1), round(cy - fy * zc / xc, 1))

            wheels = {f"{side}_{part}": proj(car.FRONT_AXLE_X - car.REAR_AXLE_X, s * car.TRACK_WIDTH / 2, zz)
                      for side, s in (("left", 1), ("right", -1)) for part, zz in (("contact", -r), ("centre", 0.0), ("top", r))}
            horizon_row = round(cy - fy * math.tan(pr), 1)
            lookahead = (z + r) / math.tan(pr + math.atan((H - cy) / fy)) if pr + math.atan((H - cy) / fy) > 0 else None
            out.append({"name": name, "z": z, "pitch_deg": p, "wheels_px": wheels, "horizon_row": horizon_row,
                        "nearest_visible_ground_m_ahead_of_camera": round(lookahead, 3) if lookahead else None})
            t = Image.fromarray(img).resize((W // 2, H // 2))
            ImageDraw.Draw(t).text((6, 4), f"z={z:.2f} m  pitch={p:.0f} deg", fill=(255, 255, 0))
            tiles.append(t)
        # the car with the box and the chosen camera from outside: rear-left and side views
        rp = rs.robot.data.root_link_pos_w
        rp = (rp.torch if hasattr(rp, "torch") else torch.as_tensor(rp))[0].cpu().numpy()
        print(f"[camera_mount_search] start {start}, car root at {rp.round(3).tolist()}", flush=True)
        sx, sy, syaw = float(rp[0]), float(rp[1]), start[2]
        cyw, syw = math.cos(syaw), math.sin(syaw)
        views = [((sx + fwd * cyw - left * syw, sy + fwd * syw + left * cyw, up), (sx - 0.05 * cyw, sy - 0.05 * syw, 0.12))
                 for fwd, left, up in ((-1.0, 0.45, 0.6), (0.05, 0.6, 0.2), (0.9, 0.35, 0.45))]
        views += [((sx, sy - 0.01, 4.0), (sx, sy, 0.0)), ((0.0, -0.01, 4.0), (0.0, 0.0, 0.0))]
        for k, (eye, tgt) in enumerate(views):
            chase.set_world_poses_from_view(torch.tensor([eye], device=rs.device, dtype=torch.float32),
                                            torch.tensor([tgt], device=rs.device, dtype=torch.float32))
            for _ in range(20):
                sim.render()
            chase.update(rs.dt, force_recompute=True)
            img = chase.data.output["rgb"][0, ..., :3]
            img = (img.torch if hasattr(img, "torch") else torch.as_tensor(img)).cpu().numpy().astype(np.uint8)
            Image.fromarray(img).save(os.path.join(args.out, f"car_view_{k}.png"))
        for k, cam in enumerate(attached):
            cam.update(rs.dt, force_recompute=True)
            img = cam.data.output["rgb"][0, ..., :3]
            img = (img.torch if hasattr(img, "torch") else torch.as_tensor(img)).cpu().numpy().astype(np.uint8)
            Image.fromarray(img).save(os.path.join(args.out, f"car_attached_view_{k}.png"))
        cols = len(ps)
        rows = math.ceil(len(tiles) / cols)
        sheet = Image.new("RGB", (cols * W // 2, rows * H // 2))
        for k, t in enumerate(tiles):
            sheet.paste(t, ((k % cols) * W // 2, (k // cols) * H // 2))
        sheet.save(os.path.join(args.out, "sheet.png"))
        json.dump({"world": args.world, "track": args.track, "start": start, "x": args.x, "intrinsics": [fx, fy, cx, cy],
                   "candidates": out}, open(os.path.join(args.out, "candidates.json"), "w"), indent=1)
        print(f"[camera_mount_search] {len(out)} candidates -> {args.out}", flush=True)
        sys.stdout.flush()
        os._exit(0)


if __name__ == "__main__":
    main()
