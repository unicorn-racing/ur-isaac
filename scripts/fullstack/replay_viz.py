"""Kinematic replay of a recorded full-stack run in Isaac (hall v2 + duct track): both lidars ray-cast at every pose, and
RTX chase-camera frames of the car on the ducts (2026-11-24, stream "fullstack-viz").

    OMNI_KIT_ACCEPT_EULA=YES PYTHONPATH=$PWD python scripts/fullstack/replay_viz.py --trace <run>/trace.csv \
        --t0 84.45 --t1 105.2 --out <scratch dir> [--frame-every 5] [--size 640x360] [--no-render]

No dynamics: at every trace row (truth, 20 Hz, ROS base frame in F) the car is put at that pose at rest (the root height,
roll/pitch and joint angles of the car settled at the start; steering joints from the trace's cmd_steer, wheels turned
by the driven distance), one 5 ms physics step is made, then the 2D lidar (the car's scan options, ``--scan-like-real v3``
values, but all beams cast from the pose now: no per-beam sweep) and, every ``--mid-every`` rows, the Mid-360 are read.
Every ``--frame-every`` rows an RTX frame is rendered by a plain camera prim that follows the car (behind and above,
heading smoothed). The articulated car does not show in RTX cameras in a RacingSim scene, so a physics-free copy of the
car USD is drawn instead, each link put at the pose of the simulated link (as ``scripts/scene/drive_hall_demo.py``).

Outputs in --out: ``replay.npz`` (t, pose, scan ranges after the scan model, noiseless 2D hit points in F, laser origin,
Mid-360 points in F per Mid-360 row), ``frames/chase_XXXX.png``, ``overview.png`` (one high view of the whole track with
the car), ``replay.json``.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from isaaclab.app import add_launcher_args, launch_simulation  # noqa: E402

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--trace", required=True)
parser.add_argument("--t0", type=float, required=True)
parser.add_argument("--t1", type=float, required=True)
parser.add_argument("--out", required=True)
parser.add_argument("--track", default="hall_oval_v1")
parser.add_argument("--chassis", default="dw", help="RacingSimCfg.chassis (dw, light, carbon): the car that is drawn")
parser.add_argument("--frame-every", type=int, default=5, help="render every N trace rows (0 = no camera)")
parser.add_argument("--mid-every", type=int, default=2, help="Mid-360 every N trace rows (20 Hz trace -> 10 Hz)")
parser.add_argument("--size", default="640x360")
parser.add_argument("--settle-steps", type=int, default=200)
parser.add_argument("--chase", type=float, nargs=3, default=[1.45, 0.75, 2.0], metavar=("BACK", "UP", "AHEAD"))
parser.add_argument("--renders-per-frame", type=int, default=3)
add_launcher_args(parser)
args = parser.parse_args()
if args.frame_every > 0:
    args.enable_cameras = True
if not any(a == "--device" or a.startswith("--device=") for a in sys.argv[1:]):
    args.device = "cpu"


def main() -> None:
    import isaaclab.sim as sim_utils
    import numpy as np
    import torch
    from isaaclab_physx.physics import PhysxCfg

    from unicorn_sim.sim.racing_sim import RacingSim, RacingSimCfg, _torch, scan_options
    from unicorn_sim.worlds.duct.layout import load_layout
    from unicorn_sim.worlds.duct.spawn import DUCT_PRIM, spawn_duct_track
    from unicorn_sim.worlds.hall.hall_world import spawn_hall
    from unicorn_sim.worlds.hall.ros2_options import HALL_PRIM, WORLDS

    os.makedirs(os.path.join(args.out, "frames"), exist_ok=True)
    lay = load_layout(args.track)
    tr = np.genfromtxt(args.trace, delimiter=",", names=True)
    m = (tr["t"] >= args.t0) & (tr["t"] <= args.t1)
    T = tr["t"][m]
    X, Y, YAW = tr["x"][m], tr["y"][m], np.unwrap(tr["yaw"][m])
    STEER = tr["cmd_steer"][m]
    dist = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(X), np.diff(Y)))])
    # camera heading: the car's heading low-passed (tau 0.35 s), so the view does not jerk at every steering change
    cam_yaw = YAW.copy()
    a = 1.0 - math.exp(-np.median(np.diff(T)) / 0.35)
    for i in range(1, len(T)):
        cam_yaw[i] = cam_yaw[i - 1] + a * (YAW[i] - cam_yaw[i - 1])
    W, H = (int(v) for v in args.size.lower().split("x"))
    sopts = scan_options("v3")
    for k in ("scan_sweep", "scan_time_increment", "scan_sweep_lag"):
        sopts.pop(k, None)
    start = (float(X[0]), float(Y[0]), float(YAW[0]))
    sim_cfg = sim_utils.SimulationCfg(dt=0.005, device=args.device, physics=PhysxCfg())
    with launch_simulation(sim_cfg, args):
        sim = sim_utils.SimulationContext(sim_cfg)
        rs = RacingSim(RacingSimCfg(map_yaml="", start_pose=start, sensors=("scan", "mid360"), suspension="real", chassis=args.chassis,
                                    raycast_extra_targets=(HALL_PRIM + "/visual", DUCT_PRIM + "/visual"), seed=1, **sopts), sim)
        n_col = spawn_hall(WORLDS[lay.hall], prim_path=HALL_PRIM, disable_ground=False)
        stage = sim_utils.get_current_stage()
        floor = stage.GetPrimAtPath(HALL_PRIM + "/collision/floor_col")
        if floor.IsValid():
            floor.SetActive(False)
        duct_info = spawn_duct_track(lay)
        cam = None
        vis_links = {}
        if args.frame_every > 0:
            from isaaclab.sensors import Camera, CameraCfg
            from pxr import Usd, UsdGeom, UsdPhysics

            vis = stage.DefinePrim("/World/CarVis", "Xform")
            vis.GetReferences().AddReference(rs.car.USD_PATH)
            for p in list(Usd.PrimRange(vis)):
                if p.IsInstanceable():
                    p.SetInstanceable(False)
            for p in list(Usd.PrimRange(vis)):
                if p.IsA(UsdPhysics.Joint):
                    p.SetActive(False)
                    continue
                for api in (UsdPhysics.ArticulationRootAPI, UsdPhysics.RigidBodyAPI, UsdPhysics.CollisionAPI, UsdPhysics.MassAPI):
                    if p.HasAPI(api):
                        p.RemoveAPI(api)
                if p.HasAttribute("physics:collisionEnabled"):
                    p.GetAttribute("physics:collisionEnabled").Set(False)
            for p in vis.GetChildren():
                if p.IsA(UsdGeom.Xformable):
                    vis_links[p.GetName()] = UsdGeom.Xformable(p)
            cam = Camera(CameraCfg(prim_path="/World/ChaseCam", update_period=0.0, height=H, width=W, data_types=["rgb"],
                                   spawn=sim_utils.PinholeCameraCfg(focal_length=12.0, horizontal_aperture=20.955,
                                                                    clipping_range=(0.05, 100.0))))
        sim.reset()
        rs.start()
        rs.reset(start)
        rs.set_command(0.0, 0.0)
        for _ in range(args.settle_steps):
            rs.step(render=False)
        pos0 = _torch(rs.robot.data.root_link_pos_w)[0].clone()
        quat0 = _torch(rs.robot.data.root_link_quat_w)[0].clone()          # xyzw
        jp0 = _torch(rs.robot.data.joint_pos)[0].clone()
        names = list(rs.robot.joint_names)
        i_steer = [names.index(n) for n in rs.car.STEER_JOINTS]
        i_wheel = [names.index(n) for n in rs.car.WHEEL_JOINTS]
        z0 = float(pos0[2])
        qx, qy, qz, qw = (float(v) for v in quat0)
        yaw0 = math.atan2(2 * (qw * qz + qx * qy), 1 - 2 * (qy * qy + qz * qz))
        print(f"[replay] hall colliders {n_col}, settled root z {z0:.4f}, yaw0 {yaw0:.4f} vs {start[2]:.4f}, "
              f"{len(T)} poses {T[0]:.2f}-{T[-1]:.2f} s", flush=True)

        def qmul(a, b):    # xyzw
            ax, ay, az, aw = a
            bx, by, bz, bw = b
            return (aw * bx + ax * bw + ay * bz - az * by, aw * by - ax * bz + ay * bw + az * bx,
                    aw * bz + ax * by - ay * bx + az * bw, aw * bw - ax * bx - ay * by - az * bz)

        q_rp = qmul((0.0, 0.0, math.sin(-0.5 * yaw0), math.cos(-0.5 * yaw0)), (qx, qy, qz, qw))
        ox, oy, _ = rs.car.ROS_BASE_IN_USD_BASE
        ids = torch.arange(1, device=rs.device)
        n = len(T)
        scan = np.zeros((n, 1081), np.float32)
        hits = np.zeros((n, 1081, 3), np.float32)
        origin = np.zeros((n, 3), np.float32)
        base_err = np.zeros(n, np.float32)
        mid_rows, mid_pts, mid_org = [], [], []
        frames = []
        from PIL import Image
        from pxr import Gf, UsdGeom

        def put(i):
            c, s = math.cos(YAW[i]), math.sin(YAW[i])
            root = torch.zeros(1, 7, device=rs.device)
            root[0, 0] = float(X[i] - (c * ox - s * oy))
            root[0, 1] = float(Y[i] - (s * ox + c * oy))
            root[0, 2] = z0
            q = qmul((0.0, 0.0, math.sin(0.5 * YAW[i]), math.cos(0.5 * YAW[i])), q_rp)
            root[0, 3:7] = torch.tensor(q, device=rs.device)
            rs.robot.write_root_pose_to_sim_index(root_pose=root, env_ids=ids)
            rs.robot.write_root_velocity_to_sim_index(root_velocity=torch.zeros(1, 6, device=rs.device), env_ids=ids)
            jp = jp0.clone()
            for k in i_steer:
                jp[k] = float(STEER[i])
            for k in i_wheel:
                jp[k] = float(jp0[k]) + float(dist[i]) / rs.car.WHEEL_RADIUS
            rs.robot.write_joint_position_to_sim_index(position=jp.unsqueeze(0), env_ids=ids)
            rs.robot.write_joint_velocity_to_sim_index(velocity=torch.zeros_like(jp).unsqueeze(0), env_ids=ids)
            rs.set_command(0.0, float(STEER[i]))
            rs.step(render=False)

        def render(i, eye, tgt, path):
            bp = _torch(rs.robot.data.body_link_pose_w)[0].cpu().numpy().astype(np.float64)
            for bi, bn in enumerate(rs.robot.body_names):
                xf = vis_links.get(bn)
                if xf is None:
                    continue
                qx_, qy_, qz_, qw_ = bp[bi, 3:7]
                M = Gf.Matrix4d().SetRotate(Gf.Quatd(float(qw_), float(qx_), float(qy_), float(qz_)))
                M.SetTranslateOnly(Gf.Vec3d(*map(float, bp[bi, :3])))
                if not xf.GetOrderedXformOps() or xf.GetOrderedXformOps()[0].GetOpType() != UsdGeom.XformOp.TypeTransform:
                    xf.ClearXformOpOrder()
                    xf.AddTransformOp()
                xf.GetOrderedXformOps()[0].Set(M)
            cam.set_world_poses_from_view(torch.tensor([eye], device=rs.device, dtype=torch.float32),
                                          torch.tensor([tgt], device=rs.device, dtype=torch.float32))
            for _ in range(args.renders_per_frame):
                sim.render()
            cam.update(rs.dt, force_recompute=True)
            img = cam.data.output["rgb"]
            img = (img.torch if hasattr(img, "torch") else torch.as_tensor(img))[0, ..., :3].cpu().numpy()
            Image.fromarray(img.astype(np.uint8)).save(path)

        for i in range(n):
            put(i)
            scan[i] = rs.scan()[0].cpu().numpy()
            hits[i] = _torch(rs.scene["scan"].data.ray_hits_w)[0].cpu().numpy()
            origin[i] = rs.scan_origin()[0].cpu().numpy()
            x_, y_, _ = (float(v[0]) for v in rs.pose())
            base_err[i] = math.hypot(x_ - X[i], y_ - Y[i])
            if i % args.mid_every == 0:
                from isaaclab.utils.math import quat_apply

                d = rs.scene["mid360"].data
                pw = _torch(d.ray_hits_w)[0]
                o = _torch(d.pos_w)[0] + quat_apply(_torch(d.quat_w)[0:1], rs._mounts["mid360"][0].unsqueeze(0))[0]
                r = torch.linalg.norm(pw - o, dim=-1)
                lo, hi = rs.car.LIVOX_RANGE
                keep = torch.isfinite(r) & (r >= lo) & (r <= hi)
                mid_rows.append(i)
                mid_pts.append(pw[keep].cpu().numpy().astype(np.float32))
                mid_org.append(o.cpu().numpy())
            if cam is not None and i % args.frame_every == 0:
                b, u, f = args.chase
                ch, sh = math.cos(cam_yaw[i]), math.sin(cam_yaw[i])
                eye = [X[i] - b * ch, Y[i] - b * sh, u]
                tgt = [X[i] + f * ch, Y[i] + f * sh, 0.1]
                k = len(frames)
                render(i, eye, tgt, os.path.join(args.out, "frames", f"chase_{k:04d}.png"))
                frames.append({"k": k, "row": i, "t": float(T[i]), "x": float(X[i]), "y": float(Y[i]), "yaw": float(YAW[i])})
            if i % 50 == 0:
                print(f"[replay] {i}/{n} t {T[i]:.2f} pose err {base_err[i]:.4f} m, frames {len(frames)}", flush=True)
        if cam is not None:
            # one high overview of the whole track with the car at the last pose
            cl = lay.centerline_hall()
            cx, cy = cl[:, 0].mean(), cl[:, 1].mean()
            i = n - 1
            render(i, [cx - 5.5, cy - 5.5, 4.2], [cx, cy, 0.0], os.path.join(args.out, "overview.png"))
            render(i, [X[i] + 2.2 * math.cos(YAW[i] + 2.4), Y[i] + 2.2 * math.sin(YAW[i] + 2.4), 1.1],
                   [X[i] + 0.3 * math.cos(YAW[i]), Y[i] + 0.3 * math.sin(YAW[i]), 0.1], os.path.join(args.out, "side.png"))
        lens = np.array([len(p) for p in mid_pts])
        np.savez_compressed(os.path.join(args.out, "replay.npz"), t=T, pose=np.c_[X, Y, YAW], steer=STEER, scan=scan, hits=hits,
                            origin=origin, mid_rows=np.array(mid_rows), mid_len=lens, mid_pts=np.concatenate(mid_pts),
                            mid_origin=np.array(mid_org), frame_rows=np.array([f["row"] for f in frames], int))
        info = {"trace": os.path.abspath(args.trace), "t0": args.t0, "t1": args.t1, "poses": n, "frames": len(frames),
                "mid_frames": len(mid_rows), "mid_points_median": int(np.median(lens)), "size": [W, H],
                "scan_options": {k: (list(v) if isinstance(v, tuple) else v) for k, v in sopts.items()},
                "scan_sweep": "off (all beams from the pose now)", "settled_root_z": z0,
                "base_pose_err_m": {"median": float(np.median(base_err)), "max": float(base_err.max())},
                "duct": duct_info, "chase": args.chase, "frames_meta": frames}
        json.dump(info, open(os.path.join(args.out, "replay.json"), "w"), indent=1, default=str)
        print(f"[replay] done: {n} poses, {len(frames)} frames, mid median {int(np.median(lens))} pts, "
              f"base pose err median {np.median(base_err):.4f} max {base_err.max():.4f} m", flush=True)
        sys.stdout.flush()
        os._exit(0)


if __name__ == "__main__":
    main()
