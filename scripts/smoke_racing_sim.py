"""Smoke test of the racing simulation without ROS.

Spawns UNICORN_5 on a map, drives it with a constant command and prints the state and the
statistics of every sensor, plus the time each part takes.

    python scripts/smoke_racing_sim.py --map <map.yaml> --start 0.5,1.25,-0.7 --seconds 4
"""
from __future__ import annotations

import argparse
import os
import sys
import time

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from isaaclab.app import add_launcher_args, launch_simulation

parser = argparse.ArgumentParser()
parser.add_argument("--map", default="", help="map yaml; empty = flat ground without a track")
parser.add_argument("--start", default="0,0,0")
parser.add_argument("--seconds", type=float, default=4.0)
parser.add_argument("--speed", type=float, default=2.0)
parser.add_argument("--steer", type=float, default=0.0)
parser.add_argument("--sensors", default="scan,mid360,camera,imu")
parser.add_argument("--dynamics", default="physx")
parser.add_argument("--num_envs", type=int, default=1)
parser.add_argument("--dt", type=float, default=0.005)
parser.add_argument("--save-image", default="")
parser.add_argument("--no-ackermann", dest="ackermann", action="store_false",
                    help="same steering angle and wheel speed on every wheel (the Isaac Lab 2.x environment's way)")
parser.add_argument("--pos-iters", type=int, default=None, help="PhysX position iterations of the car")
parser.add_argument("--vel-iters", type=int, default=None)
parser.add_argument("--steer-stiffness", type=float, default=None)
parser.add_argument("--wheel-actuator", default="dc_motor")
parser.add_argument("--steer-armature", type=float, default=None)
parser.add_argument("--wheel-effort-limit", default=None,
                    help="DC-motor torque limit per wheel [N*m]; 'none' leaves the model limit unset (the 2.x behaviour)")
parser.add_argument("--wheel-armature", type=float, default=None)
parser.add_argument("--ext-forces-every-iter", type=int, default=None, help="PhysX TGS option (Isaac Lab 2.x default 0, 3.0 default 1)")
parser.add_argument("--backend", default="physx", choices=["physx", "newton_mjwarp", "newton_kamino"],
                    help="physics backend (the Newton ones are experimental for this car)")
parser.add_argument("--substeps", type=int, default=1, help="Newton solver substeps per physics step")
parser.add_argument("--camera-every", type=int, default=8, help="read the camera every N physics steps")
add_launcher_args(parser)
args = parser.parse_args()
sensors = tuple(s for s in args.sensors.split(",") if s)
if "camera" in sensors:
    args.enable_cameras = True

import numpy as np  # noqa: E402
import torch  # noqa: E402

import isaaclab.sim as sim_utils  # noqa: E402
from isaaclab_physx.physics import PhysxCfg  # noqa: E402

from ur_isaac.sim.racing_sim import RacingSim, RacingSimCfg  # noqa: E402


def main() -> None:
    if args.backend == "physx":
        physics = PhysxCfg()
        if args.ext_forces_every_iter is not None:
            physics.enable_external_forces_every_iteration = bool(args.ext_forces_every_iter)
    elif args.backend == "newton_mjwarp":
        from isaaclab_newton.physics import MJWarpSolverCfg, NewtonCfg

        physics = NewtonCfg(solver_cfg=MJWarpSolverCfg(), num_substeps=args.substeps)
    else:
        from isaaclab_newton.physics import KaminoPADMMCfg, KaminoPADMMSolverCfg, NewtonCfg

        physics = NewtonCfg(
            solver_cfg=KaminoPADMMSolverCfg(integrator="euler", use_fk_solver=True, sparse_jacobian=True,
                                            dynamics_solver_cfg=KaminoPADMMCfg(rho_0=0.1)),
            num_substeps=args.substeps,
        )
    sim_cfg = sim_utils.SimulationCfg(dt=args.dt, device=args.device or "cuda:0", physics=physics)
    with launch_simulation(sim_cfg, args):
        sim = sim_utils.SimulationContext(sim_cfg)
        start = tuple(float(v) for v in args.start.split(","))
        over = {}
        if args.pos_iters is not None:
            over["solver_position_iterations"] = args.pos_iters
        if args.vel_iters is not None:
            over["solver_velocity_iterations"] = args.vel_iters
        if args.steer_stiffness is not None:
            over["steering_stiffness"] = args.steer_stiffness
        if args.steer_armature is not None:
            over["steering_armature"] = args.steer_armature
        if args.wheel_armature is not None:
            over["wheel_armature"] = args.wheel_armature
        if args.backend != "physx":
            over["passive_effort_limit"] = None
        if args.wheel_effort_limit is not None:
            over["wheel_effort_limit"] = None if args.wheel_effort_limit.lower() == "none" else float(args.wheel_effort_limit)
        rs = RacingSim(
            RacingSimCfg(map_yaml=args.map, start_pose=start, sensors=sensors, dynamics=args.dynamics,
                         num_envs=args.num_envs, use_ackermann_split=args.ackermann,
                         wheel_actuator=args.wheel_actuator, vehicle_cfg_overrides=over),
            sim,
        )
        sim.reset()
        rs.start()
        print(f"[smoke] joints: {list(rs.robot.joint_names)}")
        print(f"[smoke] bodies: {list(rs.robot.body_names)}")
        steps = int(round(args.seconds / rs.dt))
        t_step = t_scan = t_pts = t_img = 0.0
        n_scan = n_pts = n_img = 0
        for k in range(steps):
            v = args.speed if k * rs.dt > 0.5 else 0.0
            rs.set_command(v, args.steer)
            # Reading the camera renders on demand; no explicit render call is needed.
            need_render = rs.has("camera") and (k % args.camera_every == args.camera_every - 1)
            a = time.perf_counter()
            rs.step()
            t_step += time.perf_counter() - a
            if rs.has("scan") and k % 5 == 4:
                a = time.perf_counter(); r = rs.scan().cpu().numpy(); t_scan += time.perf_counter() - a; n_scan += 1
            if rs.has("mid360") and k % 20 == 19:
                a = time.perf_counter(); pts = rs.points(); t_pts += time.perf_counter() - a; n_pts += 1
            if need_render:
                a = time.perf_counter(); img = rs.image(); t_img += time.perf_counter() - a; n_img += 1
            if k % 100 == 99 or k == steps - 1:
                x, y, yaw = (float(t[0]) for t in rs.pose())
                vx, vy, wz = (float(t[0]) for t in rs.twist())
                msg = f"[smoke] t={rs.time:5.2f} pose=({x:6.3f},{y:6.3f},{yaw:6.3f}) v=({vx:5.2f},{vy:5.2f}) wz={wz:5.2f} wheel_v={float(rs.wheel_speed()[0]):5.2f} steer={float(rs.steer_angle()[0]):5.3f}"
                if rs.has("imu"):
                    g, acc = rs.imu()
                    msg += f" gyro_z={float(g[0,2]):5.2f} acc=({float(acc[0,0]):5.2f},{float(acc[0,1]):5.2f},{float(acc[0,2]):5.2f})"
                print(msg, flush=True)
        if rs.has("scan") and np.isfinite(r[0]).any():
            fin = np.isfinite(r[0])
            print(f"[smoke] scan: beams={r.shape[1]} finite={int(fin.sum())} min={r[0][fin].min():.3f} max={r[0][fin].max():.3f} "
                  f"front={r[0][r.shape[1]//2]:.3f} left={r[0][-181]:.3f} right={r[0][180]:.3f}")
        if rs.has("mid360"):
            d = np.linalg.norm(pts, axis=1)
            print(f"[smoke] mid360: points={len(pts)} range=[{d.min():.2f},{d.max():.2f}] z=[{pts[:,2].min():.2f},{pts[:,2].max():.2f}]")
        if rs.has("camera"):
            print(f"[smoke] camera: shape={img.shape} dtype={img.dtype} mean={img.mean():.1f} std={img.std():.1f}")
            if args.save_image:
                from PIL import Image
                Image.fromarray(img).save(args.save_image)
                print(f"[smoke] saved {args.save_image}")
        sim_s = steps * rs.dt
        wall = t_step + t_scan + t_pts + t_img
        print(f"[smoke] timing: step {1e3*t_step/steps:.2f} ms/step ({steps/t_step:.0f} steps/s), scan {1e3*t_scan/max(1,n_scan):.2f} ms, "
              f"mid360 {1e3*t_pts/max(1,n_pts):.2f} ms, camera read {1e3*t_img/max(1,n_img):.2f} ms; "
              f"real-time factor {sim_s/wall:.2f}x for {args.num_envs} env(s)")


if __name__ == "__main__":
    main()
    os._exit(0)
