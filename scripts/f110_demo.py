"""Drive laps with the f1tenth-gym-style environment and measure its speed.

A pure-pursuit controller follows the raceline stored next to the map
(``global_waypoints.json``, the stack's format). The loop is the usual f1tenth_gym loop:

    obs, step_reward, done, info = env.reset(poses)
    while not done:
        obs, step_reward, done, info = env.step(actions)   # actions: [[steer, speed], ...]

Examples
    python scripts/f110_demo.py --map <stack>/stack_master/maps/f/f.yaml --seconds 60
    python scripts/f110_demo.py --map <...>/f.yaml --num_agents 64 --device cuda:0 --seconds 20
    python scripts/f110_demo.py --map <...>/f.yaml --viz kit            # watch it
    python scripts/f110_demo.py --map <...>/f.yaml --steer-zero-std-deg 0.4   # steering zero per episode, as the real car
    python scripts/f110_demo.py --map <...>/f.yaml --scan-like-real           # 2D lidar like the real car's Hokuyo
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from isaaclab.app import add_launcher_args, launch_simulation

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--map", required=True)
parser.add_argument("--num_agents", type=int, default=1)
parser.add_argument("--timestep", type=float, default=0.01)
parser.add_argument("--seconds", type=float, default=60.0, help="simulated time to run")
parser.add_argument("--speed-scale", type=float, default=0.6, help="fraction of the raceline speed profile")
parser.add_argument("--lookahead", default="0.8,0.30", help="pure pursuit lookahead: base [m], gain [s]")
parser.add_argument("--sensors", default="scan")
parser.add_argument("--walls", default="pixel", choices=["pixel", "smooth"],
                    help="wall geometry: pixel = the occupied map cells extruded (default), smooth = along the "
                         "smoothed boundary of the free space (RacingSimCfg.wall_shape)")
parser.add_argument("--lidar-ground", default="tiles", choices=["tiles", "plane"],
                    help="floor the lidars intersect: tiles = exact ray-caster mesh (default since 2026-11-15), plane = "
                         "Isaac Lab's 2e6 m plane as before (float32 floor hits up to 0.25 m short; RacingSimCfg.lidar_ground)")
parser.add_argument("--dynamics", default="physx", choices=["physx", "single_track"])
parser.add_argument("--suspension", default="stock", choices=["stock", "real"],
                    help="physx: suspension model (RacingSimCfg.suspension): stock = the USD as authored (default), "
                         "real = spring, damper and anti-roll bars with the same rest pose, rolling and pitching like the real car")
parser.add_argument("--vehicle-params", default="", help="single_track: parameter yaml (default sysid/out/vehicle_params.yaml)")
parser.add_argument("--tire", "--surface", dest="tire", default="normal",
                    help="single_track: tire set. normal (best grip), slick (slippery) or taped (paper tape, most slippery)")
parser.add_argument("--conversion", default="car", help="single_track: car (the car's vesc.yaml gains), identified, or 'a,b,c'")
parser.add_argument("--steer-zero-std-deg", type=float, default=0.0,
                    help="std of a steering zero offset drawn per car at every reset and held for the episode "
                         "[deg of wheel angle]; the real car's zero moves by 0.4 from run to run. 0 = off")
parser.add_argument("--steer-zero-mean-deg", type=float, default=0.0,
                    help="mean of that offset [deg], positive = left, on top of what --dynamics/--conversion do")
parser.add_argument("--seed", type=int, default=0, help="seed of the simulator's random draws (scan noise, steering zero)")
parser.add_argument("--scan-like-real", nargs="?", const="v2", default=None, choices=["v1", "v2"],
                    help="2D lidar like the real car's Hokuyo (racing_sim.REAL_HOKUYO); the --scan-* options override single "
                         "values. v2 (the default without a value, since 2026-11-16) = the fitted floor-return model, "
                         "v1 = the 2026-11-14 model bit for bit")
parser.add_argument("--scan-noise", type=float, default=None, help="range noise std of the 2D lidar [m] (default 0)")
parser.add_argument("--scan-from-laser", dest="scan_from_laser", action="store_true", default=None,
                    help="measure the ranges from the laser (the default since 2026-11-15)")
parser.add_argument("--scan-from-body", dest="scan_from_laser", action="store_false", default=None,
                    help="measure the ranges from the chassis origin as before 2026-11-15, to reproduce older results")
parser.add_argument("--scan-max-range", type=float, default=None, help="largest range of the 2D lidar [m] (default 20)")
parser.add_argument("--scan-dropout", type=float, default=None, help="probability that a return is lost (default 0)")
parser.add_argument("--scan-tilt-deg", default=None, help="pitch,roll [deg] of the scan plane: tilts the rays (default 0,0)")
parser.add_argument("--scan-floor-tilt-deg", default=None, help="pitch,roll [deg] of the floor-return model (default 0,0 = off)")
parser.add_argument("--scan-sweep", action="store_true",
                    help="per-beam timing like the real Hokuyo (RacingSimCfg.scan_sweep): each beam from the laser pose at its own "
                         "instant, 18.75 ms per scan, the last beam --scan-sweep-lag before the step (off = all beams at once, as before)")
parser.add_argument("--scan-sweep-lag", type=float, default=0.0,
                    help="--scan-sweep: time from the last beam to the step that returns the scan [s] (default 0)")
parser.add_argument("--out", default="", help="write a json summary here")
parser.add_argument("--trace", type=float, nargs=2, default=None, help="print the ego state every 0.1 s between two times [s]")
add_launcher_args(parser)
args = parser.parse_args()
SENSORS = tuple(s for s in args.sensors.split(",") if s)
if "camera" in SENSORS:
    args.enable_cameras = True
if not any(a == "--device" or a.startswith("--device=") for a in sys.argv[1:]):
    args.device = "cpu" if args.num_agents <= 8 else "cuda:0"

import numpy as np  # noqa: E402

import isaaclab.sim as sim_utils  # noqa: E402
from isaaclab_physx.physics import PhysxCfg  # noqa: E402

from ur_isaac.sim.f110_env import F110IsaacEnv  # noqa: E402

WHEELBASE = 0.344


def load_raceline(map_yaml: str) -> np.ndarray:
    """Raceline as rows of ``[x, y, psi, vx]``."""
    with open(os.path.join(os.path.dirname(os.path.abspath(map_yaml)), "global_waypoints.json")) as f:
        data = json.load(f)
    for key in ("global_traj_wpnts_iqp", "global_traj_wpnts_sp", "centerline_waypoints"):
        pts = data.get(key, {}).get("wpnts", [])
        if pts:
            return np.array([[p["x_m"], p["y_m"], p["psi_rad"], p.get("vx_mps", 2.0)] for p in pts], dtype=np.float64)
    raise RuntimeError("no waypoints found")


def pure_pursuit(
    obs: dict, line: np.ndarray, seg: np.ndarray, base: float, gain: float, scale: float, last: np.ndarray
) -> np.ndarray:
    """Batch pure pursuit; returns actions ``[[steer, speed], ...]``.

    ``last`` holds each car's raceline index and is updated in place. The nearest point is searched
    only in a window around it, so a neighbouring part of the track is never picked by mistake.
    """
    x, y, th, v = obs["poses_x"], obs["poses_y"], obs["poses_theta"], obs["linear_vels_x"]
    window = np.arange(-5, 40)
    cand = (last[:, None] + window[None, :]) % len(line)                      # (N, W)
    d2 = (x[:, None] - line[cand, 0]) ** 2 + (y[:, None] - line[cand, 1]) ** 2
    i0 = cand[np.arange(len(x)), d2.argmin(axis=1)]
    last[:] = i0
    look = base + gain * np.abs(v)
    ahead = np.maximum(1, np.round(look / seg).astype(int))
    it = (i0 + ahead) % len(line)
    dx, dy = line[it, 0] - x, line[it, 1] - y
    lx = np.cos(th) * dx + np.sin(th) * dy
    ly = -np.sin(th) * dx + np.cos(th) * dy
    dist2 = np.maximum(lx * lx + ly * ly, 1e-6)
    steer = np.arctan(2.0 * WHEELBASE * ly / dist2)
    speed = scale * line[i0, 3]
    return np.stack([steer, speed], axis=1).astype(np.float32)


def main() -> None:
    sim_cfg = sim_utils.SimulationCfg(dt=0.005, device=args.device, physics=PhysxCfg())
    line = load_raceline(args.map)
    seg = float(np.mean(np.hypot(np.diff(line[:, 0]), np.diff(line[:, 1]))))
    base, gain = (float(v) for v in args.lookahead.split(","))
    with launch_simulation(sim_cfg, args):
        sim = sim_utils.SimulationContext(sim_cfg)
        extra = {"suspension": args.suspension} if args.suspension != "stock" else {}
        if args.dynamics == "single_track":
            import yaml

            from ur_isaac.sim.single_track import DEFAULT_PARAMS_FILE

            with open(args.vehicle_params or DEFAULT_PARAMS_FILE) as f:
                params = yaml.safe_load(f)
            params["_tire"] = args.tire
            params["_conversion"] = args.conversion
            extra["single_track_params"] = params
        from ur_isaac.sim.racing_sim import scan_options
        from ur_isaac.vehicles import UNICORN_5

        def pair(text):
            return None if text is None else tuple(float(v) for v in text.split(","))

        level = UNICORN_5.WHEEL_RADIUS + UNICORN_5.LASER_MOUNT[2] if args.dynamics == "single_track" else None
        extra.update(scan_options(
            args.scan_like_real, laser_height=level, scan_noise_std=args.scan_noise, scan_from_laser=args.scan_from_laser,
            scan_max_range=args.scan_max_range, scan_dropout=args.scan_dropout, scan_tilt_deg=pair(args.scan_tilt_deg),
            scan_floor_tilt_deg=pair(args.scan_floor_tilt_deg),
            scan_sweep=True if args.scan_sweep else None, scan_sweep_lag=args.scan_sweep_lag if args.scan_sweep else None,
        ))
        env = F110IsaacEnv(sim, args.map, num_agents=args.num_agents, timestep=args.timestep,
                           sensors=SENSORS, dynamics=args.dynamics, seed=args.seed, wall_shape=args.walls,
                           lidar_ground=args.lidar_ground,
                           steer_zero_std_deg=args.steer_zero_std_deg, steer_zero_mean_deg=args.steer_zero_mean_deg,
                           **extra)
        sim.set_camera_view(eye=(line[0, 0] - 4.0, line[0, 1] - 4.0, 4.0), target=(line[0, 0], line[0, 1], 0.0))
        sim.reset()
        # spread the cars along the raceline
        idx = (np.arange(args.num_agents) * (len(line) // max(args.num_agents, 1))) % len(line)
        poses = line[idx, :3]
        obs, _, done, info = env.reset(poses)
        steer_zero = [round(float(v), 4) for v in info["steer_zero_offset_deg"]]
        if args.steer_zero_std_deg > 0.0 or args.steer_zero_mean_deg != 0.0:
            print(f"[f110] steering zero offsets [deg, + = left]: {steer_zero[:8]}{' ...' if len(steer_zero) > 8 else ''}", flush=True)
        last = idx.copy()
        steps = int(round(args.seconds / env.timestep))
        t_env = 0.0
        laps_done = np.zeros(args.num_agents)
        collided_at = np.full(args.num_agents, np.nan)
        v_max = 0.0
        wall0 = time.perf_counter()
        for k in range(steps):
            action = pure_pursuit(obs, line, seg, base, gain, args.speed_scale, last)
            a = time.perf_counter()
            obs, _, done, _ = env.step(action)
            t_env += time.perf_counter() - a
            v_max = max(v_max, float(np.abs(obs["linear_vels_x"]).max()))
            if args.trace and args.trace[0] <= env.current_time <= args.trace[1] and k % 10 == 0:
                print(f"[trace] t={env.current_time:6.2f} pose=({obs['poses_x'][0]:6.2f},{obs['poses_y'][0]:6.2f},{obs['poses_theta'][0]:5.2f}) "
                      f"v=({obs['linear_vels_x'][0]:5.2f},{obs['linear_vels_y'][0]:5.2f}) wz={obs['ang_vels_z'][0]:5.2f} "
                      f"cmd steer={action[0, 0]:6.3f} speed={action[0, 1]:5.2f} joint steer={float(env.sim.steer_angle()[0]):6.3f} "
                      f"wheel_v={float(env.sim.wheel_speed()[0]):5.2f} idx={int(last[0])}", flush=True)
            newly = (obs["collisions"] > 0) & np.isnan(collided_at)
            collided_at[newly] = env.current_time
            if k % int(round(5.0 / env.timestep)) == 0:
                print(f"[f110] t={env.current_time:6.2f} ego pose=({obs['poses_x'][0]:6.2f},{obs['poses_y'][0]:6.2f},{obs['poses_theta'][0]:5.2f}) "
                      f"v={obs['linear_vels_x'][0]:5.2f} laps={obs['lap_counts'].astype(int).tolist()[:8]} "
                      f"collisions={int((obs['collisions'] > 0).sum())}/{args.num_agents}", flush=True)
            if not sim.is_running():
                break
        wall = time.perf_counter() - wall0
        n = k + 1
        scan = obs["scans"]
        summary = {
            "num_agents": args.num_agents, "device": args.device, "dynamics": args.dynamics, "sensors": list(SENSORS),
            "walls": args.walls, "lidar_ground": args.lidar_ground, "suspension": args.suspension,
            "tire": args.tire if args.dynamics == "single_track" else None,
            "conversion": args.conversion if args.dynamics == "single_track" else None,
            "seed": args.seed, "steer_zero_std_deg": args.steer_zero_std_deg, "steer_zero_mean_deg": args.steer_zero_mean_deg,
            "steer_zero_offset_deg": steer_zero,
            "env_timestep": env.timestep, "physics_dt": env.physics_dt, "env_steps": n, "sim_seconds": n * env.timestep,
            "env_step_ms": 1e3 * t_env / n, "env_steps_per_s": n / t_env,
            "agent_steps_per_s": n * args.num_agents / t_env,
            "real_time_factor": n * env.timestep / t_env, "wall_seconds_total": wall,
            "laps": obs["lap_counts"].astype(int).tolist(), "lap_times": [round(float(v), 2) for v in obs["lap_times"]],
            "collided": int((obs["collisions"] > 0).sum()), "first_collision_time": [None if np.isnan(v) else round(float(v), 2) for v in collided_at],
            "v_max": v_max, "scan_shape": list(scan.shape),
        }
        print("[f110] " + json.dumps(summary), flush=True)
        if args.out:
            with open(args.out, "w") as f:
                json.dump(summary, f, indent=1)
        sys.stdout.flush()
        os._exit(0)


if __name__ == "__main__":
    main()
