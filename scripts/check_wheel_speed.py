"""Wheel-speed check of the O3 car: accelerate, brake hard, and log every physics step

- the true chassis speed,
- RacingSim.wheel_speed() (what /vesc/odom publishes: mean rear wheel joint velocity x radius),
- the drivetrain model's motor speed (TireForces.vw, the speed the VESC would report on the car),
- the commanded speed.

Physics only (no sensors, flat ground, no rendering).

    python scripts/check_wheel_speed.py --out <dir> [--o3 F] [--suspension real] [--v-top 5.0 --v-brake 2.5]
"""
from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from isaaclab.app import add_launcher_args, launch_simulation

parser = argparse.ArgumentParser()
parser.add_argument("--out", required=True)
parser.add_argument("--o3", default="F")
parser.add_argument("--suspension", default="real")
parser.add_argument("--wheel-speed", default="", help="RacingSimCfg.wheel_speed_source (if the build has it)")
parser.add_argument("--v-top", type=float, default=5.0)
parser.add_argument("--v-brake", type=float, default=2.5)
parser.add_argument("--dt", type=float, default=0.005)
add_launcher_args(parser)
args = parser.parse_args()

import numpy as np  # noqa: E402
import torch  # noqa: E402

import isaaclab.sim as sim_utils  # noqa: E402
from isaaclab_physx.physics import PhysxCfg  # noqa: E402

from unicorn_sim.o3_presets import cfg_kwargs as o3_kwargs  # noqa: E402
from unicorn_sim.sim.racing_sim import RacingSim, RacingSimCfg  # noqa: E402


def main() -> None:
    os.makedirs(args.out, exist_ok=True)
    sim_cfg = sim_utils.SimulationCfg(dt=args.dt, device=args.device, physics=PhysxCfg())
    with launch_simulation(sim_cfg, args):
        sim = sim_utils.SimulationContext(sim_cfg)
        extra = {"wheel_speed_source": args.wheel_speed} if args.wheel_speed else {}
        rs = RacingSim(RacingSimCfg(map_yaml="", start_pose=(0.0, 0.0, 0.0), sensors=(), dynamics="physx",
                                    suspension=args.suspension, **(o3_kwargs(args.o3) if args.o3 else {}), **extra), sim)
        sim.reset()
        rs.start()
        # speed profile [s]: settle, ramp to v_top, hold, step down to v_brake (the stack's hard braking), hold, step up
        prof = [(0.5, 0.0), (2.5, args.v_top), (1.5, args.v_top), (1.0, args.v_brake), (1.0, args.v_top), (1.0, 0.0)]
        rows = []
        t = 0.0
        for dur, v in prof:
            for _ in range(int(round(dur / args.dt))):
                rs.set_command(torch.full((rs.num_envs,), v, device=rs.device), torch.zeros(rs.num_envs, device=rs.device))
                rs.step(render=False)
                t += args.dt
                vx = float(rs.robot.data.root_link_lin_vel_b[0, 0])
                ws = float(rs.wheel_speed()[0])
                mot = float(rs.tires.tf.vw[0]) if rs.tires is not None else float("nan")
                rows.append((t, v, vx, ws, mot))
        a = np.array(rows)
        np.savez(os.path.join(args.out, "wheel_speed.npz"), t=a[:, 0], cmd=a[:, 1], truth=a[:, 2], wheel=a[:, 3], motor=a[:, 4])
        # step size: largest change of the published wheel speed within 10 ms vs the truth's
        k = int(round(0.01 / args.dt))
        dw = np.abs(a[k:, 3] - a[:-k, 3]).max()
        dv = np.abs(a[k:, 2] - a[:-k, 2]).max()
        dm = np.abs(a[k:, 4] - a[:-k, 4]).max()
        brake = (a[:, 0] > 4.5) & (a[:, 0] < 5.5)
        summ = {"max_change_10ms": {"wheel_joint": round(float(dw), 3), "truth": round(float(dv), 3), "motor": round(float(dm), 3)},
                "brake_window_max_abs_err_vs_truth": {"wheel_joint": round(float(np.abs(a[brake, 3] - a[brake, 2]).max()), 3),
                                                      "motor": round(float(np.abs(a[brake, 4] - a[brake, 2]).max()), 3)}}
        json.dump(summ, open(os.path.join(args.out, "summary.json"), "w"), indent=1)
        print(json.dumps(summ))
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(9, 4))
        ax.plot(a[:, 0], a[:, 1], "k:", lw=1, label="command")
        ax.plot(a[:, 0], a[:, 2], "k-", lw=1.5, label="truth (chassis)")
        ax.plot(a[:, 0], a[:, 3], "-", color="tab:red", lw=1, label="wheel_speed() = /vesc/odom (rear joint vel x r)")
        ax.plot(a[:, 0], a[:, 4], "-", color="tab:blue", lw=1, label="drivetrain motor speed (TireForces.vw)")
        ax.set_xlabel("t [s]")
        ax.set_ylabel("speed [m/s]")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(os.path.join(args.out, "wheel_speed.png"), dpi=120)


if __name__ == "__main__":
    main()
