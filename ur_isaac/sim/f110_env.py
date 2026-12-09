"""An environment with the interface of ``f1tenth_gym`` on top of the Isaac racing simulation.

``f1tenth_gym`` usage::

    env = gym.make("f110_gym:f110-v0", map=map_path, map_ext=".png", num_agents=1, timestep=0.01)
    obs, step_reward, done, info = env.reset(poses=np.array([[x, y, theta]]))
    obs, step_reward, done, info = env.step(np.array([[steer, speed]]))

The same calls work here (after the simulator has been launched, see ``scripts/f110_demo.py``)::

    env = F110IsaacEnv(sim, map_yaml, num_agents=1, timestep=0.01)
    obs, step_reward, done, info = env.reset(poses=np.array([[x, y, theta]]))
    obs, step_reward, done, info = env.step(np.array([[steer, speed]]))

``obs`` has the keys of ``f1tenth_gym``: ``ego_idx``, ``scans``, ``poses_x``, ``poses_y``,
``poses_theta``, ``linear_vels_x``, ``linear_vels_y``, ``ang_vels_z``, ``collisions``,
``lap_times``, ``lap_counts``.

Differences from ``f1tenth_gym``
    * The cars do not interact: every agent drives alone on the same track (they pass through each
      other and do not appear in each other's scan). ``num_agents`` is a batch of independent cars.
    * The scan is the simulated Hokuyo: 1081 beams over 270 deg by default (``f1tenth_gym``: 1080
      beams over 4.7 rad). Set ``scan_beams`` / ``scan_fov`` to change it.
    * The vehicle is the articulated car simulated by the physics engine, or with
      ``dynamics="single_track"`` the single-track model identified from the real car.
    * The pose is that of the rear-axle centre (the stack's ``base_link``).
    * More sensors can be switched on (``sensors=("scan", "mid360", "camera", "imu")``); their data
      is read through :attr:`sim` (``env.sim.points()``, ``env.sim.image()``, ``env.sim.imu()``).
    * With ``steer_zero_std_deg`` (and ``steer_zero_mean_deg``) every :meth:`reset` gives each car a
      steering zero offset held for the episode, as on the real car. ``info["steer_zero_offset_deg"]``
      holds them (positive = left; 0 without the option).
"""
from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import torch

from ur_isaac.sim.racing_sim import RacingSim, RacingSimCfg

if TYPE_CHECKING:
    from isaaclab.sim import SimulationContext


class F110IsaacEnv:
    """f1tenth-gym-style environment (old gym API: ``reset`` and ``step`` return 4 values)."""

    def __init__(
        self,
        sim: "SimulationContext",
        map: str,  # noqa: A002  (the f1tenth_gym keyword)
        num_agents: int = 1,
        timestep: float = 0.01,
        ego_idx: int = 0,
        sensors: tuple[str, ...] = ("scan",),
        dynamics: str = "physx",
        scan_noise_std: float = 0.0,
        laps_to_finish: int = 2,
        start_radius: float = 1.0,
        tensor_obs: bool = False,
        **cfg_overrides,
    ):
        """
        Args:
            sim: The running simulation context.
            map: Path of the map_server yaml.
            num_agents: Number of independent cars.
            timestep: Environment step [s]; a multiple of the physics step.
            ego_idx: Index reported as ``ego_idx``; ``done`` follows this car.
            sensors: Sensors to simulate; ``"scan"`` is required for ``obs["scans"]``.
            dynamics: ``"physx"`` or ``"single_track"``.
            scan_noise_std: Range noise of the scan [m].
            laps_to_finish: ``done`` once the ego car has completed this many laps.
            start_radius: Radius around the start pose that counts as crossing the line [m].
            tensor_obs: Return torch tensors on the simulation device instead of numpy arrays.
            **cfg_overrides: Further :class:`RacingSimCfg` fields, e.g. ``steer_zero_std_deg``,
                ``steer_zero_mean_deg``, ``seed``.
        """
        self.sim_context = sim
        self.physics_dt = float(sim.get_physics_dt())
        self.decimation = max(1, int(round(timestep / self.physics_dt)))
        self.timestep = self.decimation * self.physics_dt
        self.num_agents = num_agents
        self.ego_idx = ego_idx
        self.laps_to_finish = laps_to_finish
        self.start_radius = start_radius
        self.tensor_obs = tensor_obs
        self.sim = RacingSim(
            RacingSimCfg(
                map_yaml=map, num_envs=num_agents, sensors=tuple(sensors), dynamics=dynamics,
                scan_noise_std=scan_noise_std, **cfg_overrides,
            ),
            sim,
        )
        self._started = False
        dev = self.sim.device
        self.current_time = 0.0
        self._start_xy = torch.zeros(num_agents, 2, device=dev)
        self._near_start = torch.ones(num_agents, dtype=torch.bool, device=dev)
        self._toggles = torch.zeros(num_agents, dtype=torch.long, device=dev)
        self._lap_times = torch.zeros(num_agents, device=dev)
        self._collided = torch.zeros(num_agents, dtype=torch.bool, device=dev)
        self._steer_zero_deg = np.zeros(num_agents)

    # ------------------------------------------------------------------ gym API
    def reset(self, poses=None):
        """Place the cars and return ``(obs, step_reward, done, info)`` like ``f1tenth_gym``.

        Args:
            poses: Array (num_agents, 3) of ``[x, y, theta]`` in the map frame.
        """
        if not self._started:
            self.sim.start()
            self._started = True
        if poses is None:
            poses = np.tile(np.asarray(self.sim.cfg.start_pose, dtype=np.float32), (self.num_agents, 1))
        poses_t = torch.as_tensor(np.asarray(poses), dtype=torch.float32, device=self.sim.device).reshape(-1, 3)
        self.sim.reset(poses_t)
        self.sim.set_command(0.0, 0.0)
        # let the suspension settle and the sensors see the new pose
        for _ in range(self.decimation):
            self.sim.step()
        self.current_time = 0.0
        self._start_xy[:] = poses_t[:, :2]
        self._near_start[:] = True
        self._toggles[:] = 0
        self._lap_times[:] = 0.0
        self._collided[:] = False
        # the offsets drawn by this reset, fixed for the episode
        self._steer_zero_deg = np.degrees(self.sim.steer_zero_offset.detach().cpu().numpy().astype(np.float64))
        obs = self._observe()
        info = {"checkpoint_done": np.zeros(self.num_agents, dtype=bool), "steer_zero_offset_deg": self._steer_zero_deg}
        return obs, self.timestep, False, info

    def step(self, action):
        """Advance by one ``timestep``.

        Args:
            action: Array (num_agents, 2) of ``[steering angle [rad], speed [m/s]]``.
        """
        act = torch.as_tensor(np.asarray(action) if not torch.is_tensor(action) else action,
                              dtype=torch.float32, device=self.sim.device).reshape(-1, 2)
        self.sim.set_command(act[:, 1], act[:, 0])
        for _ in range(self.decimation):
            self.sim.step()
        self.current_time += self.timestep
        obs = self._observe()
        ego_collided = bool(self._collided[self.ego_idx])
        ego_laps = int(self._toggles[self.ego_idx]) // 2
        done = ego_collided or ego_laps >= self.laps_to_finish
        info = {
            "checkpoint_done": (self._toggles // 2 >= self.laps_to_finish).cpu().numpy(),
            "steer_zero_offset_deg": self._steer_zero_deg,
        }
        return obs, self.timestep, done, info

    def _observe(self) -> dict:
        x, y, yaw = self.sim.pose()
        vx, vy, wz = self.sim.twist()
        self._collided |= self.sim.wall_contact()
        # lap counting as in f1tenth_gym: count the transitions of "close to the start point"
        near = torch.linalg.norm(torch.stack([x, y], dim=-1) - self._start_xy, dim=-1) < self.start_radius
        changed = near != self._near_start
        self._toggles += changed.long()
        self._near_start = near
        running = self._toggles < 2 * self.laps_to_finish
        self._lap_times = torch.where(running, torch.full_like(self._lap_times, self.current_time), self._lap_times)
        scans = self.sim.scan() if self.sim.has("scan") else torch.zeros(self.num_agents, 0, device=self.sim.device)
        out = {
            "scans": scans, "poses_x": x, "poses_y": y, "poses_theta": yaw,
            "linear_vels_x": vx, "linear_vels_y": vy, "ang_vels_z": wz,
            "collisions": self._collided.float(), "lap_times": self._lap_times, "lap_counts": (self._toggles // 2).float(),
        }
        if not self.tensor_obs:
            out = {k: v.detach().cpu().numpy() for k, v in out.items()}
        out["ego_idx"] = self.ego_idx
        return out

    def render(self, mode: str = "human") -> None:
        """Drawing is done by the Isaac visualizer (start the script with ``--viz kit``)."""
        self.sim_context.render()

    def close(self) -> None:
        pass


__all__ = ["F110IsaacEnv"]
