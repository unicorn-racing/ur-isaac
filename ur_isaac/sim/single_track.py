"""Drives the car with the single-track model identified from real-car data.

The model itself lives in ``sysid/single_track_model.py`` (pure numpy, written and fitted by the
system identification in ``sysid/``): steering servo with delay, lag and rate limit, the VESC speed
controller with its current limits, wheel speed, combined-slip Pacejka tires with load transfer.
This module only adapts it to the simulator: commands arrive as an Ackermann pair, poses are
reported for the rear-axle centre (the stack's ``base_link``), arrays become torch tensors.

The model's state lives at the centre of gravity; ``lr`` (CG to rear axle) converts between the two.

Each car can have its own steering zero (``reset(..., steer_zero_offset=...)``): the real car's zero
moves from run to run, so the simulator draws one per episode (``RacingSimCfg.steer_zero_std_deg``).

Step size: the fit used 10 ms steps. The simulator calls the model every physics step (5 ms by
default); the system identification measured launch transients shifting by up to 0.08 m/s at 5 ms.
"""
from __future__ import annotations

import importlib.util
import os

import numpy as np
import torch

_PKG = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_MODEL_FILE = os.path.join(_PKG, "sim", "single_track_model.py")   # the only copy (sim2real sysid/ re-exports it)
DEFAULT_PARAMS_FILE = os.path.join(_PKG, "params", "vehicle_params.yaml")


def _load_model_class(path: str = DEFAULT_MODEL_FILE):
    spec = importlib.util.spec_from_file_location("ur_isaac_single_track_model", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.SingleTrackModel


class SingleTrackDriver:
    """Batch of single-track cars; one model state per simulated car."""

    def __init__(self, num_envs: int, device: str, params: dict | None = None, dt: float = 0.005):
        """
        Args:
            num_envs: Number of cars.
            device: Torch device of the returned tensors.
            params: Content of ``vehicle_params.yaml``; empty or None loads the default file.
                The optional key ``_tire`` selects the tire set of the fit: ``normal`` (best grip,
                default), ``slick`` (slippery) or ``taped`` (tires covered with paper tape, the
                most slippery; the dataset's runs without a suffix, so ``unsuffixed`` also works).
                ``_surface`` is the earlier name of the same key. The optional key
                ``_conversion`` selects how Ackermann commands become VESC commands: ``car`` (the
                car's own vesc.yaml gains, default), ``identified`` or three explicit numbers.
            dt: Step the simulator will call :meth:`step` with [s].
        """
        params = dict(params or {})
        tire = params.pop("_tire", "")
        surface = params.pop("_surface", "")            # earlier name of the same option
        condition = tire or surface or "normal"
        conversion = params.pop("_conversion", "") or "car"
        if not params:
            import yaml

            with open(DEFAULT_PARAMS_FILE) as f:
                params = yaml.safe_load(f)
        self.model = _load_model_class()(params, condition=condition, internal_dt=dt)
        self.condition = self.model.condition           # the key in the parameter file ("taped" -> "unsuffixed")
        # How an Ackermann command becomes the two VESC commands.
        #   "car"        the gains in the car's vesc.yaml on the recording day (what the stack believes)
        #   "identified" the gains the data gives: the commanded speed and steering angle are then met
        #   "a,b,c"      explicit speed_to_erpm_gain, steering_angle_to_servo_gain, ..._offset
        m = self.model
        if conversion == "identified":
            m.speed_to_erpm_gain = float(m.kerpm)
            m.steer_to_servo_gain = 1.0 / float(m.sg)
            m.steer_to_servo_offset = float(m.s0)
        elif conversion != "car":
            a, b, c = (float(v) for v in str(conversion).split(","))
            m.speed_to_erpm_gain, m.steer_to_servo_gain, m.steer_to_servo_offset = a, b, c
        self.conversion = (m.speed_to_erpm_gain, m.steer_to_servo_gain, m.steer_to_servo_offset)
        self.n = num_envs
        self.device = device
        self.lr = float(self.model.lr)
        self.state = self.model.init_state(n=num_envs)
        # Servo value at which each car's wheels point straight ahead: the identified zero, shifted
        # per car by its steering zero offset (reset). Commands are still converted with the
        # conversion's own offset, so the controller does not know the shift, as on the real car.
        self.servo_zero_identified = float(self.model.s0)
        self.servo_zero = np.full(num_envs, self.servo_zero_identified)

    def reset(self, env_ids, pose: torch.Tensor, steer_zero_offset=None) -> None:
        """Put cars at rest. ``pose`` holds (x, y, yaw) of the rear-axle centre, shape (len(env_ids), 3).

        ``steer_zero_offset``: each car's steering zero offset for the new episode [rad, positive =
        left], a scalar or one value per car; None keeps the current zeros. It shifts the servo
        zero through the model's gain (zero - offset / gain), so the servo delay, lag and limits
        act on the commands as before. With the identified linear map (no cubic term) the wheel
        angle is then the unshifted one plus the offset at every servo value.
        """
        ids = env_ids.cpu().numpy() if torch.is_tensor(env_ids) else np.asarray(env_ids)
        if steer_zero_offset is not None:
            off = np.asarray(steer_zero_offset, dtype=np.float64)
            self.servo_zero[ids] = self.servo_zero_identified - off / float(self.model.sg)
        p = pose.detach().cpu().numpy().astype(np.float64)
        fresh = self.model.init_state(
            n=len(ids), x=0.0, y=0.0, yaw=0.0
        )
        # at rest with the wheels straight: the servo has settled at the car's own zero
        fresh["servo_f"] = self.servo_zero[ids].copy()
        fresh["servo_buf"][:] = self.servo_zero[ids]
        fresh["x"] = p[:, 0] + self.lr * np.cos(p[:, 2])
        fresh["y"] = p[:, 1] + self.lr * np.sin(p[:, 2])
        fresh["yaw"] = p[:, 2].copy()
        for key, value in fresh.items():
            if key == "t":
                continue
            if value.ndim == 1:
                self.state[key][ids] = value
            else:                               # delay buffers: (history, cars)
                self.state[key][:, ids] = value

    def step(self, speed: torch.Tensor, steer: torch.Tensor, dt: float) -> None:
        """Advance every car by ``dt`` with an Ackermann command (speed [m/s], steering angle [rad])."""
        v = speed.detach().cpu().numpy().astype(np.float64)
        d = steer.detach().cpu().numpy().astype(np.float64)
        m = self.model
        cmd = m.from_ackermann(v, d)
        # The model keeps one servo zero for all cars; its steering map broadcasts a per-car array.
        # init_state() needs the scalar, so the per-car zeros are swapped in for the step only.
        m.s0 = self.servo_zero
        try:
            self.state = m.step(self.state, cmd, dt)
        finally:
            m.s0 = self.servo_zero_identified

    def stop(self, mask: np.ndarray, x: np.ndarray, y: np.ndarray, yaw: np.ndarray) -> None:
        """Hold the cars selected by ``mask`` at the given CG pose with zero velocity (wall contact)."""
        s = self.state
        s["x"][mask], s["y"][mask], s["yaw"][mask] = x[mask], y[mask], yaw[mask]
        for key in ("vx", "vy", "r", "vw", "a_lt"):
            s[key][mask] = 0.0

    def cg_pose(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        return self.state["x"].copy(), self.state["y"].copy(), self.state["yaw"].copy()

    def _t(self, a: np.ndarray) -> torch.Tensor:
        return torch.as_tensor(a, dtype=torch.float32, device=self.device)

    def pose(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """(x, y, yaw) of the rear-axle centre."""
        s = self.state
        return (
            self._t(s["x"] - self.lr * np.cos(s["yaw"])),
            self._t(s["y"] - self.lr * np.sin(s["yaw"])),
            self._t(s["yaw"]),
        )

    def twist(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """(vx, vy, yaw rate) of the rear-axle centre in the vehicle frame."""
        s = self.state
        return self._t(s["vx"]), self._t(s["vy"] - self.lr * s["r"]), self._t(s["r"])

    def wheel_speed(self) -> torch.Tensor:
        return self._t(self.state["vw"])

    def steer_angle(self) -> torch.Tensor:
        return self._t(self.state["delta"])


__all__ = ["SingleTrackDriver", "DEFAULT_PARAMS_FILE", "DEFAULT_MODEL_FILE"]
