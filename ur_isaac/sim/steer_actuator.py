"""Steering servo of the physx car as the fitted model has it (``RacingSimCfg.steer_actuator="fitted"``, 2026-11-23, S4).

Without it (the default, ``""``) the commanded bicycle angle goes straight to the PhysX steering joints, whose position
drive (stiffness 800 N m/rad, damping 60 N m s/rad, armature 0.01 kg m^2) is an overdamped second-order system:
about a 75 ms first-order lag (D / K), no dead time. The real servo (sysid layer A1, ``sysid/out/vehicle_params_v2.yaml``
``steering``) is a dead time of 54.5 ms, a first-order lag of 10.4 ms and a rate limit of 14.43 servo units/s
(21.1 rad/s of wheel angle through the gain 1.4622 rad per servo unit).

With ``"fitted"``, every physics step the commanded angle (plus the episode's steering zero offset) runs through that
chain, discretised exactly as ``sysid/single_track_model.py`` does at its internal step (the newest command pushed into a
history, read back ``delay`` later by linear interpolation, the lag as an exponential step, the rate limit on that
step), and the result is the steering joints' target. The PhysX drive is made stiff (default 10000 N m/rad, 20 N m s/rad:
the joint follows the servo within 3 mrad RMS on 0.3 rad steps and 2 mrad on 4 Hz sines, ``scripts/slip/probe_steer.py``) so the
drive adds little lag of its own. Options (``RacingSimCfg.steer_actuator_options``): ``delay`` [s], ``lag`` [s],
``rate`` [rad/s] (0 = none), ``stiffness``, ``damping`` (the PhysX drive gains with the actuator; ``None`` = keep the
car's), ``params_file`` (where delay / lag / rate come from when not given).

Everything is in-place tensor maths (no Python branches on tensor values), so the O3 CUDA-graph step can capture it.
"""
from __future__ import annotations

import math
import os

import torch

STEER_ACTUATORS: tuple[str, ...] = ("", "fitted")
""":attr:`RacingSimCfg.steer_actuator` values. ``""``: the PhysX steering drive only (as before)."""
DEFAULT_PARAMS_FILE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "params", "vehicle_params_v2.yaml")
DEFAULT_OPTIONS: dict = {
    "delay": None,          # [s]; None = the fit's (0.05452)
    "lag": None,            # [s]; None = the fit's (0.010411)
    "rate": None,           # [rad/s of bicycle angle]; None = the fit's servo rate limit x gain (21.1); 0 = no limit
    "stiffness": 10000.0,   # PhysX steering drive with the actuator [N m/rad]; None = the car's (800)
    "damping": 20.0,        # [N m s/rad]; None = the car's (60)
    "params_file": "",
}


def fitted_servo(params_file: str = "") -> dict:
    """Delay, lag and rate limit (in wheel-angle units) of the fitted steering servo."""
    import yaml

    with open(params_file or DEFAULT_PARAMS_FILE) as f:
        p = yaml.safe_load(f)
    s = (p["model"] if "model" in p else p)["steering"]
    rate = s.get("rate_limit")
    return dict(delay=float(s["delay"]), lag=float(s["lag"]), rate=0.0 if rate is None else float(rate) * float(s["gain"]))


def options(cfg) -> dict:
    o = dict(DEFAULT_OPTIONS)
    for k, v in dict(getattr(cfg, "steer_actuator_options", {}) or {}).items():
        if k not in o:
            raise ValueError(f"unknown steer_actuator option {k!r}; known: {sorted(o)}")
        o[k] = v
    fit = fitted_servo(o["params_file"])
    for k in ("delay", "lag", "rate"):
        o[k] = fit[k] if o[k] is None else float(o[k])
    return o


def vehicle_overrides(cfg) -> dict:
    """``make_cfg`` keyword arguments of the car: :attr:`RacingSimCfg.vehicle_cfg_overrides`, plus the stiff steering
    drive when the actuator is on (explicit overrides win). Off: the overrides unchanged."""
    over = dict(cfg.vehicle_cfg_overrides)
    act = getattr(cfg, "steer_actuator", "")
    if act not in STEER_ACTUATORS:
        raise ValueError(f"steer_actuator must be one of {STEER_ACTUATORS}, got {act!r}")
    if not act:
        return over
    o = options(cfg)
    if o["stiffness"] is not None:
        over.setdefault("steering_stiffness", float(o["stiffness"]))
    if o["damping"] is not None:
        over.setdefault("steering_damping", float(o["damping"]))
    return over


class SteerActuator:
    """Dead time + first-order lag + rate limit on the bicycle steering angle, batched over ``num_envs`` cars."""

    def __init__(self, num_envs: int, device, dt: float, delay: float, lag: float, rate: float):
        self.n, self.device, self.h = int(num_envs), device, float(dt)
        self.delay, self.lag, self.rate = float(delay), float(lag), float(rate)
        # history sampled every physics step, newest last (as single_track_model.init_state: 0.25 s + 2)
        nb = max(int(math.ceil(0.25 / self.h)) + 2, int(math.ceil(self.delay / self.h)) + 3)
        self.buf = torch.zeros(nb, self.n, device=device)
        self.out = torch.zeros(self.n, device=device)          # lagged angle (the joint target) [rad]
        k = (self.delay - self.h) / self.h                       # single_track_model._delayed(buf, tau, h)
        self._k0 = int(math.floor(k)) if k > 0 else -1
        self._w = (k - math.floor(k)) if k > 0 else 0.0
        self._a = 1.0 - math.exp(-self.h / self.lag) if self.lag > 0 else 1.0

    def reset(self, env_ids=None, angle: float | torch.Tensor = 0.0) -> None:
        """Cars at rest with this (settled) angle: history and output = angle."""
        ids = slice(None) if env_ids is None else env_ids
        a = torch.as_tensor(angle, dtype=torch.float32, device=self.device)
        self.buf[:, ids] = a
        self.out[ids] = a

    def set_state(self, history: torch.Tensor, out: torch.Tensor) -> None:
        """Put a commanded-angle history (H, N), newest last (H >= the buffer length is cut to it), and the lagged angle (N)."""
        nb = self.buf.shape[0]
        h = history[-nb:]
        self.buf[nb - h.shape[0]:] = h
        if h.shape[0] < nb:
            self.buf[:nb - h.shape[0]] = h[:1]
        self.out[:] = out

    def step(self, cmd: torch.Tensor) -> torch.Tensor:
        """Push this step's commanded angle (N,) and return the actuator's angle at the step end (N,)."""
        nb = self.buf.shape[0]
        self.buf.copy_(torch.roll(self.buf, -1, dims=0))
        self.buf[-1] = cmd
        if self._k0 < 0:
            u = self.buf[-1]
        else:
            a = self.buf[max(nb - 1 - self._k0, 0)]
            b = self.buf[max(nb - 2 - self._k0, 0)]
            u = a * (1.0 - self._w) + b * self._w
        d = self._a * (u - self.out)
        if self.rate > 0.0:
            d = torch.clamp(d, -self.rate * self.h, self.rate * self.h)
        self.out.add_(d)
        return self.out.clone()


def make_steer_actuator(rs) -> SteerActuator | None:
    """The actuator of a started RacingSim (physx dynamics), or None when ``steer_actuator`` is off."""
    cfg = rs.cfg
    if not getattr(cfg, "steer_actuator", ""):
        return None
    if cfg.dynamics != "physx":
        raise ValueError("steer_actuator is for dynamics='physx' (single_track has the fitted servo already)")
    o = options(cfg)
    return SteerActuator(rs.num_envs, rs.device, rs.dt, o["delay"], o["lag"], o["rate"])


__all__ = ["STEER_ACTUATORS", "DEFAULT_OPTIONS", "SteerActuator", "fitted_servo", "make_steer_actuator", "vehicle_overrides"]
