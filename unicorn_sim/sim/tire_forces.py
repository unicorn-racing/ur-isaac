"""O3: the PhysX articulated car with the tire model fitted to the real car (``RacingSimCfg.tire_model="pacejka"``).

PhysX keeps the chassis, the suspension (``--suspension real``), the steering joints, the collisions and the normal
load. The ground has (near) zero friction, so the PhysX contacts carry only the normal force; the tire forces in the
ground plane come from the model identified on the 2026-11-11 data (``sysid/``, final model F in
``sysid/out/vehicle_params_v2.yaml``) and are applied as external forces, every physics step, per wheel:

* **Normal load** ``Fz`` of each wheel (:data:`FZ_SOURCES`): ``"contact"`` the PhysX contact force of the wheel body
  (a contact sensor on the four wheels); ``"joint"`` the force the wheel's joint carries (PhysX incoming joint force
  of the wheel link) plus the wheel's weight; ``"model"`` the fitted model's axle load (static split, effective
  load-transfer height ``h_cg``) halved per wheel. The first two are those of the last physics step.
* **Slip** from the hub velocity in the wheel's own frame (heading from the wheel body's spin axis, so the steering
  joints' actual angles, toe and camber changes count) and the wheel's circumferential speed. The formula is the
  fitted model's (``sysid/README.md`` section 5): ``vn = sqrt(max(vw^2, vwx^2) + v_eps^2)``, ``sx = kx' (vw - vwx) / vn``,
  ``sy = -vwy / vn``, ``mu = D sin(C atan(B s - E (B s - atan(B s))))`` on the combined slip ``s``, front (B, C, D, E)
  for the front wheels, rear for the rear wheels, and the open-differential term ``kx' = kx / (1 + (a_y / a0)^2)``.
  ``(Fx, Fy) = Fz mu (sx, sy) / s``. The fitted model is per axle and per unit mass with ``fx = Fz_axle/m mu``; per
  wheel this is ``Fx_i = Fz_i mu(s_i)``, i.e. the axle force split by each wheel's load.
* **Force application.** The force acts at the contact point (below the hub, on the ground plane z = 0) on the wheel
  body. Its moment about the wheel's spin axis (``-Fx r``) is taken out of the wheel and put on the chassis, as the
  drivetrain does on the car (motor and driveshafts react on the chassis); the wheel spin is integrated here (below)
  and the PhysX wheel joints only follow it (velocity targets), so the light PhysX wheels never meet the stiff
  tire-spin loop.
* **Drivetrain** = layer A2 of the fit: commanded speed -> ERPM (the tire set's ERPM per m/s) -> command delay ->
  VESC setpoint ramp -> PI with current limits -> motor current -> thrust; one motor speed ``vw`` (the rear-axle
  wheel speed, what ERPM measures) with the fitted rotating inertia, drivetrain friction, and the tire reaction
  ``sum_i g_i Fx_i`` (``g_i`` = each wheel's speed per unit ``vw``). Linearly implicit Euler, as in the fit. Wheel
  speeds: rear ``k_i vw``, front ``gamma k_i vw + (1 - gamma) vwx_i`` (the fit's front drive coupling), ``k_i`` the
  kinematic Ackermann ratio of the actual steering angle (inner wheel slower).
* **Aero drag** ``m cd vx |vx|`` on the chassis.
* **Tire substeps.** The physics step is split into ``substeps`` tire steps of ``dt / substeps``. In each the motor
  speed, the PI and a planar rigid-body predictor of the chassis (mass and yaw inertia of the PhysX car) advance with
  the tire forces; the mean force over the substeps is applied for the physics step. ``substeps = 1`` is the plain
  explicit coupling (forces from the state at the step start).

Everything is batched in torch over the cars (GPU or CPU, ``num_envs`` cars). :meth:`TireForces.compute` is the
pure-tensor core (no Isaac objects), used by :meth:`TireForces.apply` and by the offline check in ``__main__``.
"""
from __future__ import annotations

import math
import os

import torch

TIRE_MODELS: tuple[str, ...] = ("", "pacejka")
""":attr:`RacingSimCfg.tire_model` values. ``""`` = PhysX contact friction (the default)."""
FZ_SOURCES: tuple[str, ...] = ("contact", "joint", "model")
"""Where the normal load of each wheel comes from (``tire_options["fz_source"]``)."""
DRIVETRAINS: tuple[str, ...] = ("vesc", "ideal")
"""``"vesc"``: the fitted VESC speed loop (A2). ``"ideal"``: the motor speed is the commanded speed (like the PhysX
car's velocity drives, no motor dynamics); a check only."""

DEFAULT_PARAMS_FILE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "params", "vehicle_params_v2.yaml")
CONDITION_ALIASES = {"taped": "unsuffixed", "tape": "unsuffixed", "paper_tape": "unsuffixed"}
G = 9.80665
K_REF = 3172.0
CORNERS = ("fl", "fr", "rl", "rr")

DEFAULT_OPTIONS: dict = {
    "tire": "normal",          # normal | slick | taped
    "params_file": "",         # "" = unicorn_sim/params/vehicle_params_v2.yaml
    "substeps": 4,             # tire substeps per physics step
    "fz_source": "contact",    # FZ_SOURCES
    "fz_tau": 0.0,             # first-order low-pass of the measured Fz [s]; 0 = none
    "physx_friction": 0.0,     # static = dynamic friction of the ground under the PhysX contacts
    "open_diff": True,         # kx / (1 + (a_y / a0)^2), as fitted
    "front_coupling": True,    # front wheel speed gamma * k vw + (1 - gamma) * free rolling, as fitted
    "aero_drag": True,
    "drivetrain": "vesc",      # DRIVETRAINS
    "predictor": True,         # planar chassis predictor inside the substeps
    "diff": "offset",          # DIFFS: how left and right wheels of an axle share the axle's wheel speed (default "slip" until 2026-11-24)
    "compile": False,          # COMPILES: torch.compile the substep loop (True) or all of the per-step tire maths ("step")
    "iz_over_m": 0.0,          # > 0: set the car's yaw inertia per unit mass [m^2] (base_link Izz changed); 0 = the USD's
    "cuda_graph": True,        # GPU (default since 2026-11-23, bit-identical to eager): replay the per-step targets and tire maths as one CUDA graph (tire_fast.py; same kernels)
    "split_clamp": False,      # 2026-11-23 (S4): each wheel's share of the axle speed ("slip" / "open" diff) kept in [0, 2]; see diff "offset"
    "mass_props": "usd",       # MASS_PROPS: the USD car's mass, CG and yaw inertia, or the fitted model's (mass, CG ratio, Iz/m)
    "fz_split": "wheel",       # FZ_SPLITS: per-wheel loads as measured, or each axle's total shared equally by its two wheels
}
MASS_PROPS: tuple[str, ...] = ("usd", "fitted")
"""``tire_options["mass_props"]`` (2026-11-23, S4): ``"usd"`` the PhysX car as built (SRC_dw: 4.23 kg, CG 0.147 m behind the front
axle of a 0.344 m wheelbase = 57 % on the front axle, yaw inertia 0.127 kg m^2 = 0.030 m^2 per kg); ``"fitted"`` the
chassis body (base_link) gets the mass, CG and yaw inertia that make the whole car the fitted model's: mass
``geometry.mass`` (4.8 kg, weighed), the CG at the fitted fraction lr / L of the wheelbase ahead of the rear axle, and the yaw
inertia that keeps the fitted dynamic index Iz / (m lf lr) (0.519) on the USD's wheelbase (Iz/m = 0.01534 m^2 for 0.344 m;
the fitted 0.01412 m^2 belongs to the fitted 0.330 m). Only base_link changes; wheel and suspension bodies keep theirs."""
FZ_SPLITS: tuple[str, ...] = ("wheel", "axle")
"""``tire_options["fz_split"]`` (2026-11-23, stream S4): ``"wheel"`` each wheel's own measured load (default, as before);
``"axle"`` each axle's measured total load, half on each wheel (the fitted single-track model's axle load: no
left/right load-transfer effect on the forces; the PhysX car keeps its own heave, pitch and roll)."""
COMPILES: tuple = (False, True, "step")
"""``tire_options["compile"]``: False eager; True torch.compile of the substep loop (:meth:`TireForces._core_impl`); ``"step"``
torch.compile of all of the adapter's per-step maths (:meth:`PhysxTireAdapter._wrench_impl`: geometry, drivetrain, substeps,
wrench). Compiled code fuses the elementwise ops: same formulas, float rounding may differ in the last bits."""
DIFFS: tuple[str, ...] = ("slip", "open", "kinematic", "offset")
"""Left/right wheel-speed split of an axle (``tire_options["diff"]``); the axle mean is the motor speed either way.
``"slip"``: in proportion to the wheels' actual ground speeds along their headings, so both wheels of an axle have the same
longitudinal slip (the fitted single-track model's one wheel per axle; its open-differential term ``a0`` stays on).
``"open"``: equal longitudinal force on the two wheels (an open differential), solved by two Newton steps per substep.
``"kinematic"``: the no-slip Ackermann ratios of the steering angle (wrong when the car slips: it then drives the outer
wheel and brakes the inner one, a yaw moment the car does not have).
``"offset"`` (2026-11-23, S4; the default since 2026-11-24, before ``"slip"``): each wheel at the axle speed plus its hub's ground-speed offset from the axle mean
(``vw + vx0_i - mean(vx0)``): both wheels of an axle have the same slip velocity, the split is bounded at any yaw rate and
equals ``"slip"`` to second order in the slip when both hubs move the same way. ``"slip"`` divides by the axle's mean hub
speed: when the two hubs move in opposite directions along their headings (yaw about a point between them: donuts,
spins) its ratios are unbounded and of opposite sign (seen: wheels at -7 and +19 m/s with the motor at 6 m/s)."""


def _magic(s, B, C, D, E):
    bs = B * s
    return D * torch.sin(C * torch.atan(bs - E * (bs - torch.atan(bs))))


def load_tire_params(tire: str = "normal", params_file: str = "") -> dict:
    """The fitted model's tire, drivetrain and geometry values for one tire set (plain floats)."""
    import yaml

    with open(params_file or DEFAULT_PARAMS_FILE) as f:
        p = yaml.safe_load(f)
    p = p["model"] if "model" in p else p
    cond = CONDITION_ALIASES.get(tire, tire)
    if cond not in p["tire"]["conditions"]:
        raise ValueError(f"unknown tire set {tire!r}: use one of {sorted(p['tire']['conditions'])} or 'taped'")
    t = p["tire"]
    tc = t["conditions"][cond]
    g = p["geometry"]
    return dict(
        condition=cond, front={k: float(tc["front"][k]) for k in "BCDE"}, rear={k: float(tc["rear"][k]) for k in "BCDE"},
        kx=float(tc["kx"]), v_eps=float(t["v_eps"]), gamma=float(t["front_drive_coupling"]),
        a0=None if t.get("open_diff_a0") is None else float(t["open_diff_a0"]),
        kerpm=float(p["erpm_per_mps"][cond]), drivetrain={k: float(v) for k, v in p["drivetrain"].items()},
        lf=float(g["lf"]), lr=float(g["lr"]), L=float(g["wheelbase"]), h=float(g["h_cg"]),
        tau_lt=float(g.get("tau_load_transfer", 0.05)), cd=float(g.get("aero_drag_over_m", 0.0)),
    )


class TireForces:
    """Batched tire forces and drivetrain of O3 for ``num_envs`` cars (wheel order fl, fr, rl, rr)."""

    def __init__(self, num_envs: int, device, dt: float, options: dict | None = None, *, mass: float = 4.8,
                 yaw_inertia: float | None = None, wheel_radius: float = 0.0525, wheelbase: float = 0.344,
                 wheel_y: tuple[float, float, float, float] = (0.1297, -0.1297, 0.1297, -0.1297)):
        """
        Args:
            num_envs: Number of cars.
            device: Torch device.
            dt: Physics step [s].
            options: :data:`DEFAULT_OPTIONS` keys to change.
            mass: Mass of the whole car [kg] (the PhysX car's, so that the per-unit-mass drivetrain gives the fitted
                accelerations).
            yaw_inertia: Yaw inertia about the car's centre of mass [kg m^2] for the substep predictor;
                None = the fitted Iz/m times ``mass``.
            wheel_radius: Radius relating wheel joint speed and circumferential speed [m].
            wheelbase, wheel_y: Geometry of the kinematic wheel-speed split (rear axle to front axle; lateral position
                of each wheel, left +).
        """
        o = dict(DEFAULT_OPTIONS)
        for k, v in (options or {}).items():
            if k not in o:
                raise ValueError(f"unknown tire option {k!r}; known: {sorted(o)}")
            o[k] = v
        for k in ("cuda_graph", "compile", "open_diff", "front_coupling", "aero_drag", "predictor", "split_clamp"):
            if isinstance(o[k], str) and o[k].lower() in ("true", "false", "1", "0"):   # from a k=v command line
                o[k] = o[k].lower() in ("true", "1")
            elif isinstance(o[k], int) and not isinstance(o[k], bool) and o[k] in (0, 1):
                o[k] = bool(o[k])
        if o["fz_source"] not in FZ_SOURCES:
            raise ValueError(f"fz_source must be one of {FZ_SOURCES}, got {o['fz_source']!r}")
        if o["drivetrain"] not in DRIVETRAINS:
            raise ValueError(f"drivetrain must be one of {DRIVETRAINS}, got {o['drivetrain']!r}")
        if o["diff"] not in DIFFS:
            raise ValueError(f"diff must be one of {DIFFS}, got {o['diff']!r}")
        if o["mass_props"] not in MASS_PROPS:
            raise ValueError(f"mass_props must be one of {MASS_PROPS}, got {o['mass_props']!r}")
        if o["fz_split"] not in FZ_SPLITS:
            raise ValueError(f"fz_split must be one of {FZ_SPLITS}, got {o['fz_split']!r}")
        if int(o["substeps"]) < 1:
            raise ValueError("substeps must be >= 1")
        self.opt = o
        self.n = int(num_envs)
        self.device = device
        self.dt = float(dt)
        self.nsub = int(o["substeps"])
        self.h = self.dt / self.nsub
        p = load_tire_params(o["tire"], o["params_file"])
        self.p = p
        self.condition = p["condition"]
        f32 = dict(dtype=torch.float32, device=device)
        self.B = torch.tensor([p["front"]["B"]] * 2 + [p["rear"]["B"]] * 2, **f32)
        self.C = torch.tensor([p["front"]["C"]] * 2 + [p["rear"]["C"]] * 2, **f32)
        self.D = torch.tensor([p["front"]["D"]] * 2 + [p["rear"]["D"]] * 2, **f32)
        self.E = torch.tensor([p["front"]["E"]] * 2 + [p["rear"]["E"]] * 2, **f32)
        self.kx = p["kx"]
        self.v_eps = p["v_eps"]
        self.gamma = p["gamma"] if o["front_coupling"] else 1.0
        self.a0 = p["a0"] if o["open_diff"] else None
        self.kerpm = p["kerpm"]
        self.kr = self.kerpm / K_REF
        self.d = p["drivetrain"]
        self.cd = p["cd"] if o["aero_drag"] else 0.0
        self.tau_lt = p["tau_lt"]
        self.m = float(mass)
        self.Iz = float(yaw_inertia) if yaw_inertia is not None else 0.014116 * self.m
        self.R = float(wheel_radius)
        self.Lk = float(wheelbase)
        self.wheel_y = torch.tensor(wheel_y, **f32)
        self.front = torch.tensor([1.0, 1.0, 0.0, 0.0], **f32)
        self._od_sgn = torch.tensor([0.5, -0.5, 0.5, -0.5], **f32)
        # state
        z = torch.zeros(self.n, **f32)
        self.vw = z.clone()            # motor speed as rear-axle wheel speed [m/s]
        self.sp = z.clone()            # ramped ERPM setpoint
        self.integ = z.clone()         # PI integrator [A]
        self.cur = z.clone()           # motor current [A]
        self.a_lat = z.clone()         # low-passed lateral acceleration [m/s^2] (open-diff term)
        self.a_lt = z.clone()          # low-passed longitudinal acceleration [m/s^2] (fz_source "model")
        self.fz_f: torch.Tensor | None = None
        delay = self.d.get("delay", 0.0)
        self._dk = delay / self.dt
        self.cmd_buf = torch.zeros(int(math.ceil(self._dk)) + 2, self.n, **f32)   # commanded ERPM, newest last
        if o["compile"] not in COMPILES:
            raise ValueError(f"compile must be one of {COMPILES}, got {o['compile']!r}")
        self._core = torch.compile(self._core_impl, dynamic=False) if o["compile"] is True else self._core_impl
        # last step's outputs (diagnostics)
        self.last: dict[str, torch.Tensor] = {}

    # ------------------------------------------------------------------ state
    def reset(self, env_ids=None) -> None:
        ids = slice(None) if env_ids is None else env_ids
        for t in (self.vw, self.sp, self.integ, self.cur, self.a_lat, self.a_lt):
            t[ids] = 0.0
        self.cmd_buf[:, ids] = 0.0
        if self.fz_f is not None:
            self.fz_f[ids] = float("nan")

    def set_wheel_speed(self, vw: torch.Tensor, env_ids=None, settle_controller: bool = True) -> None:
        """Set the motor speed (rear-axle wheel speed [m/s]) of some cars, e.g. when a car is put into motion. With
        ``settle_controller`` the setpoint and the command history are set to it too (a car cruising at that speed)."""
        ids = slice(None) if env_ids is None else env_ids
        vw = torch.as_tensor(vw, dtype=torch.float32, device=self.device)
        self.vw[ids] = vw
        if settle_controller:
            self.sp[ids] = vw * self.kerpm
            self.cmd_buf[:, ids] = (vw * self.kerpm).unsqueeze(0).expand_as(self.cmd_buf[:, ids])

    # ------------------------------------------------------------------ model pieces
    def wheel_forces(self, vwi, vwx, vwy, fz, kx):
        """Longitudinal and lateral force of each wheel [N] in its own frame (all (N, 4))."""
        vn = torch.sqrt(torch.maximum(vwi * vwi, vwx * vwx) + self.v_eps ** 2)
        sx = kx * (vwi - vwx) / vn
        sy = -vwy / vn
        s = torch.sqrt(sx * sx + sy * sy + 1e-10)
        mu_s = _magic(s, self.B, self.C, self.D, self.E) / s
        return fz * mu_s * sx, fz * mu_s * sy

    def _pid(self, cmd, erpm, sp, integ, h):
        d = self.d
        rate = d["ramp_erpm_per_s"] * h
        sp = sp + torch.clamp(cmd - sp, -rate, rate)
        e = sp - erpm
        sg = torch.sign(erpm + 0.1 * sp + 1e-9)
        p_raw = sg * d["kp"] * e
        sat = (p_raw > d["p_limit_drive"]) | (p_raw < -d["p_limit_brake"])
        pm = torch.clamp(p_raw, -d["p_limit_brake"], d["p_limit_drive"])
        on = torch.abs(sp) >= d["min_erpm"]
        i_new = torch.clamp(integ + d["ki"] * e * h, -d["i_max"], d["i_max"])
        integ = torch.where(on, torch.where(sat, integ, i_new), torch.zeros_like(integ))
        om = pm + sg * integ
        duty = torch.clamp(torch.abs(d["duty_V_per_erpm"] * erpm + d["duty_V_per_A"] * sg * om) / d["v_nominal"], min=0.02)
        om = torch.minimum(torch.maximum(om, -d["i_regen_battery"] / duty), torch.full_like(om, d["i_max"]))
        o_off = torch.clamp(sg * d["kp_off"] * e, -d["p_limit_off"], d["p_limit_drive"])
        om = torch.where(on, om, o_off)
        return sg * om, sp, integ

    def _thrust(self, cur, vw):
        d = self.d
        return cur * d["thrust_per_amp_over_m"] * self.kr * torch.where(cur * vw >= 0, 1.0, d["brake_gain_ratio"])

    def split_ratios(self, delta: torch.Tensor) -> torch.Tensor:
        """Wheel speed per unit motor speed ``vw`` (N, 4) for the bicycle steering angle ``delta``.

        The car's front and rear axles are geared together (4WD without a centre differential: the fit's
        ``front_drive_coupling`` gamma ~ 1, the single-track model drives the front wheel at the rear wheel speed),
        so each axle's mean wheel speed is ``vw``; left and right share it as their path radii do (an open
        differential at small slip): rear ``1 - kappa y``, front the front wheels' path radii over their mean."""
        kap = (torch.tan(delta) / self.Lk).unsqueeze(-1)              # rear-axle curvature
        lat = 1.0 - kap * self.wheel_y
        fr = torch.sqrt(lat * lat + (kap * self.Lk) ** 2)
        fr = fr / (0.5 * (fr[:, 0:1] + fr[:, 1:2]))
        return torch.where(self.front > 0.5, fr, lat)

    # ------------------------------------------------------------------ core
    def compute(self, cmd_speed, hub_v, e_x, e_y, lever, fz, delta, heading):
        """One physics step of tire forces and drivetrain; pure tensors.

        Args:
            cmd_speed: Commanded speed (N,) [m/s] (rear-axle wheel speed the speed loop aims at).
            hub_v: Hub velocities (N, 4, 3) in the world frame [m/s].
            e_x, e_y: Unit heading and lateral directions of the wheels in the ground plane (N, 4, 3).
            lever: Planar position of each contact point relative to the car's centre of mass (N, 4, 2) [m].
            fz: Normal load (N, 4) [N].
            delta: Bicycle steering angle (N,) for the wheel-speed split [rad].
            heading: Unit chassis heading in the ground plane (N, 2) (aero drag, accelerations).

        Returns:
            Mean tire force of each wheel over the step (N, 4, 3) in the world frame [N], the wheel circumferential
            speeds at the step end (N, 4) [m/s], and the aero drag force on the chassis (N, 2) [N].
        """
        m = self.m
        fz = torch.clamp(fz, min=0.0)
        if self.opt["fz_split"] == "axle":
            fz = (0.5 * (fz[:, 0::2] + fz[:, 1::2])).repeat_interleave(2, dim=1)   # (fl, fr, rl, rr): pairs share the axle total
        # command delay (linear interpolation in the history of physics-step commands)
        self.cmd_buf = torch.roll(self.cmd_buf, -1, dims=0)
        self.cmd_buf[-1] = cmd_speed * self.kerpm
        k0 = int(math.floor(self._dk))
        w = self._dk - k0
        nb = self.cmd_buf.shape[0]
        cmd_d = self.cmd_buf[nb - 1 - k0] * (1.0 - w) + self.cmd_buf[max(nb - 2 - k0, 0)] * w
        kx = self.kx if self.a0 is None else (self.kx / (1.0 + (self.a_lat / self.a0) ** 2)).unsqueeze(-1)
        vx0 = (hub_v[..., :2] * e_x[..., :2]).sum(-1)
        vy0 = (hub_v[..., :2] * e_y[..., :2]).sum(-1)
        k = self.split_ratios(delta)                                    # (N, 4) kinematic ratios
        if self.opt["diff"] == "offset":
            k = None
        elif self.opt["diff"] != "kinematic":
            # each wheel's share of its axle's mean speed from the actual ground speeds (kinematic ratios when slow)
            mean = torch.cat([vx0[:, 0:2].mean(-1, keepdim=True).expand(-1, 2), vx0[:, 2:4].mean(-1, keepdim=True).expand(-1, 2)], -1)
            ok = torch.abs(mean) > 0.3
            k = torch.where(ok, vx0 / torch.where(ok, mean, torch.ones_like(mean)), k)
            if self.opt["split_clamp"]:
                # bug fix (2026-11-23, S4): when the two hubs of an axle move in opposite directions along their headings
                # (yaw about a point between them: donuts, spins) the ratio is unbounded and of opposite sign (one wheel
                # driven backwards, the motor dragged down by the reaction); a wheel's share is kept in [0, 2] (the axle
                # mean stays 1 whenever both hubs move the same way, the only case the ratio is meant for)
                k = torch.clamp(k, 0.0, 2.0)
        if k is None:
            # additive split: wheel speed = gamma (vw + off) + (1 - gamma) vx0 at the front, vw + off at the rear, written as
            # g vw + c with g = gamma at the front, 1 at the rear (the drivetrain sees the same d(wheel speed)/d(vw))
            mean = torch.cat([vx0[:, 0:2].mean(-1, keepdim=True).expand(-1, 2), vx0[:, 2:4].mean(-1, keepdim=True).expand(-1, 2)], -1)
            gam = torch.where(self.front > 0.5, torch.full_like(self.front, self.gamma), torch.ones_like(self.front))
            g = gam.expand_as(vx0)
            off = gam * (vx0 - mean)
        else:
            g = k * torch.where(self.front > 0.5, torch.full_like(self.front, self.gamma), torch.ones_like(self.front))
            off = None
        perp = torch.stack([-lever[..., 1], lever[..., 0]], dim=-1)    # d(hub velocity)/d(yaw rate)
        if not torch.is_tensor(kx):
            kx = torch.full_like(vx0[:, :1], float(kx))
        F_sum, vw, sp, integ, cur, fxm, fym = self._core(cmd_d, vx0, vy0, g, e_x[..., :2], e_y[..., :2], perp, lever, fz, kx,
                                                         self.vw, self.sp, self.integ, off)
        self.vw, self.sp, self.integ, self.cur = vw, sp, integ, cur
        F = F_sum / self.nsub
        # low-passed accelerations of the car (from the tire forces; for the open-diff term and the "model" loads)
        Ft = F.sum(1) / m
        lat = torch.stack([-heading[:, 1], heading[:, 0]], dim=-1)
        a_x = (Ft * heading).sum(-1)
        a_y = (Ft * lat).sum(-1)
        al = 1.0 - math.exp(-self.dt / self.tau_lt)
        self.a_lt = self.a_lt + al * (a_x - self.a_lt)
        self.a_lat = self.a_lat + al * (a_y - self.a_lat)
        vxh = (hub_v[..., :2].mean(1) * heading).sum(-1)
        drag = (-m * self.cd * vxh * torch.abs(vxh)).unsqueeze(-1) * heading
        vwi_end = g * vw.unsqueeze(-1) + (1.0 - self.gamma) * self.front * vx0
        if off is not None:
            vwi_end = vwi_end + off
        F3 = torch.cat([F, torch.zeros(self.n, 4, 1, device=self.device)], dim=-1)
        self.last = dict(fz=fz, fx=fxm, fy=fym, vwx=vx0, vwy=vy0, vwi=vwi_end, kx=torch.as_tensor(kx), cmd_d=cmd_d)
        return F3, vwi_end, drag

    def _open_diff(self, vwi, vwx, vwy, fz, kx, iters: int = 2):
        """Shift speed between the left and right wheel of each axle (mean kept) until their longitudinal forces are
        equal (open differential): Newton on u, wheel speeds (v_l + u / 2, v_r - u / 2)."""
        sgn = self._od_sgn
        u = torch.zeros(vwi.shape[0], 2, device=vwi.device)
        e = 0.02
        for _ in range(iters):
            v = vwi + sgn * u.repeat_interleave(2, dim=1)
            fx, _ = self.wheel_forces(v, vwx, vwy, fz, kx)
            fxe, _ = self.wheel_forces(v + e, vwx, vwy, fz, kx)
            dfx = (fxe - fx) / e
            res = fx[:, 0::2] - fx[:, 1::2]                             # left - right, per axle
            der = 0.5 * (dfx[:, 0::2] + dfx[:, 1::2])
            u = u - res / torch.clamp(der, min=1e-3)
        return vwi + sgn * u.repeat_interleave(2, dim=1)

    def _core_impl(self, cmd_d, vx0, vy0, g, e_x, e_y, perp, lever, fz, kx, vw, sp, integ, off=None):
        """The substep loop (pure tensors; compiled with ``tire_options["compile"]``): motor speed, PI, predictor, forces."""
        h = self.h
        d = self.d
        m = self.m
        dV = torch.zeros_like(vx0[:, :2])
        dR = torch.zeros_like(vx0[:, 0])
        F_sum = torch.zeros_like(e_x)
        eps = 0.05
        fc, fv = d["friction_coulomb_over_m"], d["friction_viscous_over_m"]
        mrot = d["wheel_inertia_over_m"] * self.kr ** 2
        cur = torch.zeros_like(vw)
        fxm = fym = torch.zeros_like(vx0)
        for _ in range(self.nsub):
            dv = dV.unsqueeze(1) + dR.view(-1, 1, 1) * perp             # predicted hub velocity change (N, 4, 2)
            vwx = vx0 + (dv * e_x).sum(-1)
            vwy = vy0 + (dv * e_y).sum(-1)
            if self.opt["drivetrain"] == "vesc":
                cur, sp, integ = self._pid(cmd_d, vw * self.kerpm, sp, integ, h)
            vwi = g * vw.unsqueeze(-1) + (1.0 - self.gamma) * self.front * vwx
            if off is not None:
                vwi = vwi + off
            if self.opt["diff"] == "open":
                vwi = self._open_diff(vwi, vwx, vwy, fz, kx)
            fx, fy = self.wheel_forces(vwi, vwx, vwy, fz, kx)
            fx2, fy2 = self.wheel_forces(vwi + eps * g, vwx, vwy, fz, kx)
            dfx, dfy = (fx2 - fx) / eps, (fy2 - fy) / eps
            if self.opt["drivetrain"] == "vesc":
                ftire = (g * fx).sum(-1) / m
                dft = (g * dfx).sum(-1) / m
                th = torch.tanh(vw / 0.05)
                fric = (fc * th + fv * vw) * self.kr
                dfric = (fv + fc / 0.05 * (1.0 - th * th)) * self.kr
                rhs = self._thrust(cur, vw) - ftire - fric
                w1 = vw + h * rhs / (mrot + h * (torch.clamp(dft, min=0.0) + dfric))
            else:
                w1 = cmd_d / self.kerpm
            wm = 0.5 * (vw + w1)
            fxm = fx + dfx * (wm - vw).unsqueeze(-1)
            fym = fy + dfy * (wm - vw).unsqueeze(-1)
            Fw = fxm.unsqueeze(-1) * e_x + fym.unsqueeze(-1) * e_y       # (N, 4, 2) world
            F_sum = F_sum + Fw
            if self.opt["predictor"]:
                Ft = Fw.sum(1)
                Mz = (lever[..., 0] * Fw[..., 1] - lever[..., 1] * Fw[..., 0]).sum(1)
                dV = dV + h * Ft / m
                dR = dR + h * Mz / self.Iz
            vw = w1
        return F_sum, vw, sp, integ, cur, fxm, fym

    def model_fz(self) -> torch.Tensor:
        """Normal loads of the fitted model (N, 4) [N]: axle load with the effective load-transfer height, halved."""
        p = self.p
        fzf = torch.clamp((G * p["lr"] - self.a_lt * p["h"]) / p["L"], min=0.05 * G) * self.m * 0.5
        fzr = torch.clamp((G * p["lf"] + self.a_lt * p["h"]) / p["L"], min=0.05 * G) * self.m * 0.5
        return torch.stack([fzf, fzf, fzr, fzr], dim=-1)

    def filter_fz(self, fz: torch.Tensor) -> torch.Tensor:
        """First-order low-pass of the measured loads (``fz_tau``; 0 = none). A NaN state (after a reset) restarts."""
        tau = float(self.opt["fz_tau"])
        if tau <= 0.0:
            return fz
        if self.fz_f is None:
            self.fz_f = fz.clone()
            return fz
        a = 1.0 - math.exp(-self.dt / tau)
        self.fz_f = torch.where(torch.isnan(self.fz_f), fz, self.fz_f + a * (fz - self.fz_f))
        return self.fz_f


def _spin_axis(q: torch.Tensor) -> torch.Tensor:
    """World direction of the body +y axis for xyzw quaternions (..., 4)."""
    x, y, z, w = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    return torch.stack([2.0 * (x * y - w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z + w * x)], dim=-1)


def _rotate(q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    xyz = q[..., :3]
    t = 2.0 * torch.cross(xyz, v, dim=-1)
    return v + q[..., 3:4] * t + torch.cross(xyz, t, dim=-1)


class PhysxTireAdapter:
    """Connects :class:`TireForces` to a RacingSim articulation: reads wheel states and loads, writes the wrenches
    and returns the wheel joint velocity targets. Wheel spin axis = wheel body +y (UNICORN_5 USD)."""

    WHEEL_BODIES = ("fl_wheel", "fr_wheel", "rl_wheel", "rr_wheel")
    CHASSIS_BODY = "base_link"

    def __init__(self, robot, car, num_envs: int, device, dt: float, options: dict | None, contact_sensor=None,
                 steer_ids=None):
        self.robot = robot
        self.car = car
        self.n = num_envs
        self.device = device
        self.sensor = contact_sensor
        self.steer_ids = steer_ids
        names = list(robot.body_names)
        self.wheel_bids = [names.index(b) for b in self.WHEEL_BODIES]
        self.base_bid = names.index(self.CHASSIS_BODY)
        self.body_ids = self.wheel_bids + [self.base_bid]
        import warp as wp

        self._body_ids_w = wp.array(self.body_ids, dtype=wp.int32, device=device)   # (not re-made from the list every step)
        # index tensors (indexing with a Python list copies it to the GPU every call, which a CUDA graph cannot capture)
        self._wheel_idx = torch.tensor(self.wheel_bids, device=device)
        self._steer_idx = torch.tensor(list(steer_ids), device=device) if steer_ids is not None else None
        self._unit_x = torch.tensor([1.0, 0.0, 0.0], device=device)
        self.forces = self.torques = None
        self.graph_reads = False          # tire_fast.GraphStep: PhysX reads happen in its refresh, not here
        self._jf_raw = None
        opts = dict(options or {})
        self.info = {}
        if dict(DEFAULT_OPTIONS, **opts)["mass_props"] == "fitted":
            self.info.update(self._fitted_mass_props(dict(DEFAULT_OPTIONS, **opts)))
        mass = _t(robot.data.body_mass).to(device)                       # (N, B)
        self.mass_b = mass
        self.m_total = mass.sum(-1)
        m = float(self.m_total[0])
        self.m_wheel = mass[:, self.wheel_bids]
        iz = self._yaw_inertia()
        self.info["yaw_inertia_usd" if "mass_props" not in self.info else "yaw_inertia_before_iz_over_m"] = iz
        target = float(dict(DEFAULT_OPTIONS, **opts)["iz_over_m"])
        if target > 0.0:
            # the fitted Iz/m is 0.0141 m^2; the USD car (inertia of base_link computed by PhysX from its colliders) has ~0.030
            inert = _t(robot.data.body_inertia).clone()
            inert[:, self.base_bid, 8] += target * m - iz
            robot.set_inertias_index(inertias=inert[:, [self.base_bid]].contiguous(), body_ids=[self.base_bid])
            iz = self._yaw_inertia()
        w = 0.5 * float(car.TRACK_WIDTH)
        self.tf = TireForces(num_envs, device, dt, opts, mass=m, yaw_inertia=iz, wheel_radius=car.WHEEL_RADIUS,
                             wheelbase=car.WHEELBASE, wheel_y=(w, -w, w, -w))
        self.fz_source = self.tf.opt["fz_source"]
        self._wrench = torch.compile(self._wrench_impl, dynamic=False) if self.tf.opt["compile"] == "step" else self._wrench_impl
        if self.fz_source == "contact":
            if contact_sensor is None:
                raise ValueError("fz_source 'contact' needs the wheel contact sensor")
            sn = list(contact_sensor.body_names)
            self.sensor_ids = [sn.index(b) for b in self.WHEEL_BODIES]
            self._sensor_idx = torch.tensor(self.sensor_ids, device=device)
        self.info.update(mass=m, yaw_inertia=iz, condition=self.tf.condition)

    def _fitted_mass_props(self, o: dict) -> dict:
        """``mass_props="fitted"``: change base_link's mass, centre of mass (x) and yaw inertia so that the whole car has the
        fitted model's mass, CG ratio and dynamic index (see :data:`MASS_PROPS`). Same change on every car (car 0's geometry)."""
        robot = self.robot
        d = robot.data
        p = load_tire_params(o["tire"], o["params_file"])
        import yaml

        with open(o["params_file"] or DEFAULT_PARAMS_FILE) as f:
            geo = (lambda y: (y["model"] if "model" in y else y)["geometry"])(yaml.safe_load(f))
        M = float(geo["mass"])
        k2_fit = float(geo["Iz_over_m"])
        b = self.base_bid
        mass = _t(d.body_mass).clone()
        m_usd = float(mass[0].sum())
        pos = _t(d.body_com_pos_w)[0].double()
        q = _t(d.body_link_quat_w)[0].double()
        lp = _t(d.body_link_pos_w)[0].double()
        # everything in car 0's base_link frame
        qb = q[b]
        qinv = torch.cat([-qb[:3], qb[3:4]])
        rel = lambda v: _rotate(qinv.expand(v.shape[0], 4), v - lp[b])
        com_b = rel(pos)                                                 # (B, 3) body COMs in the base_link frame
        hub = com_b[self.wheel_bids]
        x_f, x_r = float(hub[:2, 0].mean()), float(hub[2:, 0].mean())
        L = x_f - x_r
        x_t = x_r + L * p["lr"] / p["L"]                                 # target CG x: fitted lr / L ahead of the rear axle
        m0 = mass[0].double()
        others = [i for i in range(m0.shape[0]) if i != b]
        mb_new = M - float(m0[others].sum())
        if mb_new <= 0.0:
            raise ValueError(f"mass_props fitted: base_link mass would be {mb_new:.3f} kg")
        xb_new = (M * x_t - float((m0[others] * com_b[others, 0]).sum())) / mb_new
        # COM of base_link in its own link frame: shift its x by the change in the base_link frame
        coms = _t(d.body_com_pose_b).clone()
        dx = xb_new - float(com_b[b, 0])
        coms[:, b, 0] += dx
        mass[:, b] = mb_new
        robot.set_masses_index(masses=mass[:, [b]].contiguous(), body_ids=[b])
        robot.set_coms_index(coms=coms[:, [b]].contiguous(), body_ids=[b])
        ab = (x_f - x_t) * (x_t - x_r)
        k2 = k2_fit / (p["lf"] * p["lr"]) * ab                           # keep Iz / (m lf lr)
        self.mass_b = _t(d.body_mass).to(self.device)
        iz_now = self._yaw_inertia()
        inert = _t(d.body_inertia).clone()
        inert[:, b, 8] += k2 * M - iz_now
        if float(inert[0, b, 8]) <= 0.0:
            raise ValueError("mass_props fitted: base_link yaw inertia would be <= 0")
        robot.set_inertias_index(inertias=inert[:, [b]].contiguous(), body_ids=[b])
        self.mass_b = _t(d.body_mass).to(self.device)
        return dict(mass_props="fitted", mass_usd=m_usd, cg_x_target_from_rear_axle=x_t - x_r, wheelbase_usd=L,
                    base_link_com_dx=dx, base_link_mass=mb_new, iz_over_m_target=k2, yaw_inertia_after=self._yaw_inertia())

    def _yaw_inertia(self) -> float:
        """Yaw inertia of the whole car about its centre of mass from the PhysX bodies (car 0) [kg m^2]."""
        d = self.robot.data
        m = self.mass_b[0]
        pos = _t(d.body_com_pos_w)[0].to(self.device)
        q = _t(d.body_link_quat_w)[0].to(self.device)
        inert = _t(d.body_inertia)[0].to(self.device).reshape(-1, 3, 3)
        com = (m.unsqueeze(-1) * pos).sum(0) / m.sum()
        # zz of R I R^T: e_z^T R I R^T e_z = (R^T e_z)^T I (R^T e_z)
        ez = torch.zeros_like(pos)
        ez[:, 2] = 1.0
        qi = torch.cat([-q[:, :3], q[:, 3:4]], dim=-1)
        u = _rotate(qi, ez)
        izz = torch.einsum("bi,bij,bj->b", u, inert, u)
        dxy = pos[:, :2] - com[:2]
        return float((izz + m * (dxy * dxy).sum(-1)).sum())

    def reset(self, env_ids=None) -> None:
        self.tf.reset(env_ids)

    def set_tire(self, tire: str) -> None:
        """Switch every car to another tire set (normal / slick / taped); the drivetrain state starts from rest."""
        o = dict(self.tf.opt, tire=tire)
        self.tf = TireForces(self.n, self.device, self.tf.dt, o, mass=self.tf.m, yaw_inertia=self.tf.Iz, wheel_radius=self.tf.R,
                             wheelbase=self.tf.Lk, wheel_y=tuple(float(v) for v in self.tf.wheel_y))
        self.info["condition"] = self.tf.condition

    def measured_fz(self) -> torch.Tensor:
        """Normal load of each wheel (N, 4) [N] from the configured source (last physics step)."""
        src = self.fz_source
        if src == "contact":
            f = _t(self.sensor.data.net_forces_w)[:, self._sensor_idx]
            return f[..., 2]
        if src == "joint":
            return self.joint_fz()
        return self.tf.model_fz()

    def contact_fz(self) -> torch.Tensor | None:
        if self.sensor is None:
            return None
        return _t(self.sensor.data.net_forces_w)[:, self.sensor_ids][..., 2]

    def refresh_joint_force(self) -> torch.Tensor:
        """Read the PhysX incoming joint forces of the links (N * B, 6) (kept for :meth:`joint_fz`)."""
        import warp as wp

        self._jf_raw = wp.to_torch(self.robot.root_view.get_link_incoming_joint_force())
        return self._jf_raw

    def joint_fz(self) -> torch.Tensor:
        """Wheel load from the wheel joint's reaction force (child-side joint frame = wheel body frame) and the wheel's
        weight: the joint force on the wheel holds it down, Fz = m_w g - F_joint,z (quasi-static, vertical wheel
        acceleration neglected)."""
        raw = (self._jf_raw if self.graph_reads else self.refresh_joint_force()).reshape(self.n, -1, 6)
        fj = raw[:, self._wheel_idx, :3].to(self.device)
        q = _t(self.robot.data.body_link_quat_w)[:, self._wheel_idx]
        fw = _rotate(q, fj)
        return self.m_wheel * G - fw[..., 2]

    def apply(self, cmd_speed: torch.Tensor) -> torch.Tensor:
        """Compute and write this physics step's tire wrenches; return the wheel joint velocity targets (N, 4)."""
        wheel = self.compute_wrench(cmd_speed)
        self.write_wrench()
        return wheel

    def compute_wrench(self, cmd_speed: torch.Tensor) -> torch.Tensor:
        """This physics step's tire wrenches (kept in :attr:`forces`, :attr:`torques`: (N, 5, 3), four wheels and the
        chassis, world frame) and the wheel joint velocity targets (N, 4), returned. Pure tensor maths on the
        articulation's data (no writes to the simulation; the CUDA-graph step of ``tire_fast.py`` replays it)."""
        d = self.robot.data
        fz = self.tf.filter_fz(self.measured_fz())
        forces, torques, wheel = self._wrench(cmd_speed, _t(d.body_com_pos_w), _t(d.body_com_lin_vel_w), _t(d.body_link_quat_w),
                                              _t(d.joint_pos), _t(d.root_link_quat_w), fz)
        self.forces, self.torques = forces, torques
        self.last_fz = fz
        return wheel

    def _wrench_impl(self, cmd_speed, pos_b, vel_b, quat_b, joint_pos, qb, fz):
        """:meth:`compute_wrench` on tensors (compiled whole with ``tire_options["compile"] = "step"``)."""
        hub_p = pos_b[:, self._wheel_idx]
        hub_v = vel_b[:, self._wheel_idx]
        q = quat_b[:, self._wheel_idx]
        a = _spin_axis(q)                                               # (N, 4, 3)
        nz = torch.zeros_like(a)
        nz[..., 2] = 1.0
        ex = torch.cross(a, nz, dim=-1)
        ex = ex / torch.clamp(torch.linalg.norm(ex, dim=-1, keepdim=True), min=1e-6)
        ey = torch.cross(nz, ex, dim=-1)
        com = (self.mass_b.unsqueeze(-1) * pos_b).sum(1) / self.m_total.unsqueeze(-1)   # (N, 3)
        pc = hub_p.clone()
        pc[..., 2] = 0.0                                                # contact point on the ground plane z = 0
        lever = (pc - com.unsqueeze(1))[..., :2]
        jp = joint_pos[:, self._steer_idx]
        tl, tr = torch.tan(jp[:, 0]), torch.tan(jp[:, 1])
        den = tl + tr
        delta = torch.atan(torch.where(torch.abs(den) > 1e-9, 2.0 * tl * tr / torch.where(torch.abs(den) > 1e-9, den, torch.ones_like(den)), torch.zeros_like(den)))
        hx = _rotate(qb, self._unit_x.expand(qb.shape[0], 3))[:, :2]
        hx = hx / torch.clamp(torch.linalg.norm(hx, dim=-1, keepdim=True), min=1e-6)
        # wheel heading forward whatever way the wheel body's +y points
        fwd = torch.where((ex[..., :2] * hx.unsqueeze(1)).sum(-1, keepdim=True) < 0.0, -1.0, 1.0)
        ex = ex * fwd
        ey = ey * fwd
        F, vwi, drag = self.tf.compute(cmd_speed, hub_v, ex, ey, lever, fz, delta, hx)
        # wrench at the wheel centres: the force at the contact point, minus its moment about the spin axis, which
        # goes to the chassis (drivetrain reaction)
        r = pc - hub_p
        tau = torch.cross(r, F, dim=-1)
        spin = (tau * a).sum(-1, keepdim=True) * a
        forces = torch.zeros(self.n, 5, 3, device=self.device)
        torques = torch.zeros(self.n, 5, 3, device=self.device)
        forces[:, :4] = F
        torques[:, :4] = tau - spin
        forces[:, 4, :2] = drag
        torques[:, 4] = spin.sum(1)
        return forces, torques, vwi / self.car.WHEEL_RADIUS

    def write_wrench(self) -> None:
        """Write the wrenches of the last :meth:`compute_wrench` to the articulation (applied at the next physics step)."""
        self.robot.instantaneous_wrench_composer.set_forces_and_torques_index(
            forces=self.forces, torques=self.torques, body_ids=self._body_ids_w, is_global=True
        )


def _t(x):
    return x.torch if hasattr(x, "torch") else x


def physx_ground_friction(options: dict | None) -> tuple[float, float]:
    """Ground friction (static, dynamic) of the PhysX contacts with O3 (the tire material combines by multiplying)."""
    f = float(dict(DEFAULT_OPTIONS, **(options or {}))["physx_friction"])
    return (f, f)


__all__ = ["TIRE_MODELS", "FZ_SOURCES", "FZ_SPLITS", "DRIVETRAINS", "DIFFS", "DEFAULT_OPTIONS", "DEFAULT_PARAMS_FILE", "TireForces",
           "PhysxTireAdapter", "load_tire_params", "physx_ground_friction"]


# ---------------------------------------------------------------------------------------------------------------------- RacingSim hooks
CHASSIS: tuple[str, ...] = ("dw", "light", "carbon")
""":attr:`RacingSimCfg.chassis` values: ``"dw"`` the SRC_dw double-wishbone car (``UNICORN_5``, the default), ``"light"`` the
SRC_simple slider chassis (``UNICORN_light``), ``"carbon"`` the carbon-plate car (``UNICORN_carbon``, 2026-11-25)."""


def car_module(chassis: str = "dw"):
    """Vehicle module of :attr:`RacingSimCfg.chassis`."""
    if chassis == "dw":
        from unicorn_sim.vehicles import UNICORN_5 as car
    elif chassis == "light":
        from unicorn_sim.vehicles import UNICORN_light as car
    elif chassis == "carbon":
        from unicorn_sim.vehicles import UNICORN_carbon as car
    else:
        raise ValueError(f"chassis must be one of {CHASSIS}, got {chassis!r}")
    return car


def scene_members(cfg, members: dict, robot_ns: str) -> None:
    """With ``cfg.tire_model``: ground friction near zero (combined by multiplying, so the wheels' own material does not
    matter), and for ``fz_source="contact"`` contact reporting on the robot plus a contact sensor on the four wheels."""
    if not cfg.tire_model:
        return
    if cfg.tire_model not in TIRE_MODELS:
        raise ValueError(f"tire_model must be one of {TIRE_MODELS}, got {cfg.tire_model!r}")
    from isaaclab.utils import replace

    f = physx_ground_friction(cfg.tire_options)
    g = members["ground"]
    mat = replace(g.spawn.physics_material, static_friction=f[0], dynamic_friction=f[1], friction_combine_mode="multiply")
    members["ground"] = replace(g, spawn=replace(g.spawn, physics_material=mat))
    if dict(DEFAULT_OPTIONS, **cfg.tire_options)["fz_source"] == "contact":
        from isaaclab.sensors import ContactSensorCfg

        r = members["robot"]
        members["robot"] = replace(r, spawn=replace(r.spawn, activate_contact_sensors=True))
        members["wheel_contact"] = ContactSensorCfg(prim_path=f"{robot_ns}/[fr][lr]_wheel", update_period=0.0)  # bodies, not joints/fl_wheel


def make_graph_step(rs):
    """The CUDA-graph step of :attr:`RacingSimCfg.tire_options` ``cuda_graph`` (``tire_fast.GraphStep``), or None."""
    from unicorn_sim.sim.tire_fast import make_graph_step as make

    return make(rs)


def make_adapter(rs) -> PhysxTireAdapter | None:
    """The O3 adapter of a started RacingSim, or None without ``tire_model``."""
    cfg = rs.cfg
    if not cfg.tire_model:
        return None
    if cfg.dynamics != "physx":
        raise ValueError("tire_model needs dynamics='physx'")
    sensor = rs.scene["wheel_contact"] if "wheel_contact" in rs.scene.keys() else None
    return PhysxTireAdapter(rs.robot, rs.car, rs.num_envs, rs.device, rs.dt, cfg.tire_options, sensor, rs._steer_ids)
