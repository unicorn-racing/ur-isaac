# O3: the PhysX car with the fitted tire model (2026-11-23)

`RacingSimCfg(tire_model="pacejka", tire_options={...})`, code `unicorn_sim/sim/tire_forces.py`.
Results and tools: `<lab results>/2026-11-23-o3-tires/` (`summary.md` there has the tables).
Plan: `plan-sim-realism.md` 4.3 (O3) and 4.4.

PhysX keeps the chassis, the suspension (`--suspension real`), the steering joints, the collisions and the normal load.
The ground friction under the PhysX contacts is 0 (combine mode `multiply`, so the tire material's 2.0 does not matter). The
forces in the ground plane come from the fitted single-track model (`sysid/out/vehicle_params_v2.yaml`, final model F),
applied per wheel as external forces every physics step. The default (`tire_model=""`) is unchanged bit for bit (checked:
the 2026-11-15 physx probe, stock and real, gives identical arrays on `isaaclab3` 37c060b and on this branch).

## 1. What runs every physics step

| piece | how |
|---|---|
| normal load `Fz_i` | `fz_source`: `contact` (contact sensor on the four wheels, net force z; default), `joint` (wheel joint reaction + wheel weight), `model` (fitted axle load with h = 0.013 m, halved). Contact and joint are those of the previous physics step; at rest they agree to 0.001 N and sum to m g within 0.04 % |
| slip | hub velocity in the wheel frame (heading = wheel body spin axis x ground normal, so the steering joints' actual angles, toe and camber changes count); `vn = sqrt(max(vw², vwx²) + v_eps²)`, `sx = kx' (vw - vwx)/vn`, `sy = -vwy/vn` (the fit's formula, `v_eps` = 1 m/s) |
| force | `(Fx, Fy)_i = Fz_i · mu(s_i) · (sx, sy)/s`, front wheels with the front (B, C, D, E), rear with the rear; `kx' = kx / (1 + (a_y/a0)²)` (the fit's open-diff term, a_y low-passed 50 ms) |
| application | at the contact point (hub projected on z = 0) on the wheel body; the moment about the spin axis (`-Fx r`) is taken off the wheel and put on the chassis (the drivetrain's reaction); the wheel spin is integrated here and the PhysX wheel joints only follow it (velocity targets) |
| drivetrain | A2 of the fit: speed command × ERPM per m/s (tire set) → delay 6.3 ms → setpoint ramp → PI with current limits → current → thrust; one motor speed `vw` with the fitted rotating inertia and friction; reaction `Σ g_i Fx_i`; linearly implicit Euler (as the fit) |
| wheel speeds | axle mean = `vw` (front and rear geared together, the fit's front coupling γ = 0.944 kept); left/right by `diff` (below) |
| aero drag | `m cd vx|vx|` on the chassis |
| substeps | `substeps` tire steps per physics step (default 4); in each the motor speed, the PI and a planar rigid-body predictor of the chassis (PhysX mass and yaw inertia) advance; the mean force is applied |

Options (`tire_options`): `tire` normal / slick / taped, `substeps`, `fz_source`, `fz_tau` (low-pass of Fz), `diff`
(`offset` default since 2026-11-24, before `slip`; `open`, `kinematic`), `predictor`, `front_coupling`, `open_diff`, `aero_drag`, `drivetrain` (`vesc`,
`ideal`), `physx_friction`, `iz_over_m` (> 0 changes the chassis yaw inertia; 0 = the USD's), `params_file`.
Added 2026-11-23 (stream S4, `docs/o3_slip.md`): `diff=offset` (additive left/right split, bounded at any yaw rate),
`fz_split` (`wheel` / `axle`), `mass_props` (`usd` / `fitted`), `split_clamp`; and `RacingSimCfg.steer_actuator="fitted"`
(the fitted servo in front of a stiff steering drive). Recommended O3 for slip / closed loop: variant F in `docs/o3_slip.md`.
Speed (GPU): `cuda_graph=True` (one CUDA-graph replay per step, results identical) and `compile=True` (float
rounding only); see `docs/o3_fast.md`.
`RacingSimCfg.chassis = "light"` selects the SRC_simple slider chassis (`UNICORN_light`, section 4).

## 2. From per axle to per wheel

The fit is a single-track model: one wheel per axle at the axle centre, forces per unit mass, `f_axle = (Fz_axle/m) mu(s_axle)`.
O3 has four wheels with their own loads, slips and steering angles. What carries over and what does not:

**Load.** Per wheel `F_i = Fz_i mu(s_i)`. The fitted curve is per unit load, so the per-wheel force is linear in `Fz_i`:
**the per-wheel model has no load sensitivity.** With equal slips on the two wheels of an axle, the axle force is
`(Fz_l + Fz_r) mu(s)`, exactly the fitted axle force for the same axle load whatever the left/right split. The data cannot
say more: load sensitivity is not identified (`sysid/README.md` section 5: the effective load-transfer height goes to
0.010-0.015 m; the bootstrap leaves h at cv 0.29 and the normal-tire front/rear friction split at corr +0.96,
`results/2026-11-23-dynamics-offline/bootstrap_tables.md`). A real tire loses friction coefficient with load, so lateral load
transfer lowers the axle's capacity; O3 cannot show that until load sensitivity is measured (plan 7.4: per-wheel weights,
circles at several speeds). Consequence: in O3 the roll-stiffness split front/rear does not change the handling balance,
except through the small per-wheel slip differences below.

**Ackermann geometry and track width.** The front wheels steer to their Ackermann angles (the PhysX steering joints), the
wheels sit at ±track/2, and each wheel's slip uses its own hub velocity. With equal loads this changes the axle forces by
≤ 1 % against the fitted axle force at the same state (table, case C). The yaw moment of the four wheels differs by < 2 %
of the rear axle's moment.

**Wheel speeds and the differential.** The real car has no centre differential (the fit's front coupling γ ≈ 1) and open
differentials front and rear. Three splits of an axle's mean speed between its two wheels were tried:
- `slip` (default): in proportion to each wheel's ground speed along its heading. Both wheels of an axle then have the same
  longitudinal slip, which is what the one-wheel axle of the fit has. The fit's open-diff term `a0` stays on: it is the fit's
  stand-in for the inner wheel spinning.
- `open`: equal longitudinal force on the two wheels (an open differential), two Newton steps per substep.
- `kinematic`: the no-slip Ackermann ratios of the steering angle. **Wrong when the car slips**: an understeering car turns
  less than its steering angle says, so this split drives the outer wheels and brakes the inner ones, a yaw moment the car
  does not have (planar check: K falls from 0.0166 to 0.0097; at fixed states the yaw moment is off by 0.8 of the rear
  axle's moment, case E).

**Numerical check** (`tools/axle_transfer.py`): at the fitted model's own steady circles (normal tires, a_y 0.9-4.9 m/s²),
the fitted axle forces against the sum of the per-wheel forces at the same state, i.e. the same axle slip:

| case | front Fy / fitted | rear Fy / fitted | yaw moment change / rear-axle moment (median) |
|---|---|---|---|
| A track 0, parallel steer, equal loads | 1.000 (identity) | 1.000 | 0.000 |
| B track 0.26 m, parallel steer, equal loads | 0.993-1.000 | 1.000-1.004 | -0.002 |
| C B + Ackermann angles (what O3 does, `slip` split) | 1.000-1.009 | 1.000-1.004 | +0.008 |
| D C + the PhysX car's lateral load transfer (front 4.3 %, rear 8.9 % per m/s² of a_y) | 0.989-1.000 | 0.981-0.999 | +0.024 |
| E C with the `kinematic` split | 0.994-0.998 | 0.980-0.997 | +0.83 |

So the per-axle values hold per wheel to about 1-2 % in steady cornering, as long as the wheel-speed split follows the actual
motion. The dynamic check, a planar 4-wheel car integrated at the physics step against the fitted model on the same
circles (`tools/planar_check.py`, results `planar/`): understeer gradient K with track 0 and parallel steer 0.0166 (model
0.0166, identical yaw-rate ratios to 0.001); with track 0.26 m and Ackermann 0.0154 (`slip`) / 0.0155 (`open`) / 0.0097
(`kinematic`); with `open` and lateral load transfer (h 5 cm) 0.0171. Near saturation (slick, taped: the fitted curves
saturate above 2-3 m/s²) the per-wheel car departs more (K fitted over the whole grid 0.034 vs 0.021 slick).

## 3. Results (2026-11-23; tables `results/2026-11-23-o3-tires/tables.md`)

Normal tires, CPU PhysX, dt 5 ms, `--suspension real`, SRC_dw car:

| | real car | fitted model | PhysX `real` | O3 |
|---|---|---|---|---|
| understeer gradient K [rad/(m/s²)] | 0.010-0.016 | 0.0167 | 0.0006 | 0.0149 |
| rear slip at a_y 3.5-4.5 m/s² [deg] | 3.4 | 3.8 | 0 | 4.0-4.1 |
| roll gain [deg/(m/s²)] | 0.14-0.20 | – | 0.204 | 0.203 |
| launch: RMS speed / wheel speed vs the fitted drivetrain [m/s] | – | – | 0.17-0.28 / 0.28-0.55 | 0.032-0.034 / 0.034-0.037 |
| replay, `w2` 1 s drift grip / slip [m] (GPU) | floor 0.024 / 0.060 | 0.172 / 0.262 | 0.602 / 1.192 | 0.214 / 0.500 |

Solver: K 0.0144-0.0152 over dt 5 / 2 ms, 1 / 4 / 10 substeps, 4/0-16/4 iterations, Fz contact / joint; 1 substep is
enough (`substeps=1` recommended; replay 0.213 vs 0.214). Roll gain is 0.165 at dt 2 ms (suspension `real` was calibrated
at 5 ms). `compile=True` (torch.compile of the substep loop) gives the same K and cuts the tire cost per step.
Slick / taped: O3 follows the fitted sets (K 0.0073 / 0.0112 on the steady circles), which do not match the real car's
slick (near-neutral) and taped (0.030-0.042) gradients well; that is the fit's limit, not O3's.

`ros2_sim.py --tire-model pacejka [--tire normal|slick|taped] [--tire-options substeps=1] [--chassis light]`; the
validation harness: `run_validate.py --backend physx_tires [--chassis light] [--tire-options ...]` (the tire set follows each
window's run).

## 4. The light chassis

`UNICORN_light` (`RacingSimCfg.chassis="light"`, `unicorn_sim/vehicles/UNICORN_light.py`): `<assets>/car/chassis/SRX/SRC_simple.usd`
(the lab's 2026-05-04 backup of the light chassis; the older `UNICORN_2.usd` of the lab base, whose docstring says SRC_simple,
is an SRC_dw double-wishbone car, 27 bodies, the same as UNICORN_5's chassis). 11 bodies: base_link, a
vertical slider per corner, front steering bodies, four wheels. The USD has no joint drives, so `apply_suspension("real")`
(the only suspension of this chassis) authors a spring/damper drive on the sliders and an angular drive on the steering
joints; without them the actuators' gains do nothing (the steering joints ran to their ±30° stops and the chassis rested on
its body colliders). Slider spring 300 N/m, damper 15 N s/m, preload targets written every step. No camera prim; the ray
casters and the IMU work. Mass 3.75 kg (SRC_dw car with sensors 4.23 kg), track 0.304 m.
