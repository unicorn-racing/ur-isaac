# O3 in slip and in closed loop: what was wrong and the variant F (2026-11-23, stream S4)

Results, tools, logs: `<lab results>/2026-11-23-s4-slip/` (`README.md` there has every table).
Code: `unicorn_sim/sim/tire_forces.py` (new options), `unicorn_sim/sim/steer_actuator.py` (new),
hooks in `racing_sim.py`, `scripts/ros2_sim.py --steer-actuator`, harness `run_validate.py --steer-actuator`,
diagnosis `scripts/slip/diag_windows.py`, `scripts/slip/probe_steer.py`. All defaults are unchanged bit for bit (checked:
harness w2 + h1115 GPU with `--heading-legacy` identical to `o3-fast/harness/merged_default_b4b1797`, max |diff| 0;
`f110_demo.py` trace `64d3aba5…`; `ros2_sim.py --tire-model pacejka` 10 s trace `fd1fb230…` = b4b1797).

## 1. What was wrong (held-out normal-tire slip runs, harness traces against the numpy model on the same windows)

O3 default on `donut_normal_2` drifts 2.12 m at 1 s (numpy 0.54); yaw rate RMSE 3.4 rad/s (numpy 0.87). Three causes, in
order of size:

1. **Left/right wheel-speed split (`diff="slip"`) at large yaw rate: a bug.** Each wheel's share of the axle speed is its
   hub's ground speed along its heading divided by the axle's mean hub speed. In a donut the two hubs of an axle can move in
   opposite directions along their headings (yaw about a point between them) while the mean is just above the 0.3 m/s
   threshold: the ratios become unbounded and of opposite sign. Seen: front wheels driven at −9 and +19 m/s with the motor at
   6 m/s, a large spurious yaw moment, and the drivetrain dragged down by the reaction. New `diff="offset"`: each wheel at the
   axle speed plus its hub's offset from the axle mean (`vw + vx0_i − mean`), i.e. equal slip velocity on both wheels;
   bounded, and equal to `slip` to second order when both hubs move the same way. (`split_clamp=True` only bounds the ratio
   to [0, 2]; it does not help: harness unchanged.)
2. **Per-wheel contact loads.** With `fz_source="contact"` each wheel gets its own PhysX contact force. In donuts that force
   chatters from step to step (period 2-3 steps, sum of the four 2-78 N around 41 N; the chassis roll and pitch are smooth),
   and the outer wheels carry ~3× the inner ones. With the per-wheel model `Fx_i ∝ Fz_i`, the outer wheels push harder: a
   yaw moment from the longitudinal forces (|Mz| 2.3 N m on average in donut windows, more than the lateral forces' 2.0 N m)
   that the fitted single-track model does not have; O3 spun up to 8 rad/s where the real car held 3.4. A 20 ms low-pass does
   nothing (the effect is the mean split, not the chatter). Per axle (`fz_split="axle"`) or the fitted loads
   (`fz_source="model"`) remove it.
3. **Chassis mass properties.** The USD car: 4.23 kg, CG 0.147 m behind the front axle of 0.344 m (57 % front load), Iz/m
   0.030 m² (dynamic index Iz/(m a b) 1.04). The fit: 4.8 kg, 51.9 % front, index 0.519. New `mass_props="fitted"` changes
   only base_link (mass, COM x, yaw inertia) so that the whole car has the fitted mass, CG ratio and dynamic index (Iz/m
   0.01534 m² on the USD wheelbase). Alone it does not help (the bugs above dominate); with them it is what makes the fitted
   loads (`fz_source="model"`, lf/lr and h of the fit) consistent with the chassis.
4. **Steering actuator** (smaller in the harness, large in closed loop, section 3): the harness and the stack drive the PhysX
   steering drive directly (about a 75 ms first-order lag, t50 50 ms / t90 170 ms, 4 Hz sine amplitude 0.47 of the command);
   the real servo is 54.5 ms dead time + 10.4 ms lag + 21.1 rad/s rate limit (t50 55 / t90 70 ms, amplitude 0.97).
   `RacingSimCfg.steer_actuator="fitted"` puts that servo in front of a stiff drive (10000 N m/rad, 20 N m s/rad): the
   joint follows the fitted servo within 3 mrad RMS on 0.3 rad steps and 2 mrad on 4 Hz sines (GPU and CPU, 0-4 m/s,
   `scripts/slip/probe_steer.py`). The harness backend seeds the servo's history at every state write.

Not changed: the bicycle steering limit `MAX_STEER` 0.45 rad (the real car reaches −0.49 rad at the servo limit; donut windows
saturate there), load sensitivity (not identified), roll/load transfer as tire inputs (O3 F uses the fit's loads).

## 2. Variant F and the harness (w2 + h1115, GPU, fixed heading, 256 cars)

F = `tire_options = {diff: offset, fz_source: model, mass_props: fitted}` + `steer_actuator = "fitted"`
(`ros2_sim.py --tire-model pacejka --tire-options substeps=1,diff=offset,fz_source=model,mass_props=fitted --steer-actuator fitted`).

| setting | w2 grip 1 s | w2 slip 1 s | grip taped / normal / slick | slip taped / normal / slick | h1115 grip 1 / 2 s | h1115 slip 1 / 2 s |
|---|---|---|---|---|---|---|
| fitted model (numpy) | 0.102 | 0.229 | 0.081 / 0.134 / 0.075 | 0.140 / 0.434 / 0.187 | 0.124 / 0.332 | 0.441 / 1.247 |
| O3 default | 0.166 | 0.486 | 0.123 / 0.251 / 0.083 | 0.220 / 1.005 / 0.431 | 0.227 / 0.605 | 0.926 / 2.161 |
| O3 F | **0.110** | **0.231** | 0.086 / 0.145 / 0.081 | 0.142 / 0.419 / 0.201 | 0.131 / 0.331 | 0.398 / 1.305 |
| O3 F, substeps 1 | 0.108 | 0.231 | 0.086 / 0.142 / 0.080 | 0.141 / 0.421 / 0.200 | 0.129 / 0.328 | 0.401 / 1.315 |

F passes the plan line (0.15 / 0.35 m) and is within 8 % (grip) / 1 % (slip) of the fitted model. Ablation on the normal
runs and the intermediate variants (`fz_split=axle`, `diff=offset` with contact loads, which keep PhysX's own load transfer):
results `ablation_normal_runs.md`, `harness_table.md`.

**Limit of F:** `fz_source="model"` gives each wheel the fitted axle load whether or not it touches the ground: a wheel in the
air (jumps, kerbs, a car on its side, wall hits that lift it) still gets tire forces. For those cases use
`diff=offset,fz_split=axle` (contact loads per axle; w2 0.135 / 0.284 with the servo, `harness_table.md`).

## 3. Closed loop, hall, fast level (Rust stack, CPU PhysX, 3 runs each; `compare_closedloop.py`)

| car | lap [s] | cross-track RMS vs real path [m] | 2.0 m/s fallback | steer at 0.53 limit |
|---|---|---|---|---|
| real car | 10.45 ± 0.03 | 0.027 (floor) | 3 % | 0 % |
| (i) O3 as before (`--command-map car`) | 11.44 ± 0.05 | 0.136 | 17 % | 3.1 % |
| (ii) + fitted servo | 11.15 ± 0.07 | 0.121 | 10 % | 1.1 % |
| (iii) no command map | 11.00 ± 0.00 | 0.205 | 0 % | 0 % |
| (iv) servo, no command map | 10.97 ± 0.01 | 0.197 | 0 % | 0 % |
| **F + command map** | **10.61 ± 0.03** | **0.076** | 2 % | 0 % |
| F, no command map | 10.94 ± 0.00 | 0.185 | 0 % | 0 % |

The command map is right (without it the car is 8.7 % slower than the real one at the same command and takes another line);
the servo dead time and the slip fixes together bring the lap within 1.5 % and the path within 8 cm of the real car's.

## 4. Default `diff` changed to `offset` (2026-11-24)

`tire_options["diff"]` now defaults to `"offset"` (was `"slip"`, the bug of section 1). Only `tire_model="pacejka"` without
an explicit `diff` changes. Checked (lab results `2026-11-24-asym-track/o3_default/`):

- `--o3 F` (gives `diff=offset` itself) and RacingSim without `tire_model`: `ros2_sim.py` 10 s traces (hall_oval_v1, follower
  2 m/s, sim time, seed 1) bit-identical before/after (sha256 `e292e163…` and `9e84779b…`); `--tire-model pacejka` with the
  defaults changes (`f5ce5d54…` -> `5b4c6d96…`).
- Harness (`run_validate.py --backend physx_tires --suspension real`, GPU, 256 cars, w2 + h1115), O3 defaults before -> after:

| | w2 grip pos 1 s / 2 s [m] | w2 slip pos 1 s / 2 s [m] | h1115 grip pos 1 / 2 s | h1115 slip pos 1 / 2 s | h1115 slip yaw-rate RMSE 1 / 2 s [rad/s] |
|---|---|---|---|---|---|
| `diff=slip` (before) | 0.166 / 0.527 | 0.486 / 1.600 | 0.227 / 0.605 | 0.926 / 2.161 | 1.85 / 2.22 |
| `diff=offset` (now) | 0.161 / 0.483 | 0.420 / 1.460 | 0.219 / 0.563 | 0.792 / 1.896 | 2.64 / 4.71 |

  Grip gets better everywhere (position, heading, velocities), slip position and velocities get better, but in slip windows
  the heading and yaw-rate errors at 1-2 s get worse (w2 slip heading at 2 s 93 -> 125 deg, h1115 slip yaw-rate RMSE at 2 s +112 %): with
  the per-wheel contact loads still on (`fz_source="contact"`, cause 2 of section 1), the bounded split no longer drags the
  car and it spins up further. Use variant F (or `diff=offset,fz_split=axle`) for slip; the bare default is not a slip model.
