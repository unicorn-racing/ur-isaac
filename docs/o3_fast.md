# O3 throughput: CUDA-graph step (2026-11-23)

`RacingSimCfg(tire_model="pacejka", tire_options={"cuda_graph": True, "compile": True})`, code
`ur_isaac/sim/tire_fast.py` (+ hooks in `tire_forces.py`, `racing_sim.py`).
Results, tools and logs: `<lab results>/2026-11-23-o3-fast/` (`bench_table.md`,
`throughput.png`, `prof/`, `harness/`, `probes/`, `bitid/`).

## 1. Where the time went (64 cars, SRC_dw, sensors off, dt 5 ms, quiet RTX 4080 SUPER)

Host time per step of each piece (`tools/prof_step.py --mode cpu`; `prof/p_px_dw_64`, `prof/q_o3dw64_cpu`, `prof/q2_gc_cpu`):

| piece | PhysX friction | O3 before | O3 graph + compile |
|---|---|---|---|
| tire maths (`TireForces.compute`, 4 substeps) | – | 3.19 ms | in the graph |
| wheel geometry, Fz read, wrench write | – | 1.08 ms | refresh 0.18 + write 0.33 ms |
| steering split, anti-roll bars, joint-target writes | 0.68 ms | 0.76 ms | (in the two lines above) |
| `write_data_to_sim` (wrench composer, DC-motor actuator) | 0.09 ms | 0.21 ms | 0.17 ms |
| PhysX step (simulate + fetch) | 1.92 ms | 1.98 ms | 1.88 ms |
| `scene.update` (contact sensor with O3) | 0.07 ms | 0.20 ms | 0.15 ms |
| wheel odometry (`_integrate_wheel_odom`) | 0.14 ms | 0.17 ms | 0.13 ms |
| **step** | **2.93 ms** | **7.65 ms** | **2.90 ms** |

At 256 cars (`prof/p_*_256.json`) the pieces are the same within 0.1 ms: O3 before 6.86 ms, O3 graph + compile 2.86 ms,
PhysX friction 2.90 ms per step (dw); light 5.71 / 1.70 / 1.69 ms (PhysX step 0.87 ms). Per step (torch profiler, 64 dw):
eager O3 about 960 torch kernel launches and 29 `cudaStreamSynchronize`; O3 graph + compile 32 torch kernel launches + 1 graph launch, 19
`cudaStreamSynchronize` (PhysX tensor reads; PhysX friction alone: 6), no `.item()` (the eager O3 step had 2 per step; their source was not traced).

The eager O3 step launched about 950 small torch kernels from Python (torch profiler: 946 kernels, 1.1 ms GPU time, about
5 ms of launch overhead). The tire maths themselves are cheap on the GPU. The PhysX step at 64 dw cars is about 1.75 ms of
GPU kernels (215 kernels; the articulation solver dominates) and hardly grows with the number of cars up to 256. No
`.item()`, `.cpu()` or numpy in the O3 step (`.cpu()` appears only with `imu_noise` and `scan_sweep`, both off here).

## 2. What changed

| change | option | results |
|---|---|---|
| `_physx_targets` (steering split, anti-roll bars, O3 tire maths and wrench) captured once into a CUDA graph and replayed every step; PhysX data are refreshed eagerly before (pointer-stable buffers, checked every step); the actuator and wrench setters stay eager with fixed warp id arrays | `tire_options["cuda_graph"]=True` (GPU only; ignored on the CPU) | **identical** to eager O3, bit for bit (GPU handling probe, dw and light; harness w2 + h1115 0.000 %) |
| the substep loop compiled (`torch.compile`, existing option), inside the graph | `compile=True` | float rounding only: harness 1 s grip 0.2140 (−0.01 %), slip 0.4979 (−0.33 %); K, rear slip, roll ≤ 0.1 % |
| all of the per-step tire maths compiled | `compile="step"` | no faster than `compile=True` (342 vs 349 steps/s), not recommended |
| spawn spacing of the cars | `RacingSimCfg.spawn_spacing` (default 0 = as before) | spawn only; with 2 m no PhysX aggregate-pair overflow up to 2048 cars (the error appeared at ≥ 512 cars spawned on top of each other; raising `gpu_found_lost_aggregate_pairs_capacity` to 2^26 also works at 512 but costs ~1 GB) |

For capturability `_apply_physx` was split into `_physx_targets` (pure tensor maths) and `_write_physx_targets`
(setters), `PhysxTireAdapter.apply` into `compute_wrench` + `write_wrench`, and the index lists used for tensor indexing
became device tensors (a Python list index copies from pageable host memory every call, which a graph cannot capture).
The default path (`tire_model=""`) runs the same operations: the 2026-11-15 physx probe (CPU, stock and real) and the GPU
handling probe (PhysX friction and eager O3) give identical arrays on `isaaclab3` 70cec8d and on this branch.

Limits of `cuda_graph`: change `TireForces` state and the `RacingSim` command tensors in place (all existing code does);
`set_tire` re-captures (the first step of a new tire set runs eagerly). Tire-model code edits need no change here as long as
they stay pure torch (no `.item()`, no Python branches on tensor values, no `torch.tensor(list)` inside the step).

## 3. Throughput (best of 3, quiet GPU, steps/s; real-time factor per car = steps/s × 0.005)

| | dw 1 | dw 64 | dw 256 | dw 1024 | dw 2048 | light 1 | light 64 | light 256 | light 1024 | light 2048 |
|---|---|---|---|---|---|---|---|---|---|---|
| PhysX step only (floor) | 630 | 534 | 519 | 388 | 270 | 1391 | 1140 | 1016 | 961 | 816 |
| RacingSim, PhysX friction | 398 | 357 | 349 | 291 | 219 | 639 | 616 | 591 | 578 | 533 |
| O3 before (eager) | 154 | 147 | 143 | 134 | 115 | 180 | 176 | 172 | 172 | 167 |
| O3 + `cuda_graph` | 336 | 297 | 291 | 251 | 192 | 476 | 452 | 435 | 419 | 395 |
| O3 + `cuda_graph` + `compile` | 405 | 364 | 352 | 296 | 217 | 640 | 606 | 585 | 551 | 513 |

O3 now costs what the PhysX-friction car costs (dw 64: 364 vs 357; light 64: 606 vs 616). At 64 cars that is 1.8× real
time (dw) and 3.0× (light) per car; **20× per car is out of reach with PhysX**: the bare PhysX step alone gives 2.7× (dw)
and 5.7× (light) at 64 cars. Counted as car-seconds per wall second (all cars), 20 × 64 = 1280 is reached by O3 light from
~512 cars (1024: 2821, 2048: 5256) and O3 dw from ~1024 cars (1513; 2048: 2218).

## 4. Use

`ros2_sim.py --tire-model pacejka --tire-options cuda_graph=True,compile=True`, `run_validate.py --backend physx_tires
--tire-options cuda_graph=True,compile=True` (harness w2 + h1115 at 256 cars: 66 s, was 120 s). Many cars:
`RacingSimCfg(spawn_spacing=2.0)`.
