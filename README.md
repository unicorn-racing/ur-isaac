<!-- ur-header:start -->
<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/unicorn-racing/.github/main/profile/assets/logo-dark.png">
    <img src="https://raw.githubusercontent.com/unicorn-racing/.github/main/profile/assets/logo-light.png" alt="UNICORN Racing" width="150">
  </picture>
</p>

<h1 align="center">UR-Isaac · ur-isaac</h1>

<p align="center"><b>The UNICORN race car in Isaac Sim: real sensors, a car fitted to real driving, the lab hall as a digital twin</b></p>

<p align="center">
  <img alt="license: MIT" src="https://img.shields.io/badge/license-MIT-2ED47A?style=flat-square">
  <img alt="Isaac Sim: 6.2" src="https://img.shields.io/badge/Isaac%20Sim-6.2-76B900?style=flat-square&logo=nvidia&logoColor=white">
  <img alt="Isaac Lab: 3.0" src="https://img.shields.io/badge/Isaac%20Lab-3.0-76B900?style=flat-square&logo=nvidia&logoColor=white">
  <img alt="ROS 2: Jazzy" src="https://img.shields.io/badge/ROS%202-Jazzy-22314E?style=flat-square&logo=ros&logoColor=white">
  <img alt="version: 0.1.1-beta" src="https://img.shields.io/badge/version-0.1.1--beta-6E8BFF?style=flat-square">
</p>

<p align="center"><b>English</b> · <a href="README.ko.md">한국어</a></p>

<p align="center"><sub><a href="https://github.com/unicorn-racing/racestack">racestack</a> · <a href="https://github.com/unicorn-racing/pitwall">pitwall</a> · <a href="https://github.com/unicorn-racing/lidar2d-slam">lidar2d-slam</a> · <b>sim-isaac</b> · <a href="https://github.com/unicorn-racing/sim-assets">sim-assets</a> · <a href="https://github.com/unicorn-racing/sim2real">sim2real</a> · <a href="https://github.com/unicorn-racing/docs">docs</a></sub></p>

<p align="center">
  <img src="docs/img/fullstack_side_by_side.gif" alt="Isaac RTX view and the lidar seen by the stack" width="100%">
</p>

<table>
<tr>
<td width="33%" valign="top">

**🏁 One command**<br>
<code>ur-isaac demo</code>: hall twin, duct track and the fitted car, driving in a minute after install.

</td>
<td width="33%" valign="top">

**📡 Real sensors**<br>
Hokuyo 2D lidar, Livox Mid-360 scan pattern, IMU and camera on ROS 2 topics, as on the car.

</td>
<td width="33%" valign="top">

**🔌 Any stack**<br>
Plug racestack (or your own) over ROS 2; the contract is in <code>docs/STACK_CONTRACT.md</code>.

</td>
</tr>
</table>

<!-- ur-header:end -->


A simulator that drives the 1:10 autonomous race car (UNICORN) in Isaac Sim 6.2 + Isaac Lab 3.0 with the same sensors as
the real car (Hokuyo 2D lidar, Livox Mid-360, IMU, camera). A track made of ducts is laid in a digital twin of the lab hall
(hall v2), and the car fitted to real driving logs (O3 variant F: tires, drivetrain, steering servo) is placed on it. Sensor
data and drive commands travel over ROS 2 topics, so the racing stack used on the real car (`racestack`, Docker) attaches
as is, without changes. You do not need to install ROS on the host (the ROS 2 Jazzy bundled with Isaac Sim is used).


*The stack (racestack) driving the duct ellipse with its own SLAM map and localization. Left: Isaac RTX. Right: the 2D lidar
(red) and Mid-360 (color) drawn over the SLAM map.*

## Install and run

### With an agent

Paste this into a coding agent (Claude Code, Codex, Gemini CLI, ...):

```text
Clone https://github.com/unicorn-racing/ur-isaac, read README.md, and set it up on this machine following "Install and run → By hand".
Check it with `ur-isaac check` and `ur-isaac demo`. Ask before using sudo.
```

The agent clones the repository, installs by following the QUICKSTART linked under "By hand", and runs the two commands above.
Afterwards, look at the output of `ur-isaac check` and at the demo's result folder (`topview.gif`, `summary.json`) yourself.

### By hand

For installation and the first drive, follow [the QUICKSTART in unicorn-racing/docs](https://github.com/unicorn-racing/docs/blob/main/QUICKSTART.md).
If it is already installed:

```bash
conda activate ur-isaac
ur-isaac check            # check the environment
ur-isaac demo             # hall + duct ellipse + O3 F car, 60 s with the built-in pure pursuit (no stack)
```

Installed before 0.2 (when it was `racing-sim`)? The old conda env `racing-sim`, the command `racing-sim`, `import unicorn_sim`,
`RACING_SIM_ASSETS` and the folders `~/.config/racing-sim`, `~/.local/share/racing-sim` keep working for one release.
After pulling, run `pip uninstall -y unicorn-sim && pip install -e .` in this folder once (CHANGELOG 0.2.0).

## Command `ur-isaac`

| Command | What it does |
|---|---|
| `ur-isaac check [--sim]` | GPU and driver, VRAM (warns below 12 GB), Isaac Sim/Lab versions, ROS 2 inside Isaac, asset checksums, Docker, disk, CPU load. `--sim` starts the simulator for 3 seconds |
| `ur-isaac demo [--seconds 60] [--speed 2.0] [--track <layout>] [--record gif,bag] [--camera]` | The built-in pure pursuit follows the track center line. The result folder gets `topview.gif`, `topview.png`, `trace.csv`, `summary.json`, `demo.npz`, and (with `bag`) a ROS 2 bag |
| `ur-isaac layout <layout.yaml> [--no-demo]` | Checks a track layout (closed ducts, lane width, start point, distance to hall walls and objects), draws a top view, then runs the demo on that track |
| `ur-isaac stack <check\|map\|race\|all> <result folder>` | Attaches the racing stack (racestack, Docker) to the simulator. `all` goes from mapping → raceline → racing with its own localization (`docs/fullstack_sim.md`) |
| `ur-isaac fetch-assets <release folder>` | Copies the asset bundle (`sim-assets-0.1.1-beta.tar.zst`), verifies the checksum, and unpacks it |

Arguments after `--` are passed unchanged to the simulator (`scripts/ros2_sim.py`). Example: `ur-isaac demo -- --viz kit` (open a window).

## Documentation

- [TUTORIAL.md](TUTORIAL.md): Part 1, simulator setup and ROS integration (checking topics, RViz, tracks, sensor and car settings, bags); Part 2, connecting a stack (racestack as the example)
- [docs/STACK_CONTRACT.md](docs/STACK_CONTRACT.md): the contract for attaching another stack (topics, rates, frames, command timeout, time, checklist)
- RViz config: `config/rviz/racing_sim.rviz`
- [KNOWN_ISSUES.md](KNOWN_ISSUES.md), [FAQ.md](FAQ.md), [CHANGELOG.md](CHANGELOG.md), [NOTICE.md](NOTICE.md) (licenses and sources)
- In depth (English): `docs/ros2_bridge.md` (topics, sensor models, time), `docs/fullstack_sim.md` (the full stack), `docs/o3_tire_forces.md`,
  `docs/o3_slip.md`, `docs/o3_fast.md` (the O3 car), `ur_isaac/worlds/duct/README.md` (duct tracks)

## Layout

```
sim/
├── install.sh                 # conda environment + Isaac Sim 6.2.0 + Isaac Lab v3.0.0 + this repository
├── ur_isaac/
│   ├── cli.py, check_env.py   # the ur-isaac command
│   ├── sim/                   # RacingSim (car, sensors, track), O3 tire and steering modules, IMU noise, single-track model
│   ├── vehicles/              # cars UNICORN_5 (SRC_dw chassis) and UNICORN_light: dimensions, actuators, sensor mounts and sensor builders
│   ├── sensors/               # Mid-360 scan pattern (for the Isaac Lab ray caster)
│   ├── wheel_control.py       # Ackermann wheel split
│   ├── worlds/map_track.py    # map (png + yaml) → wall mesh, floor tiles
│   ├── params/                # vehicle values fitted to the real car (vehicle_params*.yaml, results of sim2real/sysid)
│   ├── worlds/hall/           # puts a room twin into the scene (--world hall_v2, room_i104)
│   ├── worlds/duct/           # static duct tracks: layout format, meshes, colliders, maps (--track)
│   ├── ros2.py                # publishes topics through the ROS 2 inside Isaac
│   ├── demo.py, preview.py    # built-in pure pursuit, recording (GIF, bag), top view
│   └── paths.py               # asset and stack locations (environment variables or ~/.config/ur-isaac/config.yaml)
├── scripts/ros2_sim.py        # the simulator itself (ROS 2 interface)
├── scripts/check_world.py     # drive the car in a world USD + 2D scan vs the real map (render_world.py: RTX pictures)
├── scripts/fullstack/         # scripts that attach the full stack
├── scripts/duct/              # builds ellipse track layouts
└── config/stack/              # controller and state machine values for the car, passed to the stack
```

Other repositories needed: `sim-assets` (car and sensor USD, Mid-360 scan pattern, hall twin; downloaded as a release bundle). The stack is [racestack](https://github.com/unicorn-racing/racestack#readme) (optional; `docs/repos-stack.yaml` fetches it into `unicorn-rs/` with `unicorn-racing-stack/` beside it. Building is in TUTORIAL 2-2).

## Environment variables

| Variable | Meaning | Default |
|---|---|---|
| `UR_ISAAC_ASSETS` | asset folder | `assets:` in `~/.config/ur-isaac/config.yaml`, otherwise `~/.local/share/ur-isaac/assets` |
| `RACESTACK` | the built racestack folder `unicorn-rs` (with `unicorn-racing-stack` beside it; `ur-isaac stack`, TUTORIAL 2-2). Resolved with realpath | `racestack:` in the config, otherwise `unicorn-rs` next to sim |
| `STACK_IMAGE` | Docker image of the stack | `stack_image:` in the config, otherwise `unicorn-rust:jazzy` |
| `UR_ISAAC_ENV` | name of the conda environment that `install.sh` creates | `ur-isaac` |
