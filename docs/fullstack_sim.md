# The whole Rust stack on the Isaac car in hall v2 with a duct track (2026-11-24)

This guide runs unicorn-rs (unchanged, Docker image `unicorn-rust:jazzy`) on the Isaac car in the same order as on the
real car: mapping run → save the map → raceline → race on the stack's own localization → laps. The goal was "the whole
system runs" at low speed. Accuracy was not the goal. Results: `<lab results>/2026-11-24-fullstack/`.

## Pieces

| piece | where |
|---|---|
| hall | `--world hall_v2`: stream B's hall v2 USD, curtains closed (`unicorn_sim/worlds/hall/ros2_options.py`). Also `--world room_i104`: lab room I104 with its furniture and floor ducts (sim-assets `tools/room_i104/README.md`) |
| duct track | `--track hall_oval_v1` (`unicorn_sim/worlds/duct/`, README there). Static Ø0.4 m ducts with a 9 x 13 m rounded-rectangle centre line, lane 1.8 m between the duct surfaces. The 2D lidar and the Mid-360 ray-cast the duct meshes. The colliders are static capsules. Contact = the body comes within 5 cm of a duct footprint |
| car | `--o3 F` = `--tire-model pacejka --tire-options substeps=1,diff=offset,fz_source=model,mass_props=fitted --steer-actuator fitted` (`unicorn_sim/o3_presets.py`), plus `--suspension real --scan-like-real v3 --imu-noise cv7 --command-map car --imu-frame car` |
| sensors | `scan,mid360,imu` (no camera; with the camera the 11-23 O3 car ran at RTF 0.71) |
| scripts | `scripts/fullstack/run_fullstack.sh` (phases `check`, `map`, `race`); `map_drive.py` (stands in for the human driver during mapping: pure pursuit on the layout centre line using the true pose; the map itself comes from scans + wheel odometry only); `make_stack_map.py` (the car's "map editor" step); `make_fullstack_overlay.py` (ament overlay with the map folder, sector files, the car's controller/state-machine values and the slam params); `init_pose.py`; `record_odom.py`; `analyze_fullstack.py` |

The stack's files are never edited. Everything it needs differently comes from an ament overlay prefix placed in front of
`AMENT_PREFIX_PATH`, from launch arguments, or from a slam params file.

## Commands (repo root, env racing-sim active; one Isaac process at a time; ~2.5 min wall per phase)

All of the steps below in one command: `racing-sim stack all <out>` (`scripts/fullstack/run_stack_all.sh`).

```bash
R=<out dir>; PYT=python; U=$RACESTACK        # RACESTACK = a built racestack checkout: real folder unicorn-rs, real ../unicorn-racing-stack (TUTORIAL 2-2)
# 0. check: sim + scripted driving 25 s, one scan/Mid-360 snapshot (lidars see the ducts?)
scripts/fullstack/run_fullstack.sh check $R/step1/check_rt 25
# a+b. mapping: sim (--no-map-publish, /scan) + slam_node mode:=mapping (params = ros/config/slam_real_car_sim.yaml
#      + mode mapping, imu_topic "", floor_mask true) + map_drive 2 laps at 1.2 m/s, then /slam/write_map
scripts/fullstack/run_fullstack.sh map $R/a_map 2              # -> $R/a_map/slam/hall_oval_slam.{pgm,yaml}
# c. map folder (pgm -> png, lane only) + raceline with the stack's own tool (CAR config) + overlay at x0.4
$PYT -I scripts/fullstack/make_stack_map.py $R/a_map/slam/hall_oval_slam $R/c_map/hall_oval_slam --clean component
$U/target/unicorn-globalplan/release/unicorn-globalplan --stack-root $U/ros/.install/share --map hall_oval_slam \
    --map-dir $R/c_map/hall_oval_slam --output $R/c_map/hall_oval_slam/global_waypoints.json
$PYT -I scripts/fullstack/make_fullstack_overlay.py $R/overlay --map-dir $R/c_map/hall_oval_slam --speed-scale 0.4 \
    --controller-from config/stack/controller.yaml --sm-from config/stack/state_machine_params.yaml
M=$R/overlay/share/stack_master/maps/hall_oval_slam      # slam_node localizes on the raw SLAM map (no .pbstream was written)
cp $R/a_map/slam/hall_oval_slam.pgm $M/hall_oval_slam_raw.pgm
sed 's/image: hall_oval_slam.pgm/image: hall_oval_slam_raw.pgm/' $R/a_map/slam/hall_oval_slam.yaml > $M/hall_oval_slam_raw.yaml
# d+e. race: sim (truth on /sim/truth/odom, no map->base_link TF, /map = the stack's map) + race_sim_slam.launch.xml
#      (use_zoo_driver false, simple_mux_node, slam_params = overlay/slam_fullstack.yaml: odom_out_topic /car_state/odom,
#      publish_to_tf true, initial_pose_topic "", scan /scan_raw), /initialpose (0,0,0) until the SLAM pose is within 1 m
SEED=1 OVERLAY=$R/overlay SLAM_MAP=/overlay/share/stack_master/maps/hall_oval_slam/hall_oval_slam_raw.yaml \
    scripts/fullstack/run_fullstack.sh race $R/d_race 130
$PYT scripts/fullstack/analyze_fullstack.py $R --runs d_race d_race2 d_race3   # laps.md, fig_topview.png, gif_lap.gif
```

Wrap every phase in `systemd-run --user --scope -p MemoryMax=24G -p MemorySwapMax=0` (peak RSS 2.5 GB). Optional
environment variables: `SIM_CPUS` (taskset) and `STACK_CPUS` (docker `--cpuset-cpus`), `SENSORS`, `SPEED`, `STARTUP`,
`DOMAIN` (default 95), `INIT_TOL`. Before a real-time run, check `uptime`. On 2026-11-24 another project's
14-worker job slowed every part of the sim by about 8x (RTF 0.15, even at nice 15). The slowdown stayed with GPU physics,
taskset, and thread limits. It went away only when that job was paused.

## Workarounds used (unicorn-rs unchanged; what would need changing there is in the results README)

1. Mapping with `imu_topic: ""`. The installed `target/slam-ros/release/slam_node` (built 2026-11-16 04:39) predates the
   source fix "Mapping mode: before 2026-11-16 the samples went to the localizer only" (`slam_node.rs:806`). With an IMU
   topic set, the mapper never started, and `/slam/write_map` answered `no map yet`. It also writes no `.pbstream`.
   Way out without touching racestack: build slam_node from racestack's current source into a folder of your own and use it
   for mapping and race (section "Your own slam_node build" below).
2. Map clean-up: 255 on the free component holding the map origin, 0 elsewhere, small holes (< 1 m²) filled. The raw
   SLAM ring touches unknown cells, so it is not a closed free region. The planner refuses the raw map, and also refuses
   the component before the holes are filled ("Problem not solvable").
3. The SLAM map frame is not the car's start pose. In SE2 fits against the truth it sits about 0.7-0.9 m and 5.5°
   from the start pose. The localizer then puts the standing car at about (-0.8, -0.13, +4.5°). `/initialpose (0,0,0)`
   is sent only until the pose is within 1 m. Forcing exactly (0,0,0) fought the scan matcher: the pose was reset
   every second, and the car hit a duct on the first lap (`d_race_try1_forced_init`).
4. Speed: `speed_scaling.yaml` with one sector, scaling 0.4, `fix_sector_compounding: true`. Lap times of about 21 s
   (the planner's estimate is 8.75 s at x1.0) and v ≤ 2.8 m/s show that it took effect.
5. The sim stops a moment after the stack. A contact in that gap (`d_race2` at 151.3 s, car coasting) is not a racing contact.

## Asymmetric track and real time under CPU load (2026-11-24, asym-track)

`TRACK=hall_asym_v1 MAP=hall_asym_slam racing-sim stack all <out>` runs the same pipeline on the asymmetric layout (results
`2026-11-24-asym-track/`). With other jobs on the machine (load 6-10) the default
sensors (`scan,mid360,imu`) ran at RTF 0.74-0.96. The sim needs about 0.94 s of wall time per simulated second even on an idle
machine, and about 0.21 s of that is the Mid-360, which racestack does not subscribe to. `SENSORS=scan,imu` brought the
same runs to RTF 0.988-1.000. Use it for stack runs when the machine is shared. racestack's nodes ignore `use_sim_time`
(`ros/src/lib.rs`: "use_sim_time is set but not supported; using system time"), so `--time sim` is not a way out.
`SIM_CPUS`/`STACK_CPUS` pinning to the two CCDs made it worse (mapping RTF 0.69).

## Your own slam_node build (2026-11-24, slam-build)

```bash
RACESTACK=<racestack checkout> scripts/fullstack/build_slam_node.sh <build_dir>     # racestack's ros/slam_install.sh, checkout read-only
SLAM_BUILD=<build_dir> MAP_IMU=1 TRACK=hall_asym_v1 MAP=hall_asym_slam SENSORS=scan,imu racing-sim stack all <out>
```

`build_slam_node.sh` mounts the racestack checkout read-only, copies its cargo cache once, and writes the binary and an ament prefix
into `<build_dir>` (with `build_info.txt`: racestack and lidar2d-slam commits, sha256). `SLAM_BUILD` puts that prefix in front of
racestack's `target/slam-ros/prefix` for every container of `run_fullstack.sh`, so mapping, the race launch file and slam_node all
come from the same build. `MAP_IMU=1` keeps `/imu/data` in mapping (default still off, for the 2026-11-16 build). When mapping
wrote a `.pbstream`, `racing-sim stack all` localizes on it; `LOCALIZE_ON=raw` keeps the raw-map behaviour.

Results (2026-11-24, `results/2026-11-24-asym-newslam/`, three races per arm at x 0.4, `SENSORS=scan,imu`, same afternoon, load 2-9):

| arm | slam_node | mapping IMU | localizes on | contacts | relocalization searches / Ambiguous per run | SLAM RMSE [m] |
|---|---|---|---|---|---|---|
| asym B | 2026-11-16 | off | raw pgm | 0, 1, 1 | 37-44 / 23-27 | 0.19-0.26 |
| asym C | 2026-11-24 | off | raw pgm | 4, 2, 1 | 61-70 / 44-54 | 0.25-0.41 |
| asym D | 2026-11-24 | on (A's map) | raw pgm | 0, 0, 0 | 35-48 / 18-25 | 0.20-0.22 |
| asym E | 2026-11-24 | off (C's map) | .pbstream | 0, 0, 0 | 0-2 / 0 | 0.17-0.18 |
| asym A | 2026-11-24 | on | .pbstream | 0, 0, 0 | 1-3 / 0 | 0.17-0.19 |
| oval | 2026-11-24 | on | .pbstream | 0, 0, 0 (6 laps each, 20.25-20.75 s) | 1 / 0 | 0.19-0.20 |

Localizing on the mapping run's `.pbstream` is what removes the look-alike problem; the new build alone (C) and IMU mapping alone
(D) do not. E and C share one map, so the effect does not come from the map. On the oval the earlier runs had 4-8 far
look-alike candidates per run and 5/1/8 contacts. The RMSE maxima (0.85-0.92 m) are all in the first second, while the car
stands and the localizer settles on the map origin.
