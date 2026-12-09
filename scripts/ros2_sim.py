"""Racing simulation with a ROS 2 interface: a drop-in for the stack's ``gym_bridge``.

One UNICORN car with a 2D lidar, a Livox Mid-360, a front camera and IMUs on a track built from a
map_server map (the map the stack itself uses). The process publishes the topics the stack expects
from its simulator and from the real car's drivers, and listens to the Ackermann drive topic.
No ROS installation is needed on the host: the ROS 2 runtime bundled with Isaac Sim is used.

    # terminal 1: simulator (host, conda env racing-sim)
    python scripts/ros2_sim.py --map <stack>/stack_master/maps/f/f.yaml --scan-topic /scan_raw

    # terminal 2: the stack (its Docker image, --network host, CycloneDDS, same ROS_DOMAIN_ID)
    ros2 launch <unicorn-rs>/ros/launch/race_isaac.launch.xml map:=f

Topics (defaults)
    in   /vesc/ackermann_cmd  ackermann_msgs/AckermannDriveStamped   speed [m/s], steering angle [rad]
    in   /initialpose         geometry_msgs/PoseWithCovarianceStamped   teleports the car
    out  /scan                sensor_msgs/LaserScan      40 Hz, 1081 beams over 270 deg, frame laser
    out  /car_state/odom      nav_msgs/Odometry          true pose in map, body-frame twist
    out  /vesc/odom           nav_msgs/Odometry          wheel odometry (dead reckoning)
    out  /tf, /tf_static      map -> base_link (true pose) and the sensor frames
    out  /map                 nav_msgs/OccupancyGrid     latched, sent once (--map-period)
    out  /livox/lidar         sensor_msgs/PointCloud2    10 Hz, livox_ros_driver2 layout
    out  /livox/imu, /imu/data  sensor_msgs/Imu          200 Hz (Livox IMU in g, as the real one)
    out  /camera/image_raw, /camera/camera_info          25 Hz, rgb8

Time: by default messages carry wall-clock stamps and the simulation is paced to real time, like
the stack's own simulator. Every message of a physics step carries the same stamp: the wall clock at
the start of the run plus the simulation time of that step (``--wall-stamps sim``), so stamp
intervals are exact multiples of the step and agree with what the content advanced, as on the car
(its ``vesc_to_odom`` integrates over its own stamps). The loop waits until that instant before it
publishes and runs late steps back to back until it is on time again; only when it is more than
``--max-stamp-lag`` behind do the stamps jump forward (counted in the summary). ``--wall-stamps
publish`` stamps with the wall clock at publish time as before 2026-11-15 (intervals jitter by
+-5 ms around the 10 ms the odometry advances). With ``--time sim`` stamps are simulation time and
``/clock`` is published; the other nodes then need ``use_sim_time:=true`` (the Rust stack does not
support it: its r2r build has no ``/clock`` source).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))


def _early_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument("--rmw", default="rmw_cyclonedds_cpp")
    p.add_argument("--domain", type=int, default=None)
    return p.parse_known_args()[0]


# The ROS libraries must be on LD_LIBRARY_PATH before the process starts: this call restarts the
# script once with the right environment. It has to run before the simulator is imported.
_early = _early_args()
import importlib.util  # noqa: E402

_spec = importlib.util.spec_from_file_location(
    "_unicorn_sim_ros2_boot", os.path.join(os.path.dirname(__file__), "..", "unicorn_sim", "ros2.py")
)
_boot = importlib.util.module_from_spec(_spec)
sys.modules["_unicorn_sim_ros2_boot"] = _boot
_spec.loader.exec_module(_boot)
ROS_RUNTIME = _boot.ensure_ros_environment(rmw=_early.rmw, domain_id=_early.domain)

from isaaclab.app import add_launcher_args, launch_simulation  # noqa: E402

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
g = parser.add_argument_group("track")
g.add_argument("--map", default="", help="map_server yaml of the track (required unless --track gives one)")
g.add_argument("--start", default="", help="start pose 'x,y,yaw' of base_link in the map frame")
g.add_argument("--sim-yaml", default="", help="stack_master/config/SIM/sim.yaml: take sx, sy, stheta as the start pose")
g.add_argument("--wall-height", type=float, default=0.30)
g.add_argument("--walls", default="pixel", choices=["pixel", "smooth"],
               help="wall geometry: pixel = the occupied map cells extruded (5 cm staircases on lines at a shallow "
                    "angle to the grid; the default, as before 2026-11-15), smooth = along the smoothed boundary "
                    "of the free space (RacingSimCfg.wall_shape)")
g = parser.add_argument_group("vehicle")
g.add_argument("--dynamics", default="physx", choices=["physx", "single_track"])
g.add_argument("--vehicle-params", default="", help="yaml with identified single-track parameters (sysid/out/vehicle_params.yaml)")
g.add_argument("--tire", "--surface", dest="tire", default="",
               help="single_track: tire set of the fit. normal = best grip (default), slick = slippery, "
                    "taped = tires covered with paper tape, the most slippery (the dataset's runs without a suffix)")
g.add_argument("--conversion", default="car",
               help="single_track: how an Ackermann command becomes VESC commands. car = the gains of the car's "
                    "vesc.yaml (speed and steering are then off as on the real car), identified = the gains the "
                    "data gives, or 'erpm_gain,servo_gain,servo_offset'")
g.add_argument("--steer-zero-std-deg", type=float, default=0.0,
               help="std of a steering zero offset drawn at start and at every /initialpose reset and held until the "
                    "next [deg of wheel angle]; the real car's zero moves by 0.4 from run to run. 0 = off")
g.add_argument("--steer-zero-mean-deg", type=float, default=0.0,
               help="mean of that offset [deg], positive = left, on top of what --dynamics/--conversion do")
g.add_argument("--suspension", default="real", choices=["stock", "real"],
               help="physx: suspension model (RacingSimCfg.suspension). real (the default here since 2026-11-15) = working "
                    "spring, damper and anti-roll bars with the same rest pose: roll and pitch per m/s2 like the real car's; "
                    "stock = the USD as authored (as before 2026-11-15; RacingSimCfg's own default): its shocks creep onto "
                    "their stops, so it rolls 1.6 deg at 1.9 m/s2, up to 3.6 deg. Neither mode has the real car's "
                    "understeer on normal tires (docs/ros2_bridge.md)")
g.add_argument("--tire-model", default="", choices=["", "pacejka"],
               help="physx: pacejka = O3, the fitted tire model and VESC drivetrain per wheel on the articulated car "
                    "(RacingSimCfg.tire_model, docs/o3_tire_forces.md); --tire selects the tire set. Default: PhysX friction")
g.add_argument("--tire-options", default="", help="physx --tire-model: tire_forces options k=v,k=v (e.g. substeps=1,fz_source=joint)")
g.add_argument("--steer-actuator", default="", choices=["", "fitted"],
               help="physx: fitted = the fitted steering servo (dead time 54.5 ms, lag 10.4 ms, rate limit) in front of a stiff "
                    "steering drive (RacingSimCfg.steer_actuator, unicorn_sim/sim/steer_actuator.py). Default: the "
                    "PhysX steering drive only (about a 75 ms lag)")
g.add_argument("--steer-options", default="", help="--steer-actuator options k=v,k=v (delay, lag, rate, stiffness, damping)")
g.add_argument("--o3", "--tire-preset", dest="o3", default="", choices=["", "F"],
               help="named O3 variant: F = --tire-model pacejka --tire-options substeps=1,diff=offset,fz_source=model,mass_props=fitted "
                    "--steer-actuator fitted (docs/o3_slip.md; unicorn_sim/o3_presets.py). Default: none")
g.add_argument("--chassis", default="dw", choices=["dw", "light", "carbon"],
               help="physx: dw = UNICORN_5 (default), light = UNICORN_light (no camera), carbon = UNICORN_carbon (the carbon-plate car)")
g.add_argument("--wheel-actuator", default="dc_motor", choices=["dc_motor", "implicit"])
g.add_argument("--wheel-speed", default="auto", choices=["auto", "motor", "joint"],
               help="/vesc/odom speed: the O3 drivetrain's motor speed (auto with a tire model) or the rear wheel joints "
                    "(joint: the behaviour before 2026-11-29, which jumped in steps with O3)")
g.add_argument("--ground-friction", default="1.0,0.9", help="static,dynamic friction of the ground (physx dynamics)")
g.add_argument("--dt", type=float, default=0.005, help="physics step [s]")
g = parser.add_argument_group("sensors")
g.add_argument("--sensors", default="scan,mid360,camera,imu", help="comma list of scan, mid360, camera, imu")
g.add_argument("--scan-hz", type=float, default=40.0)
g.add_argument("--points-hz", type=float, default=10.0)
g.add_argument("--camera-hz", type=float, default=25.0)
g.add_argument("--imu-hz", type=float, default=200.0)
g.add_argument("--odom-hz", type=float, default=100.0)
g.add_argument("--scan-noise", type=float, default=0.01, help="range noise std of the 2D lidar [m] (the real Hokuyo: 0.003)")


def _miss_arg(text: str) -> str:
    if text not in ("inf", "nan", "max"):
        try:
            float(text)
        except ValueError:
            raise argparse.ArgumentTypeError(f"--scan-miss must be inf, nan, max or a number, got {text!r}") from None
    return text


g.add_argument("--scan-miss", default=None, type=_miss_arg,
               help="value of a beam without return: inf (the default; --scan-like-real v3: 65.533), nan, max (= the "
                    "published range_max) or a number [m]. The real driver (urg_node with the UST-20LX) writes 65.533 (the "
                    "sensor's no-echo code 65533 mm), above its range_max of 60")
g.add_argument("--scan-fields", default=None, choices=["sim", "real"],
               help="range_min / range_max of the published LaserScan: sim = 0.06 m and the 2D lidar's largest range "
                    "(--scan-max-range; the default, as before), real = 0.01 m and 60 m as the real driver sends them "
                    "(--scan-like-real v3). angle_min / angle_max / angle_increment are the real driver's in either case "
                    "(float32 of -135, +135, 0.25 deg)")
g.add_argument("--scan-sweep", dest="scan_sweep", action="store_true", default=None,
               help="per-beam timing like the real Hokuyo (RacingSimCfg.scan_sweep; on with --scan-like-real v3): beam i is "
                    "cast from the laser pose at first + i * --scan-time-increment (counter-clockwise from -135 deg; 18.75 ms "
                    "per scan), the last one --scan-sweep-lag before the step that publishes the scan, and the LaserScan "
                    "carries that time_increment with the header stamped at the first beam (ROS convention; + "
                    "--scan-stamp-offset). Off (the default) = all beams from the pose of the publishing step, "
                    "time_increment 0, header at that step, as before")
g.add_argument("--no-scan-sweep", dest="scan_sweep", action="store_false", default=None,
               help="all beams at once even with --scan-like-real v3 (v3 without its per-beam timing)")
g.add_argument("--scan-time-increment", type=float, default=None,
               help="--scan-sweep: time between beams [s] (default 1.736111516947858e-05, the real driver's: 25 ms per turn "
                    "/ 1440 steps of the UST-20LX)")
g.add_argument("--scan-sweep-lag", type=float, default=None,
               help="--scan-sweep: time from the last beam to the publishing step [s]. 0.00943 (the default) = the real "
                    "car's: its scans arrive with a header 28.18 ms after the first beam, 18.75 ms of which is the sweep")
g.add_argument("--scan-stamp-offset", type=float, default=None,
               help="added to the scan header stamp [s]. 0 (the default, also with --scan-like-real v3) = the true "
                    "first-beam time with --scan-sweep (what slam_real_car_sim.yaml's scan_time_offset 0 expects). The real "
                    "driver's headers are 0.02818 s late (slam_real_car.yaml corrects them with scan_time_offset -0.02818); "
                    "with --scan-sweep and the default lag this offset puts the header on the publishing step, as on the "
                    "car, and every slam_node config then needs scan_time_offset -0.02818")
g.add_argument("--scan-like-real", nargs="?", const="v2", default=None, choices=["v1", "v2", "v3"],
               help="2D lidar like the real car's Hokuyo (racing_sim.REAL_HOKUYO: ranges from the laser, up to 30 m, "
                    "noise 3 mm, 0.5 %% lost, floor returns); the --scan-* options override single values. "
                    "v2 (the default without a value, since 2026-11-16) = floor-return model fitted to 38 real runs "
                    "(floor line 3.53 m ahead at cruise, following the chassis attitude, p falling from 0.8 at 3 m to "
                    "0.05 at 5.2 m, a jitter of the line, no-returns up to 8 m: racing_sim.REAL_HOKUYO_V2); "
                    "v1 = the 2026-11-14 model bit for bit (hand-set 0.55 / 3.0-5.4 m / 0.16, floor 3.04 m ahead); "
                    "v3 = v2 + --scan-sweep --scan-miss 65.533 --scan-fields real (2026-11-16): the real sweep timing and "
                    "the real driver's LaserScan (no-return 65.533, range 0.01-60 m; racing_sim.REAL_HOKUYO_V3), header at "
                    "the first beam (slam_node scan_time_offset 0)")
g.add_argument("--scan-from-laser", dest="scan_from_laser", action="store_true", default=None,
               help="measure the ranges from the laser (the default since 2026-11-15)")
g.add_argument("--scan-from-body", dest="scan_from_laser", action="store_false", default=None,
               help="measure the ranges from the chassis origin as before 2026-11-15 (10.4 cm long ahead, 6-7 cm short "
                    "behind), to reproduce older results")
g.add_argument("--scan-max-range", type=float, default=None, help="largest range of the 2D lidar [m] (default 20)")
g.add_argument("--scan-dropout", type=float, default=None, help="probability that a return is lost (default 0)")
g.add_argument("--scan-tilt-deg", default=None,
               help="pitch,roll [deg] of the scan plane relative to the body: tilts the rays (default 0,0)")
g.add_argument("--scan-floor-tilt-deg", default=None,
               help="pitch,roll [deg] of the beams' lower edge for floor returns (default 0,0 = none; --scan-like-real v2: "
                    "2.394,-0.539, v1: 2.95,-0.45)")
g.add_argument("--lidar-ground", default="tiles", choices=["tiles", "plane"],
               help="floor the 2D lidar and the Mid-360 intersect: tiles = a ray-caster-only mesh of 10 m tiles over the "
                    "map + 100 m, exact to a few um (the default since 2026-11-15); plane = Isaac Lab's 2e6 m ground plane "
                    "as before, whose float32 hits come up to 0.25 m short on rays that meet the floor at an angle "
                    "(RacingSimCfg.lidar_ground), to reproduce older results")
g.add_argument("--imu-noise", default="none", choices=["none", "cv7"],
               help="noise of the chassis IMU (/imu/data; RacingSimCfg.imu_noise): none (the default, as before) or cv7 = the "
                    "real car's MicroStrain CV7 measured on the 2026-11-11 recordings: white noise, a gyro bias per reset, "
                    "and speed-dependent vibration (5-100 Hz) on top of what the physx chassis has (imu_noise.REAL_IMU_CV7). "
                    "Its own random stream; /livox/imu is left as it is")
g.add_argument("--mid360-points", type=int, default=24000, help="rays per Mid-360 frame")
g.add_argument("--camera-size", default="640x480")
g.add_argument("--camera-depth", action="store_true")
g = parser.add_argument_group("ROS")
g.add_argument("--rmw", default="rmw_cyclonedds_cpp")
g.add_argument("--domain", type=int, default=None, help="ROS_DOMAIN_ID (default: from the environment)")
g.add_argument("--drive-topic", default="/vesc/ackermann_cmd")
g.add_argument("--scan-topic", default="/scan", help="use /scan_raw when the stack's scan_overlay runs")
g.add_argument("--odom-topic", default="/car_state/odom")
g.add_argument("--wheel-odom-topic", default="/vesc/odom")
g.add_argument("--initialpose-topic", default="/initialpose")
g.add_argument("--no-map-tf", action="store_true", help="do not publish map -> base_link (a localizer owns it)")
g.add_argument("--no-laser-tf", action="store_true", help="do not publish base_link -> laser (the launch file does)")
g.add_argument("--map-period", type=float, default=0.0,
               help="republish /map every this many seconds of simulation; 0 = only once at the start (the default since "
                    "2026-11-15: it is latched, so a subscriber that starts later still gets it, as from the car's "
                    "map_server). 10 = as before 2026-11-15; under the stack's default launch each republish held the "
                    "loop for 0.30-0.67 s")
g.add_argument("--time", default="wall", choices=["wall", "sim"])
g.add_argument("--wall-stamps", default="sim", choices=["sim", "publish"],
               help="--time wall: the stamp of a message. sim = the wall clock at the start plus the simulation time "
                    "of the step the message describes, published no earlier than that instant (stamp intervals are "
                    "exact multiples of the physics step, as the content advances; the default since 2026-11-15); "
                    "publish = the wall clock when the message is published, as before 2026-11-15 (intervals jitter "
                    "by +-5 ms around the 10 ms the odometry advances), to reproduce older results")
g.add_argument("--max-stamp-lag", type=float, default=0.25,
               help="--wall-stamps sim: a loop that falls further behind real time than this [s] moves its clock "
                    "forward (one long stamp interval, counted as a stamp jump) instead of catching up")
g.add_argument("--rtf", type=float, default=1.0, help="real-time factor to hold with --time sim (0 = as fast as possible)")
g = parser.add_argument_group("run")
g.add_argument("--seconds", type=float, default=0.0, help="stop after this much simulated time (0 = run until killed)")
g.add_argument("--seed", type=int, default=0, help="seed of the simulator's random draws (scan noise, steering zero)")
g.add_argument("--report-every", type=float, default=5.0, help="status line period in simulated seconds")
g.add_argument("--summary", default="", help="write a json summary here on exit")
g.add_argument("--trace", default="", help="write the car's state at 20 Hz to this csv (t,x,y,yaw,vx,vy,wz,cmd_speed,cmd_steer)")
g.add_argument("--trace-attitude", action="store_true",
               help="add the chassis attitude to --trace: base_z (USD base_link above the floor [m]), roll_deg (left side up +), "
                    "pitch_deg (nose down +), laser_z (2D lidar origin above the floor [m])")
from unicorn_sim.worlds.hall import ros2_options  # noqa: E402  (--world, --command-map, --imu-frame; off by default)

ros2_options.add_args(parser)
from unicorn_sim import demo as _demo  # noqa: E402  (--autodrive, --record-dir; off by default)

_demo.add_args(parser.add_argument_group("demo (unicorn_sim/demo.py)"))
add_launcher_args(parser)
args = parser.parse_args()
ros2_options.resolve_args(args)
if args.o3:
    from unicorn_sim.o3_presets import apply_to_args as _o3_preset  # noqa: E402

    _o3_preset(args, args.o3)
SENSORS = tuple(s for s in args.sensors.split(",") if s)
if "camera" in SENSORS:
    args.enable_cameras = True
if not any(a == "--device" or a.startswith("--device=") for a in sys.argv[1:]):
    # One car: PhysX on the CPU steps about four times faster than the GPU pipeline.
    args.device = "cpu"

import numpy as np  # noqa: E402
import torch  # noqa: E402

import isaaclab.sim as sim_utils  # noqa: E402
from isaaclab_physx.physics import PhysxCfg  # noqa: E402

from unicorn_sim.sim.racing_sim import RacingSim, RacingSimCfg  # noqa: E402
from unicorn_sim.vehicles import UNICORN_5 as car  # noqa: E402
from unicorn_sim.ros2 import RacingRosBridge, RosBridgeCfg  # noqa: E402


def _start_pose() -> tuple[float, float, float]:
    if args.start:
        x, y, yaw = (float(v) for v in args.start.split(","))
        return x, y, yaw
    if args.sim_yaml:
        import yaml

        with open(args.sim_yaml) as f:
            p = yaml.safe_load(f)["bridge"]["ros__parameters"]
        return float(p["sx"]), float(p["sy"]), float(p["stheta"])
    wp = os.path.join(os.path.dirname(os.path.abspath(args.map)), "global_waypoints.json")
    if os.path.isfile(wp):
        with open(wp) as f:
            data = json.load(f)
        for key in ("global_traj_wpnts_iqp", "global_traj_wpnts_sp", "centerline_waypoints"):
            pts = data.get(key, {}).get("wpnts", [])
            if pts:
                return float(pts[0]["x_m"]), float(pts[0]["y_m"]), float(pts[0]["psi_rad"])
    return 0.0, 0.0, 0.0


def _pair(text: str | None) -> tuple[float, float] | None:
    return None if text is None else tuple(float(v) for v in text.split(","))


# The options --scan-like-real v3 bundles, with their values without it (as before 2026-11-16-scan-like-real-v3).
SCAN_MESSAGE_DEFAULTS = {"scan_sweep": False, "scan_time_increment": 1.736111516947858e-05, "scan_sweep_lag": 0.00943,
                         "scan_miss": "inf", "scan_fields": "sim", "scan_stamp_offset": 0.0}
# --scan-like-real v3 on top of racing_sim.REAL_HOKUYO_V3's per-beam timing: the real driver's LaserScan.
LIKE_REAL_V3_MESSAGE = {"scan_miss": "65.533", "scan_fields": "real"}


def _resolve_scan_args() -> None:
    """Fill in the options --scan-like-real v3 bundles (per-beam timing, the real driver's no-return value and range
    limits): those not given on the command line take v3's value with v3, else their default. An option that was given
    always wins, as the single --scan-* options do over v1 and v2. So v3 is exactly v2 + --scan-sweep --scan-miss 65.533
    --scan-fields real, and v1, v2 and no preset get the defaults as before."""
    preset = {}
    if args.scan_like_real == "v3":
        from unicorn_sim.sim.racing_sim import REAL_HOKUYO_V3

        preset = {k: REAL_HOKUYO_V3[k] for k in ("scan_sweep", "scan_time_increment", "scan_sweep_lag")}
        preset.update(LIKE_REAL_V3_MESSAGE)
    for name, default in SCAN_MESSAGE_DEFAULTS.items():
        if getattr(args, name) is None:
            setattr(args, name, preset.get(name, default))


def _scan_options() -> dict:
    """2D lidar fields of RacingSimCfg: --scan-like-real, then the single --scan-* options (after _resolve_scan_args)."""
    from unicorn_sim.sim.racing_sim import scan_options

    noise_given = any(a == "--scan-noise" or a.startswith("--scan-noise=") for a in sys.argv[1:])
    # single_track: the laser stands level at 0.1795 m, so the v2 tilt is moved to give the physx car's floor line
    level = car.WHEEL_RADIUS + car.LASER_MOUNT[2] if args.dynamics == "single_track" else None
    opts = scan_options(
        args.scan_like_real, laser_height=level, scan_noise_std=args.scan_noise if noise_given else None,
        scan_from_laser=args.scan_from_laser,
        scan_max_range=args.scan_max_range, scan_dropout=args.scan_dropout, scan_tilt_deg=_pair(args.scan_tilt_deg),
        scan_floor_tilt_deg=_pair(args.scan_floor_tilt_deg),
    )
    opts.setdefault("scan_noise_std", args.scan_noise)
    if args.scan_sweep:
        opts.update(scan_sweep=True, scan_time_increment=args.scan_time_increment, scan_sweep_lag=args.scan_sweep_lag)
    else:  # --no-scan-sweep with v3: all beams at once, as without it
        for k in ("scan_sweep", "scan_time_increment", "scan_sweep_lag"):
            opts.pop(k, None)
    return opts


def _decimation(rate_hz: float, dt: float, name: str) -> int:
    dec = max(1, int(round(1.0 / (rate_hz * dt))))
    actual = 1.0 / (dec * dt)
    if abs(actual - rate_hz) > 1e-6 * rate_hz:
        print(f"[ros2_sim] {name}: {rate_hz:g} Hz is not a divisor of the {1.0 / dt:g} Hz physics rate, using {actual:g} Hz")
    return dec


def _stamp_summary(args, sim_stamps: bool, ready_late_ns: list, publish_lag_ns: list, jumps: list) -> dict:
    """What the stamps were (summary json): the mode and, with ``--wall-stamps sim``, how late the steps
    were ready after their stamp, how long after it their messages had gone out, and the stamp jumps."""
    if args.time == "sim":
        return {"mode": "simulation time"}
    out = {"mode": args.wall_stamps}
    if not sim_stamps:
        return out

    def stats(v: list) -> dict | None:
        if not v:
            return None
        a = np.sort(np.asarray(v, dtype=np.int64)) * 1e-6
        q = lambda p: round(float(a[min(len(a) - 1, int(round(p * (len(a) - 1))))]), 3)
        return {"n": int(a.size), "p50": q(0.5), "p99": q(0.99), "p999": q(0.999), "max": round(float(a[-1]), 3),
                "frac_gt_5ms": round(float(np.mean(a > 5.0)), 5), "frac_gt_50ms": round(float(np.mean(a > 50.0)), 5)}

    out.update({
        "max_stamp_lag_s": args.max_stamp_lag,
        "ready_late_ms": stats(ready_late_ns),
        "publish_lag_ms": stats(publish_lag_ns),
        "jumps": len(jumps), "jump_total_s": round(sum(j for _, j in jumps), 4), "jump_list": jumps[:50],
    })
    return out


def _single_track_params() -> dict:
    from unicorn_sim.sim.single_track import DEFAULT_PARAMS_FILE

    import yaml

    with open(args.vehicle_params or DEFAULT_PARAMS_FILE) as f:
        params = yaml.safe_load(f)
    params["_tire"] = args.tire
    params["_conversion"] = args.conversion
    return params


def _tire_options() -> dict:
    """tire_forces options from --tire and --tire-options."""
    out = {"tire": args.tire or "normal"}
    for kv in filter(None, args.tire_options.split(",")):
        k, v = kv.split("=")
        out[k] = int(v) if v.lstrip("-").isdigit() else (float(v) if v.replace(".", "", 1).lstrip("-").isdigit() else v)
    return out


def main() -> None:
    friction = tuple(float(v) for v in args.ground_friction.split(","))
    cam_w, cam_h = (int(v) for v in args.camera_size.lower().split("x"))
    start = _start_pose()
    _resolve_scan_args()
    scan_opts = _scan_options()
    sim_cfg = sim_utils.SimulationCfg(dt=args.dt, device=args.device, physics=PhysxCfg())
    with launch_simulation(sim_cfg, args):
        sim = sim_utils.SimulationContext(sim_cfg)
        rs = RacingSim(
            RacingSimCfg(
                map_yaml=ros2_options.track_map_yaml(args), wall_height=args.wall_height, wall_shape=args.walls, lidar_ground=args.lidar_ground,
                start_pose=start, sensors=SENSORS,
                dynamics=args.dynamics, suspension=args.suspension, wheel_actuator=args.wheel_actuator, wheel_speed_source=args.wheel_speed, ground_friction=friction,
                mid360_points=args.mid360_points, **scan_opts,
                camera_size=(cam_w, cam_h), camera_depth=args.camera_depth,
                single_track_params=_single_track_params() if args.dynamics == "single_track" else {},
                seed=args.seed, steer_zero_std_deg=args.steer_zero_std_deg, steer_zero_mean_deg=args.steer_zero_mean_deg,
                **({"imu_noise": args.imu_noise} if args.imu_noise != "none" else {}),
                **({"chassis": args.chassis} if args.chassis != "dw" else {}),
                **({"tire_model": args.tire_model, "tire_options": _tire_options()} if args.tire_model else {}),
                **({"steer_actuator": args.steer_actuator, "steer_actuator_options": {k: float(v) for k, v in (kv.split("=") for kv in filter(None, args.steer_options.split(",")))}} if args.steer_actuator else {}),
                **ros2_options.cfg_kwargs(args),
            ),
            sim,
        )
        world_info = ros2_options.setup(rs, args)
        cmd_map = ros2_options.command_map(args)
        if getattr(args, "view", ""):
            v_ = [float(x) for x in args.view.split(",")]
            sim.set_camera_view(eye=tuple(v_[:3]), target=tuple(v_[3:6]))
        else:
            sim.set_camera_view(eye=(start[0] - 3.0, start[1] - 3.0, 3.0), target=(start[0], start[1], 0.0))
        sim.reset()
        rs.start()
        steer_zero_on = args.steer_zero_std_deg > 0.0 or args.steer_zero_mean_deg != 0.0

        def steer_zero_deg() -> float:
            return round(math.degrees(float(rs.steer_zero_offset[0])), 4)

        steer_zero_log = [[0.0, steer_zero_deg()]]       # [episode start (sim time) [s], offset [deg]]

        cam_mount, cam_pitch = ros2_options.camera_mount(args)
        transforms = ros2_options.static_transforms(car.static_transforms(camera_mount=cam_mount, camera_pitch_deg=cam_pitch), args)
        if args.no_laser_tf:
            transforms.pop("laser", None)
        bridge = RacingRosBridge(
            RosBridgeCfg(
                drive_topic=args.drive_topic, scan_topic=args.scan_topic, odom_topic=args.odom_topic,
                wheel_odom_topic=args.wheel_odom_topic, initialpose_topic=args.initialpose_topic,
                publish_map_base_tf=not args.no_map_tf, use_sim_time=(args.time == "sim"),
                static_transforms=transforms,
            )
        )
        dt = rs.dt
        dec = {
            "scan": _decimation(args.scan_hz, dt, "scan"),
            "points": _decimation(args.points_hz, dt, "mid360"),
            "camera": _decimation(args.camera_hz, dt, "camera"),
            "imu": _decimation(args.imu_hz, dt, "imu"),
            "odom": _decimation(args.odom_hz, dt, "odom"),
        }
        angle_min, angle_inc, beams = rs.scan_geometry()
        fx, fy, cx, cy = car.camera_intrinsics(cam_w, cam_h)
        range_min, range_max = rs.scan_range_limits()
        if args.scan_fields == "real":
            range_min, range_max = 0.01, 60.0      # what urg_node sends for the UST-20LX (float32 0.01, 60)
        miss = {"inf": float("inf"), "nan": float("nan"), "max": range_max}.get(args.scan_miss)
        if miss is None:
            miss = float(args.scan_miss)
        # --scan-sweep: the header carries the first beam's instant (ROS convention), the message its time_increment
        scan_ti = rs.cfg.scan_time_increment if args.scan_sweep else 0.0
        scan_shift_ns = int(round(args.scan_stamp_offset * 1e9))
        if args.scan_sweep:
            scan_shift_ns += int(round((float(rs.scan_beam_times()[0]) - rs.time) * 1e9))

        def scan_stamp(stamp):
            if scan_shift_ns == 0:
                return stamp
            return bridge.stamp_ns(max(0, stamp.sec * 1_000_000_000 + stamp.nanosec + scan_shift_ns))
        occ = ros2_options.published_map(rs, args)

        def publish_map(stamp=None) -> None:
            if occ is not None:
                bridge.publish_map(
                    bridge.stamp(rs.time) if stamp is None else stamp,
                    occ.occupancy_grid_data(), occ.width, occ.height, occ.resolution, occ.origin,
                )

        publish_map()
        demo = _demo.Demo(args, rs, start, (angle_min, angle_inc, beams), (range_min, range_max), dec["scan"] * dt,
                          transforms.get("laser", ((0.0, 0.0, 0.0),))[0][:2])
        bridge.start_spinning()
        print(
            f"[ros2_sim] ready: map={os.path.basename(args.map)} start=({start[0]:.2f},{start[1]:.2f},{start[2]:.2f}) "
            f"dynamics={args.dynamics} device={args.device} sensors={','.join(SENSORS)} time={args.time} "
            + (f"stamps={args.wall_stamps} " if args.time == "wall" else "")
            + f"ROS={'system' if ROS_RUNTIME == 'system' else 'bundled'} rmw={os.environ.get('RMW_IMPLEMENTATION')} "
            f"domain={os.environ.get('ROS_DOMAIN_ID', '0')}"
            + (f" steer_zero={steer_zero_log[0][1]:+.2f}deg" if steer_zero_on else "")
            + f" scan_origin={'laser' if rs.cfg.scan_from_laser else 'body'} walls={rs.cfg.wall_shape}"
            + f" lidar_ground={rs.cfg.lidar_ground}"
            + (f" scan_header={scan_shift_ns * 1e-6:+.2f}ms time_increment={scan_ti:.6g}" if scan_shift_ns or scan_ti else "")
            + (f" scan_fields={args.scan_fields} scan_miss={args.scan_miss}"
               if args.scan_fields != "sim" or args.scan_miss != "inf" else "")
            + (f" imu_noise={args.imu_noise}" if args.imu_noise != "none" else "")
            + (f" suspension={rs.cfg.suspension}" if args.dynamics == "physx" else "")
            + (f" scan={scan_opts}" if set(scan_opts) != {"scan_noise_std"} else ""),
            flush=True,
        )

        pace = 1.0 if args.time == "wall" else args.rtf
        wall_start = time.perf_counter()
        next_tick = wall_start
        report_wall, report_sim = wall_start, 0.0
        late_steps = 0
        # --wall-stamps sim: a step's messages are stamped anchor + step_count * dt (the wall-clock instant
        # its content belongs to) and leave no earlier than that instant. A late step is published at once
        # with its own stamp and the following ones run back to back until the loop is on time again; only
        # beyond --max-stamp-lag does the anchor move forward (one long stamp interval, a "stamp jump").
        sim_stamps = args.time == "wall" and args.wall_stamps == "sim"
        dt_ns = int(round(dt * 1e9))
        anchor_ns = None                       # system time [ns] of simulation step 0
        max_lag_ns = int(round(args.max_stamp_lag * 1e9))
        stamp_jumps: list[list[float]] = []    # [simulation time [s], jump [s]]
        ready_late_ns: list[int] = []          # per step: how late its content was ready (0 = on time)
        publish_lag_ns: list[int] = []         # per step: wall clock after its messages went out - stamp
        stalled = False
        window_late_ns = 0
        max_steps = int(round(args.seconds / dt)) if args.seconds > 0 else None
        k = 0
        dist = 0.0
        v_max = 0.0
        wall_contacts = 0
        in_contact = False
        contact_times: list[float] = []
        trace = open(args.trace, "w") if args.trace else None
        if trace:
            trace.write("t,x,y,yaw,vx,vy,wz,cmd_speed,cmd_steer" + (",base_z,roll_deg,pitch_deg,laser_z" if args.trace_attitude else "") + "\n")
        trace_dec = max(1, int(round(0.05 / dt)))
        cost = {"spin": 0.0, "step": 0.0, "imu": 0.0, "odom": 0.0, "scan": 0.0, "points": 0.0, "camera": 0.0, "map": 0.0}
        map_every = int(round(args.map_period / dt)) if args.map_period > 0.0 else 0
        tic = time.perf_counter
        import rclpy

        try:
            while sim.is_running() and rclpy.ok() and (max_steps is None or k < max_steps):
                t0 = tic()
                bridge.spin()
                cost["spin"] += tic() - t0
                pose = bridge.take_reset()
                if pose is not None:
                    rs.reset(pose)
                    steer_zero_log.append([round(rs.time, 3), steer_zero_deg()])
                    print(
                        f"[ros2_sim] reset to ({pose[0]:.2f},{pose[1]:.2f},{pose[2]:.2f})"
                        + (f" steer_zero={steer_zero_log[-1][1]:+.2f}deg" if steer_zero_on else ""),
                        flush=True,
                    )
                speed, steer, fresh = demo.command(rs, *bridge.command())
                rs.set_command(*(cmd_map(speed, steer) if cmd_map is not None else (speed, steer)))
                t0 = tic()
                rs.step()
                cost["step"] += tic() - t0
                k += 1
                if sim_stamps:
                    t_ns = rs.step_count * dt_ns
                    now_ns = time.time_ns()
                    if anchor_ns is None:
                        anchor_ns = now_ns - t_ns          # the first step is due when it is ready
                    due_ns = anchor_ns + t_ns
                    if now_ns < due_ns:
                        time.sleep((due_ns - now_ns) * 1e-9)
                        late = 0
                    else:
                        late = now_ns - due_ns
                        if late > max_lag_ns:
                            anchor_ns += late
                            due_ns = now_ns
                            stamp_jumps.append([round(rs.time, 3), round(late * 1e-9, 4)])
                            print(f"[ros2_sim] t={rs.time:.2f}s: {late * 1e-6:.0f} ms behind real time, more than "
                                  f"--max-stamp-lag; the stamps jump forward", flush=True)
                    if late > 50_000_000 and not stalled:
                        late_steps += 1
                    stalled = late > 50_000_000
                    ready_late_ns.append(late)
                    window_late_ns = max(window_late_ns, late)
                    stamp = bridge.stamp_ns(due_ns)
                else:
                    stamp = bridge.stamp(rs.time)
                bridge.publish_clock(rs.time)

                if rs.has("imu") and k % dec["imu"] == 0:
                    t0 = tic()
                    gyro, acc = rs.imu()
                    bridge.publish_imu(stamp, gyro[0].tolist(), acc[0].tolist())
                    demo.on_imu(rs.time, gyro[0].tolist(), acc[0].tolist())
                    if rs.has("imu_livox"):
                        gyro, acc = rs.imu(livox=True)
                        bridge.publish_imu(stamp, gyro[0].tolist(), acc[0].tolist(), livox=True, accel_in_g=True)
                    cost["imu"] += tic() - t0
                if k % dec["odom"] == 0:
                    t0 = tic()
                    x, y, yaw = (float(t[0]) for t in rs.pose())
                    vx, vy, wz = (float(t[0]) for t in rs.twist())
                    bridge.publish_odom(stamp, x, y, yaw, vx, vy, wz)
                    demo.on_odom(rs.time, x, y, yaw, vx, vy, wz)
                    ox, oy, oyaw, ov, owz = (float(t[0]) for t in rs.wheel_odom())
                    bridge.publish_wheel_odom(stamp, ox, oy, oyaw, ov, owz)
                    dist += abs(vx) * dec["odom"] * dt
                    v_max = max(v_max, abs(vx))
                    # wall contact: the body is within one map cell of a wall (rising edge only)
                    touching = bool(rs.wall_contact()[0])
                    if touching and not in_contact:
                        wall_contacts += 1
                        contact_times.append(round(rs.time, 2))
                        bridge.publish_event("ego: WALL collision")
                    in_contact = touching
                    cost["odom"] += tic() - t0
                if trace and k % trace_dec == 0:
                    x, y, yaw = (float(t[0]) for t in rs.pose())
                    vx, vy, wz = (float(t[0]) for t in rs.twist())
                    row = f"{rs.time:.3f},{x:.4f},{y:.4f},{yaw:.4f},{vx:.4f},{vy:.4f},{wz:.4f},{speed:.3f},{steer:.4f}"
                    if args.trace_attitude:
                        roll, pitch, bz = (float(t[0]) for t in rs.attitude())
                        row += f",{bz:.5f},{math.degrees(roll):.4f},{math.degrees(pitch):.4f},{float(rs.laser_height()[0]):.5f}"
                    trace.write(row + "\n")
                if rs.has("scan") and k % dec["scan"] == 0:
                    t0 = tic()
                    ranges = rs.scan()[0].cpu().numpy()
                    if args.scan_miss != "inf":
                        ranges = np.where(np.isfinite(ranges), ranges, miss)
                    bridge.publish_scan(scan_stamp(stamp), ranges, angle_min, angle_inc, range_min, range_max,
                                        dec["scan"] * dt, time_increment=scan_ti)
                    demo.on_scan(rs.time, ranges)
                    cost["scan"] += tic() - t0
                if rs.has("mid360") and k % dec["points"] == 0:
                    t0 = tic()
                    pts = rs.points()
                    t_scan = rs.time if args.time == "sim" else (due_ns * 1e-9 if sim_stamps else time.time())
                    bridge.publish_points(stamp, t_scan, pts, rs.point_time_offsets())
                    cost["points"] += tic() - t0
                if rs.has("camera") and k % dec["camera"] == 0:
                    t0 = tic()
                    bridge.publish_image(stamp, rs.image())
                    bridge.publish_camera_info(stamp, cam_w, cam_h, fx, fy, cx, cy)
                    if args.camera_depth:
                        bridge.publish_depth(stamp, rs.depth())
                    cost["camera"] += tic() - t0
                if map_every and k % map_every == 0:
                    t0 = tic()
                    publish_map(stamp if sim_stamps else None)
                    cost["map"] += tic() - t0

                if sim_stamps:
                    publish_lag_ns.append(time.time_ns() - due_ns)
                elif pace > 0.0:
                    next_tick += dt / pace
                    now = time.perf_counter()
                    if now < next_tick:
                        time.sleep(next_tick - now)
                    elif now - next_tick > 0.05:
                        late_steps += 1
                        next_tick = now          # do not try to catch up after a stall

                if rs.time - report_sim >= args.report_every:
                    now = time.perf_counter()
                    x, y, yaw = (float(t[0]) for t in rs.pose())
                    vx = float(rs.twist()[0][0])
                    print(
                        f"[ros2_sim] t={rs.time:7.2f}s rtf={(rs.time - report_sim) / (now - report_wall):.2f} "
                        f"pose=({x:6.2f},{y:6.2f},{yaw:5.2f}) v={vx:5.2f} cmd=({speed:.2f},{steer:.2f},{'fresh' if fresh else 'stale'}) "
                        f"cmds={bridge.cmd_count} pub={bridge.published}"
                        + (f" late_max={window_late_ns * 1e-6:.1f}ms" if sim_stamps else ""),
                        flush=True,
                    )
                    report_wall, report_sim = now, rs.time
                    window_late_ns = 0
        except KeyboardInterrupt:
            pass
        except Exception as exc:  # the ROS context goes away first when the process is signalled
            if rclpy.ok():
                raise
            print(f"[ros2_sim] ROS context closed, stopping ({type(exc).__name__})", flush=True)
        wall = time.perf_counter() - wall_start
        summary = {
            "sim_seconds": rs.time, "wall_seconds": wall, "rtf": rs.time / wall if wall > 0 else 0.0,
            "late_steps": late_steps, "distance_m": dist, "v_max": v_max, "commands": bridge.cmd_count,
            "wall_contacts": wall_contacts, "wall_contact_times": contact_times[:50],
            "published": bridge.published, "final_pose": [float(t[0]) for t in rs.pose()],
            "steer_zero_offset_deg": [v for _, v in steer_zero_log],
            "steer_zero_episode_start_s": [t for t, _ in steer_zero_log],
            "scan_config": rs.scan_config(),       # every 2D lidar field in use, defaults included
            "scan_message": {"time_increment": scan_ti, "header_minus_step_s": scan_shift_ns * 1e-9, "range_min": range_min,
                             "range_max": range_max, "miss": args.scan_miss},
            "cost_ms_per_sim_second": {name: round(1e3 * v / max(rs.time, 1e-9), 1) for name, v in cost.items()},
            "stamps": _stamp_summary(args, sim_stamps, ready_late_ns, publish_lag_ns, stamp_jumps),
            "args": {k: v for k, v in vars(args).items() if isinstance(v, (str, int, float, bool)) or v is None},
        }
        demo.finish(summary)
        if world_info or cmd_map is not None:
            summary["world"] = dict(world_info, **({"command_map": cmd_map.describe()} if cmd_map is not None else {}))
        print(f"[ros2_sim] done: {json.dumps({k: summary[k] for k in ('sim_seconds', 'wall_seconds', 'rtf', 'late_steps', 'distance_m', 'v_max', 'wall_contacts', 'commands', 'published', 'cost_ms_per_sim_second')})}", flush=True)
        if sim_stamps:
            st = summary["stamps"]
            print(f"[ros2_sim] stamps: {json.dumps({k: st[k] for k in ('ready_late_ms', 'publish_lag_ms', 'jumps')})}", flush=True)
        if args.summary:
            with open(args.summary, "w") as f:
                json.dump(summary, f, indent=1)
        if trace:
            trace.close()
        sys.stdout.flush()
        # Closing Kit can block for minutes; the process has nothing left to save.
        os._exit(0)


if __name__ == "__main__":
    main()
    os._exit(0)
