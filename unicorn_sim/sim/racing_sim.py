"""One racing car with the real car's sensors on a map-defined track.

This is the simulation core shared by the ROS 2 bridge (``scripts/ros2_sim.py``) and the
f1tenth-gym-style Python environment (:mod:`unicorn_sim.sim.f110_env`).

All poses handed in and out are those of the **ROS base frame** (centre of the rear axle, the
stack's ``base_link``) in the map frame; the USD ``base_link`` body sits 0.166 m ahead of it.

Two ways to move the car:

``physx``
    The articulated car (suspension, four driven wheels, steering joints) simulated by the physics
    engine. Wheels get velocity targets, steering joints position targets.
``single_track``
    A planar single-track model integrates the motion and the articulation's root state is
    overwritten every step. The model is the one identified from real-car data (``sysid/``); the
    physics engine then only carries the sensors.

In both modes each car can get a steering zero offset that is drawn at every reset and held for the
episode, as the real car's zero moves from run to run (``RacingSimCfg.steer_zero_std_deg``).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np
import torch

from unicorn_sim.worlds.map_track import (
    GROUND_TILE, WALL_SHAPES, OccupancyMap, load_map, map_extent, spawn_ground_tiles, spawn_map_track,
)

LIDAR_GROUNDS: tuple[str, ...] = ("tiles", "plane")
""":attr:`RacingSimCfg.lidar_ground` values."""

if TYPE_CHECKING:
    from isaaclab.sim import SimulationContext


@dataclass
class RacingSimCfg:
    map_yaml: str = ""
    wall_height: float = 0.30
    wall_thickness: float = 0.15
    wall_shape: str = "pixel"
    """Wall geometry (``map_track.WALL_SHAPES``). ``"pixel"`` (default, as before 2026-11-15) extrudes the occupied
    map cells: a map line at a shallow angle to the grid becomes a 5 cm staircase (on map ``f`` a step every 1-2 m
    along the straights). ``"smooth"`` builds the walls along the smoothed boundary of the free space
    (``map_track.smooth_contours``): on map ``f`` within 3.5 cm of the cell edges (p95 2.2 cm, no mean offset), the
    straights without steps. Either way the walls are 0.15 m thick and wall contacts are measured from the
    occupancy map (:meth:`RacingSim.collisions`), not from the mesh."""
    lidar_ground: str = "tiles"
    """Floor the ray casters (2D lidar, Mid-360) intersect (:data:`LIDAR_GROUNDS`).

    ``"tiles"`` (the default since 2026-11-15): a mesh for the ray casters only, at z = 0, of 10 m tiles over
    the map image plus a margin on every side (100 m, or the longest sensor range + 10 m if that is more;
    without a map around the start pose), invisible and without collision
    (``map_track.spawn_ground_tiles``). Floor hits lie on z = 0 to a few µm. A sensor farther outside the map
    than the margin minus its range loses the floor beyond the tiles.

    ``"plane"`` gives the floor hits of earlier results bit for bit (``--lidar-ground plane`` in the
    scripts): the ray casters see the scene's ground asset, whose collision Plane Isaac Lab's ray caster turns
    into two triangles 2e6 m across (``isaaclab/utils/mesh.py`` ``_create_plane_trimesh``), merged with the
    asset's 100 m visual quad. warp intersects a ray with them in float32 relative to vertices 1e6 m away, so
    a ray that meets the floor at an angle stops up to about 0.25 m short and its hit lies up to 0.13 m above
    the floor (the nearer of the two surfaces wins, so it is never long). This reaches the Mid-360 floor
    points and a 2D scan whose rays meet the floor (``scan_tilt_deg``, body pitch), not the floor-return
    model (``scan_floor_tilt_deg``, computed from the laser pose).

    Walls, the physics ground and camera images are the same with either."""
    start_pose: tuple[float, float, float] = (0.0, 0.0, 0.0)
    """Start pose (x [m], y [m], yaw [rad]) of the ROS base frame in the map frame."""
    num_envs: int = 1
    """Number of cars. They share one track and do not collide with each other."""
    sensors: tuple[str, ...] = ("scan", "mid360", "camera", "imu")
    dynamics: str = "physx"
    suspension: str = "stock"
    """Suspension model of the physx car (``UNICORN_5.SUSPENSIONS``). ``"stock"`` (the default) is the USD
    as authored, bit for bit as before 2026-11-15: its loop-closing shock drives creep under the load, so the
    car rests near its stops and rolls 1.6 deg at 1.9 m/s^2 and up to 3.6 deg (the real car: 0.5 deg at
    3 m/s^2, 1.3 deg at 7 m/s^2). ``"real"``: a working spring and damper with the same rest pose, wider
    stops and an anti-roll bar per axle, so that roll and pitch per m/s^2 are the real car's
    (``UNICORN_5.apply_suspension``; ``--suspension real`` in the scripts). ``single_track`` ignores it."""
    wheel_actuator: str = "dc_motor"
    wheel_speed_source: str = "auto"
    """What :meth:`RacingSim.wheel_speed` (``/vesc/odom``, wheel odometry) reads: ``"motor"`` the O3 drivetrain's motor
    speed (``TireForces.vw``, what the car's VESC reports from the motor ERPM), ``"joint"`` the mean rear wheel joint
    velocity, ``"auto"`` motor with a tire model, joint without. Fix of 2026-11-29: with O3 the wheel joints only follow the
    drivetrain through a saturated velocity drive (0.4 N*m, gain 1000) and chatter about +-0.3 m/s from step to step, so the
    joint reading jumped in steps of up to 1.2 m/s (sampled at 100 Hz: flat for 0.1-0.5 s, then +-0.6 m/s) and dragged the
    stack's localization 0.6-0.9 m ahead under hard braking; ``"joint"`` keeps the old behaviour."""
    ground_friction: tuple[float, float] = (1.0, 0.9)
    """Static and dynamic friction of the ground material."""
    use_ackermann_split: bool = True
    """Give the inner and outer wheels different steering angles and speeds. Without it all four
    wheels are held at the same speed, which acts like locked differentials and makes the car
    understeer (yaw rate 0.75 instead of 0.81 rad/s for 0.10 rad at 3 m/s; kinematic 0.875)."""
    scan_noise_std: float = 0.0
    """Gaussian range noise of the 2D lidar [m]."""
    scan_tilt_deg: tuple[float, float] = (0.0, 0.0)
    """Mount tilt of the 2D lidar relative to the car body, ``(pitch, roll)`` [deg]: positive pitch
    points the front of the scan plane down, positive roll lifts its left side
    (``UNICORN_5.make_hokuyo``). ``(0, 0)`` (the default) keeps the scan plane parallel to the body.
    The real car's scan plane is 3.1 deg front-down and 0.5 deg left-down relative to the floor
    (laser 0.19 m above it); ``(2.95, -0.45)`` puts the floor returns at the real distances for a laser
    0.174-0.180 m high (``docs/ros2_bridge.md``). The physx car at rest has its laser at 0.1625 m (0.174 m
    was its height 0.1 s after the spawn drop, still settling; measured from the chassis pose 2026-11-15),
    single_track at 0.1795 m."""
    scan_from_laser: bool = True
    """Measure the 2D lidar ranges from the laser itself (the default since 2026-11-15). ``False``
    reproduces the scans of earlier results bit for bit (``--scan-from-body`` in the scripts): ranges
    measured from the chassis body origin (USD ``base_link``), 0.104 m behind and 0.091 m below the
    laser, because the ray caster's ``pos_w`` does not include the mount offset. That makes forward
    ranges 10.4 cm too long, sideways ones 0-2 cm and rearward (+-135 deg) ones 6-7 cm too short.
    The rays themselves start at the laser either way."""
    scan_max_range: float = 0.0
    """Largest range the 2D lidar returns [m]; farther hits are no return. 0 = ``UNICORN_5.LASER_RANGE[1]``
    (20 m). The real Hokuyo (UST-20LX) returns even the farthest walls of the 28 x 31 m test room (about
    25 m); 30 m is the value used for it."""
    scan_dropout: float = 0.0
    """Probability that a 2D lidar return is lost (no return), drawn per beam from its own random
    stream (the range noise stays as it was). 0 = never. The real Hokuyo loses 0.1 % of the returns
    below 8 m and 1-4 % at 8-22 m, away from the floor returns."""
    scan_floor_tilt_deg: tuple[float, float] = (0.0, 0.0)
    """Floor returns of a beam with a vertical extent, ``(pitch, roll)`` [deg] of the plane in which the
    beams' lower edge leaves the laser, relative to the car body (signs as ``scan_tilt_deg``).
    ``(0, 0)`` (the default) = no floor returns from this model.

    The rays stay as they are (level unless ``scan_tilt_deg``). For each beam the point where the
    lower edge meets the ground (the plane z = 0) is computed from the laser's pose, so it follows the
    chassis attitude and the laser height of every step: the same point a ray along the lower edge would
    hit on the flat ray-caster floor, but the ray itself still reaches the wall behind it. If that point
    comes before what the ray hits and is no farther than the far end of ``scan_floor_range``, the beam
    returns the floor with probability p(range) (``scan_floor_model``), or no return with probability
    ``scan_floor_lost``, and otherwise what the ray hit. On the real car the Hokuyo returns the floor
    3.0-5 m ahead in 13.7 % of its returns and sees the wall behind it, or nothing, in the other beams
    (a tilted ray would hide that wall). Needs ``scan_from_laser`` (the default). The real car's values:
    :data:`REAL_HOKUYO` (``docs/ros2_bridge.md``)."""
    scan_floor_model: str = "v1"
    """Floor-return probability of the ``scan_floor_tilt_deg`` model (:data:`FLOOR_MODELS`).

    ``"v1"`` (the default; 2026-11-14, bit for bit as before 2026-11-16): p falls linearly from
    ``scan_floor_prob`` at the near end of ``scan_floor_range`` to 0 at the far end; nearer than the near end p = 0.

    ``"v2"`` (2026-11-16, fitted to 38 real runs): p = ``scan_floor_prob`` / (1 + (r / ``scan_floor_r50``)^``scan_floor_k``)
    from the near end of ``scan_floor_range`` (the onset; p = 0 nearer) to its far end, and the lower edge's pitch and
    roll get a jitter (``scan_floor_jitter_deg``): the real floor line moves from scan to scan more than the chassis
    attitude explains (+-11 % in 1/r ahead on the scans where it can be fitted, more on the others)."""
    scan_floor_prob: float = 0.55
    """``scan_floor_tilt_deg`` model: v1 = probability of a floor return at the near end of ``scan_floor_range``;
    v2 = the log-logistic's plateau (p well before ``scan_floor_r50``)."""
    scan_floor_range: tuple[float, float] = (3.0, 5.4)
    """``scan_floor_tilt_deg`` model: ranges [m] in which the floor can be returned. The real Hokuyo's
    floor returns start abruptly at 3.0 m (hardly any nearer, in every run looked at). Beyond the far end the
    floor is neither returned nor makes the beam lost (v1: where p reaches 0; v2: 8 m, the farthest floor range the
    real labels resolve)."""
    scan_floor_lost: float = 0.16
    """``scan_floor_tilt_deg`` model: probability that a beam whose lower edge meets the floor before the far end
    of ``scan_floor_range`` (nearer than the near end included) and that does not return the floor returns nothing."""
    scan_floor_r50: float = 4.15
    """``scan_floor_model="v2"``: floor range [m] at which p falls to half of ``scan_floor_prob``."""
    scan_floor_k: float = 12.4
    """``scan_floor_model="v2"``: steepness of the log-logistic (a power of the range: the floor's echo weakens as
    about r^-3 at grazing incidence, so this is the detection threshold's sharpness)."""
    scan_floor_jitter_deg: tuple[float, float] = (0.0, 0.0)
    """``scan_floor_model="v2"``: standard deviation [deg] of a random pitch and roll of the lower edge, per car, a
    first-order (AR(1)) process in simulation time with time constant ``scan_floor_jitter_tau``, drawn from its own
    random stream at every :meth:`RacingSim.scan` call (independent draws when the simulation time did not advance
    since the last call). ``(0, 0)`` = none."""
    scan_floor_jitter_tau: float = 0.215
    """``scan_floor_model="v2"``: time constant [s] of ``scan_floor_jitter_deg`` (the real floor line's residual has
    a lag-1 correlation of 0.89 at 40 Hz)."""
    scan_sweep: bool = False
    """Per-beam timing of the 2D lidar (2026-11-16). ``False`` (the default, bit for bit as before): every beam of a
    :meth:`RacingSim.scan` is cast from the laser pose of that call, one instant.

    ``True``: as on the real Hokuyo UST-20LX, which turns at 40 Hz and measures beam i (counted from ``angle_min``,
    counter-clockwise) ``i * scan_time_increment`` after the first one. Each beam is cast from the laser pose at its own
    instant, interpolated between the physics steps (position linearly, orientation by normalised linear interpolation
    of the quaternions); the last beam is ``scan_sweep_lag`` before the call. At 8 m/s and 3 rad/s the first and last
    beams of a scan are then 15 cm and 3.2 deg apart, as on the car. The floor-return model uses the same per-beam
    poses; the random draws (noise, dropout, floor) are those of the one-instant scan. A reset car's pose history
    restarts at its new pose. Needs ``scan_from_laser``. :meth:`RacingSim.scan_beam_times` gives the beam instants."""
    scan_time_increment: float = 1.736111516947858e-05
    """``scan_sweep``: time between two beams [s]. The UST-20LX turns in 25 ms over 1440 steps; this is the real
    driver's ``time_increment`` (the float32 in its messages, 2 ulp above 0.025 / 1440), so 1081 beams span 18.75 ms."""
    scan_sweep_lag: float = 0.0
    """``scan_sweep``: time from the last beam to the :meth:`RacingSim.scan` call [s]; 0 = the sweep ends at the call.
    On the car a scan reaches the stack about 9.4 ms after its last beam (its header, stamped on arrival, is 28.18 ms
    after the first beam: 28.18 - 18.75)."""
    imu_noise: str = ""
    """Noise of the chassis IMU (:meth:`RacingSim.imu`, ``/imu/data``; the Mid-360's IMU is left as it is), 2026-11-16.
    ``""`` (the default) = none, bit for bit as before. ``"cv7"`` = the real car's MicroStrain CV7 (:data:`REAL_IMU_CV7`,
    the IMU slam_node uses on the car): white noise per sample, a gyro bias drawn per car at every reset, and while
    driving a band-limited vibration whose level per axis and band follows the speed (the real level minus what the
    physx chassis already has, in quadrature; all of the real level with ``single_track``, whose model IMU has none).
    Advanced once per physics step from its own random stream (``seed``, 4), so the other draws stay as they were."""
    mid360_points: int = 24_000
    mid360_downsample: int = 1
    camera_size: tuple[int, int] = (640, 480)
    camera_depth: bool = False
    camera_mount: tuple[float, float, float] | None = None
    """Camera position in the ROS base frame [m]; None = the USD's ``base_link/cam`` mount (bumper height)."""
    camera_pitch_deg: float = 0.0
    """Nose-down pitch of a ``camera_mount`` camera [deg]."""
    detection_box: bool = False
    """RoboRacer-style detection box on the chassis over the rear axle (12 x 12 x 20 cm, ``car.DETECTION_BOX_*``; visual
    only, no mass or collider)."""
    seed: int = 0
    """Seed of the random draws: scan noise, steering zero, scan dropout / floor returns, the floor jitter and the
    IMU noise (separate streams, so switching one on does not change the others)."""
    steer_zero_std_deg: float = 0.0
    """Spread of the steering zero from episode to episode [deg of front-wheel angle].

    At every reset each car draws a constant offset from N(``steer_zero_mean_deg``, this), clipped
    to mean +- 3 std, by which its actual steering angle differs from the commanded one for the
    whole episode (positive = left). ``physx``: added to the commanded angle before the Ackermann
    split. ``single_track``: shifts the model's servo zero through its gain, so the servo delay,
    lag and limits act as before. The real car's zero moves by 0.40 deg (std) from run to run
    (``sysid/README.md`` section 4). 0 = no offset (no draws)."""
    steer_zero_mean_deg: float = 0.0
    """Mean of that offset [deg], on top of what the dynamics mode already does: ``single_track``
    with the ``car`` conversion points the wheels 2.46 deg right at a zero command by itself."""
    ground_color: tuple[float, float, float] | None = (0.16, 0.17, 0.19)
    wall_color: tuple[float, float, float] = (1.0, 0.5, 0.0)
    light_intensity: float = 1200.0
    viz_hz: float = 30.0
    """How often an open visualizer (GUI window, livestream) is redrawn [Hz]. Lower it to keep real time with a window
    open (2026-11-29: the I104 room + duct track at 30 Hz ran at RTF 0.70-0.74 on the RTX 4080 SUPER)."""
    single_track_params: dict = field(default_factory=dict)
    vehicle_cfg_overrides: dict = field(default_factory=dict)
    """Keyword arguments for ``UNICORN_5.make_cfg`` (solver iterations, steering gains)."""
    chassis: str = "dw"
    """Articulated chassis of the physx car (``tire_forces.CHASSIS``): ``"dw"`` the SRC_dw double-wishbone car ``UNICORN_5``
    (the default), ``"light"`` the SRC_simple slider chassis ``UNICORN_light`` (fewer bodies, for throughput), ``"carbon"``
    the carbon-plate car ``UNICORN_carbon`` (2026-11-25, built from photos of its parts)."""
    tire_model: str = ""
    """Tire forces of the physx car (``tire_forces.TIRE_MODELS``). ``""`` (the default): PhysX contact friction, as before.
    ``"pacejka"`` (O3, 2026-11-23): zero ground friction and the fitted tire model and VESC drivetrain applied per wheel as
    external forces (``unicorn_sim/sim/tire_forces.py``); options in :attr:`tire_options`."""
    tire_options: dict = field(default_factory=dict)
    """``tire_forces.DEFAULT_OPTIONS`` keys for ``tire_model``: tire set (``tire``: normal / slick / taped), substeps, Fz source..."""
    raycast_extra_targets: tuple = ()
    """More prim paths the ray casters (2D lidar, Mid-360) intersect, e.g. the visual meshes of a hall spawned before
    ``sim.reset()`` (``unicorn_sim/worlds/hall/ros2_options.py``). Empty (the default): the floor and the map walls only."""
    steer_actuator: str = ""
    """Steering servo of the physx car (``steer_actuator.STEER_ACTUATORS``). ``""`` (the default): the command goes straight
    to the PhysX steering drive (about a 75 ms lag, no dead time), as before. ``"fitted"`` (2026-11-23): the fitted servo
    (dead time 54.5 ms, lag 10.4 ms, rate limit 21.1 rad/s) in front of a stiff steering drive
    (``unicorn_sim/sim/steer_actuator.py``); options in :attr:`steer_actuator_options`."""
    steer_actuator_options: dict = field(default_factory=dict)
    """``steer_actuator.DEFAULT_OPTIONS`` keys: delay, lag, rate, stiffness, damping, params_file."""
    spawn_spacing: float = 0.0
    """Grid spacing of the cars where they are spawned [m]. 0 (the default): all at the origin, as before. Hundreds of cars
    spawned on top of each other overflow PhysX's GPU found/lost aggregate-pair buffer (error at >= 512 cars); a few metres
    avoids it. Only the spawn changes: :meth:`RacingSim.reset` places the cars in world coordinates either way."""


SCAN_FIELDS: tuple[str, ...] = (
    "scan_from_laser", "scan_noise_std", "scan_max_range", "scan_dropout", "scan_tilt_deg",
    "scan_floor_tilt_deg", "scan_floor_prob", "scan_floor_range", "scan_floor_lost", "lidar_ground",
    "scan_floor_model", "scan_floor_r50", "scan_floor_k", "scan_floor_jitter_deg", "scan_floor_jitter_tau",
    "scan_sweep", "scan_time_increment", "scan_sweep_lag",
)
""":class:`RacingSimCfg` fields of the 2D lidar model and the floor the ray casters see (:meth:`RacingSim.scan_config`)."""

FLOOR_MODELS: tuple[str, ...] = ("v1", "v2")
""":attr:`RacingSimCfg.scan_floor_model` values."""

REAL_HOKUYO_V1: dict = {
    "scan_from_laser": True,
    "scan_max_range": 30.0,
    "scan_noise_std": 0.003,
    "scan_dropout": 0.005,
    "scan_floor_tilt_deg": (2.95, -0.45),
}
""":class:`RacingSimCfg` values of the 2026-11-14 real-like Hokuyo (``--scan-like-real v1``), bit for bit as
:data:`REAL_HOKUYO` was before 2026-11-16: from beam-by-beam comparisons with real scans at the same poses in the
same room (``scripts/compare_scan_real.py``, 2026-11-14; ``docs/ros2_bridge.md``): ranges from the laser origin,
walls up to 30 m, 3 mm range noise, 0.5 % of the returns lost, and floor returns 3.0-5.4 m ahead (``scan_floor_model``
v1 with its defaults prob 0.55, range 3.0-5.4 m, lost 0.16, set by hand) from a beam whose lower edge is tilted
2.95 deg front-down and 0.45 deg left-down for a simulated laser 0.174-0.180 m high. The physx car's laser sits at
0.162 m, where these angles put the floor 3.04 m ahead at cruise instead of the real 3.53 m (2026-11-16)."""

REAL_HOKUYO_V2: dict = {
    "scan_from_laser": True,
    "scan_max_range": 30.0,
    "scan_noise_std": 0.003,
    "scan_dropout": 0.005,
    "scan_floor_tilt_deg": (2.394, -0.539),
    "scan_floor_model": "v2",
    "scan_floor_prob": 0.823,
    "scan_floor_range": (3.0, 8.0),
    "scan_floor_r50": 4.145,
    "scan_floor_k": 12.41,
    "scan_floor_lost": 0.189,
    "scan_floor_jitter_deg": (0.492, 0.679),
    "scan_floor_jitter_tau": 0.215,
}
""":class:`RacingSimCfg` values of the real-like Hokuyo since 2026-11-16 (``--scan-like-real`` / ``v2``): as
:data:`REAL_HOKUYO_V1` for the walls, and the floor-return model v2 with every value fitted to the floor returns of
the 38 real runs of 2026-11-11 by ``scripts/fit_floor_returns.py`` (``docs/ros2_bridge.md``): the lower-edge tilt and
the jitter such that the physx car (``--suspension real``, laser 0.162 m above the floor at cruise) has the real floor
line (3.53 m straight ahead at cruise) and floor share, p(r) and the lost share from the real table of floor returns
by floor range."""

REAL_HOKUYO_V3: dict = {
    **REAL_HOKUYO_V2,
    "scan_sweep": True,
    "scan_time_increment": 1.736111516947858e-05,
    "scan_sweep_lag": 0.00943,
}
""":class:`RacingSimCfg` values of ``--scan-like-real v3`` (2026-11-16): :data:`REAL_HOKUYO_V2` and the real UST-20LX's per-beam
timing (``scan_sweep``) with the real driver's ``time_increment`` and the last beam 9.43 ms before the step that publishes the
scan (the car's header comes 28.18 ms after the first beam, 18.75 ms of which is the sweep), i.e. what ``ros2_sim.py
--scan-like-real v2 --scan-sweep`` sets. ``ros2_sim.py --scan-like-real v3`` also sends the real driver's LaserScan: the
no-return value 65.533 and the range limits 0.01 / 60 m (``docs/ros2_bridge.md``)."""

REAL_HOKUYO: dict = REAL_HOKUYO_V2
""":data:`REAL_HOKUYO_V2` (the real-like 2D lidar since 2026-11-16; :data:`REAL_HOKUYO_V1` before). ``--scan-like-real``
without a value is v2; v3 (:data:`REAL_HOKUYO_V3`) is chosen by name."""

REAL_HOKUYO_V2_POSE: dict = {"laser_height_m": 0.1623, "pitch_deg": 0.113, "roll_deg": 0.079}
"""Laser height above the floor and chassis attitude (pitch nose down +, roll left side up +) on which the tilt of
:data:`REAL_HOKUYO_V2` was fitted: the physx car (``--suspension real``) at cruise, medians of the fit's drive
(``scripts/fit_floor_returns.py``). :func:`floor_tilt_for` moves the tilt to another laser height."""


def floor_tilt_for(tilt_deg: tuple[float, float], laser_height: float, pitch_deg: float = 0.0, roll_deg: float = 0.0,
                   pose: dict = REAL_HOKUYO_V2_POSE) -> tuple[float, float]:
    """Lower-edge tilt (pitch, roll) [deg] that gives a laser ``laser_height`` above the floor, on a chassis at
    (``pitch_deg``, ``roll_deg``), the floor line that ``tilt_deg`` gives at ``pose``: the same ``1/r = A cos b + B sin b``
    with A = sin(p) / h and B = -cos(p) sin(q) / h (p, q = tilt + chassis attitude)."""
    p = math.radians(float(tilt_deg[0]) + pose["pitch_deg"])
    q = math.radians(float(tilt_deg[1]) + pose["roll_deg"])
    a = math.sin(p) / pose["laser_height_m"]
    b = -math.cos(p) * math.sin(q) / pose["laser_height_m"]
    p2 = math.asin(a * laser_height)
    q2 = -math.asin(b * laser_height / math.cos(p2))
    return round(math.degrees(p2) - pitch_deg, 3), round(math.degrees(q2) - roll_deg, 3)


def scan_options(like_real: bool | str | None = False, laser_height: float | None = None, **given) -> dict:
    """2D lidar fields of :class:`RacingSimCfg` from command-line options: :data:`REAL_HOKUYO_V1` when ``like_real``
    is ``"v1"``, :data:`REAL_HOKUYO_V2` when it is ``"v2"`` or ``True``, :data:`REAL_HOKUYO_V3` when it is ``"v3"``,
    nothing when it is false, then every given option that is not ``None`` on top of it.

    ``laser_height``: v2 and v3, for a car whose laser stands level at this height [m] instead of the physx car's
    (``single_track``: 0.1795 m; ``compare_scan_real.py`` renders): the tilt then gives the same floor line
    (:func:`floor_tilt_for`). ``None`` (the physx car) keeps :data:`REAL_HOKUYO_V2` as it is."""
    if like_real in (None, False, ""):
        out = {}
    elif like_real is True or like_real in ("v2", "v3"):
        out = dict(REAL_HOKUYO_V3 if like_real == "v3" else REAL_HOKUYO_V2)
        if laser_height is not None:
            out["scan_floor_tilt_deg"] = floor_tilt_for(out["scan_floor_tilt_deg"], laser_height)
    elif like_real == "v1":
        out = dict(REAL_HOKUYO_V1)
    else:
        raise ValueError(f"like_real must be False, True, 'v1', 'v2' or 'v3', got {like_real!r}")
    out.update({k: v for k, v in given.items() if v is not None})
    return out


def _yaw_from_quat_xyzw(q: torch.Tensor) -> torch.Tensor:
    x, y, z, w = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    return torch.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def _torch(x):
    """Tensor view of an Isaac Lab data property (ProxyArray in 3.0)."""
    return x.torch if hasattr(x, "torch") else x


class RacingSim:
    """Builds the scene and exposes commands, stepping and sensor read-out."""

    TRACK_PATH = "/World/Track"
    GROUND_PATH = "/World/ground"
    LIDAR_GROUND_PATH = "/World/LidarGround"
    """The ray casters' floor with ``lidar_ground="tiles"`` (:attr:`RacingSimCfg.lidar_ground`)."""
    LIDAR_GROUND_MARGIN = 100.0
    """Least distance [m] by which the tiled floor reaches beyond the map image on every side."""

    def __init__(self, cfg: RacingSimCfg, sim: "SimulationContext"):
        import isaaclab.sim as sim_utils
        from isaaclab.assets import AssetBaseCfg
        from isaaclab.scene import InteractiveSceneCfg
        from isaaclab.utils import configclass, instantiate, replace

        from unicorn_sim.sim.steer_actuator import vehicle_overrides
        from unicorn_sim.sim.tire_forces import car_module, scene_members

        car = car_module(cfg.chassis)

        self.cfg = cfg
        self.sim = sim
        self.car = car
        self.dt = float(sim.get_physics_dt())
        self.device = sim.device
        self.time = 0.0
        self.step_count = 0
        self._gen = torch.Generator(device="cpu").manual_seed(cfg.seed)
        if cfg.steer_zero_std_deg < 0.0:
            raise ValueError(f"steer_zero_std_deg must be >= 0, got {cfg.steer_zero_std_deg}")
        if cfg.wall_shape not in WALL_SHAPES:
            raise ValueError(f"wall_shape must be one of {WALL_SHAPES}, got {cfg.wall_shape!r}")
        if cfg.lidar_ground not in LIDAR_GROUNDS:
            raise ValueError(f"lidar_ground must be one of {LIDAR_GROUNDS}, got {cfg.lidar_ground!r}")
        if cfg.suspension not in car.SUSPENSIONS:
            raise ValueError(f"suspension must be one of {car.SUSPENSIONS}, got {cfg.suspension!r}")
        self._steer_zero_rng = np.random.default_rng([cfg.seed % 2**64, 1])   # any int seed; not the scan stream
        if not 0.0 <= cfg.scan_dropout < 1.0:
            raise ValueError(f"scan_dropout must be in [0, 1), got {cfg.scan_dropout}")
        self._floor_on = tuple(cfg.scan_floor_tilt_deg) != (0.0, 0.0)
        if cfg.scan_floor_model not in FLOOR_MODELS:
            raise ValueError(f"scan_floor_model must be one of {FLOOR_MODELS}, got {cfg.scan_floor_model!r}")
        self._floor_jitter = None
        if self._floor_on:
            if not cfg.scan_from_laser:
                raise ValueError("scan_floor_tilt_deg needs scan_from_laser (ranges measured from the laser)")
            f_lo, f_hi = (float(v) for v in cfg.scan_floor_range)
            if not 0.0 <= f_lo < f_hi:
                raise ValueError(f"scan_floor_range must be (near, far) with 0 <= near < far, got {cfg.scan_floor_range}")
            if not (0.0 <= cfg.scan_floor_prob <= 1.0 and 0.0 <= cfg.scan_floor_lost <= 1.0):
                raise ValueError("scan_floor_prob and scan_floor_lost must be in [0, 1]")
            amin, ainc, nbeam = self.scan_geometry()
            th = amin + ainc * np.arange(nbeam)
            p, r = (math.radians(float(v)) for v in cfg.scan_floor_tilt_deg)
            # beam directions of the lower edge in the body frame: Ry(pitch) Rx(roll) (cos th, sin th, 0)
            u = np.stack([np.cos(th), np.sin(th) * math.cos(r), np.sin(th) * math.sin(r)], axis=-1)
            d = np.stack([u[:, 0] * math.cos(p) + u[:, 2] * math.sin(p), u[:, 1],
                          -u[:, 0] * math.sin(p) + u[:, 2] * math.cos(p)], axis=-1)
            self._floor_dirs = torch.tensor(d, dtype=torch.float32, device=self.device)
            if cfg.scan_floor_model == "v2":
                if not (cfg.scan_floor_r50 > 0.0 and cfg.scan_floor_k > 0.0 and cfg.scan_floor_jitter_tau > 0.0):
                    raise ValueError("scan_floor_r50, scan_floor_k and scan_floor_jitter_tau must be > 0")
                sj = tuple(float(v) for v in cfg.scan_floor_jitter_deg)
                if min(sj) < 0.0:
                    raise ValueError(f"scan_floor_jitter_deg must be >= 0, got {cfg.scan_floor_jitter_deg}")
                if sj != (0.0, 0.0):
                    # lower-edge pitch / roll jitter per car (AR(1) in simulation time), its own random stream
                    self._floor_jitter = np.zeros((cfg.num_envs, 2))
                    self._floor_jitter_sd = np.radians(np.array(sj))
                    self._floor_jitter_t: float | None = None
                    self._floor_jitter_rng = np.random.default_rng([cfg.seed % 2**64, 3])
                    self._floor_th = torch.tensor(th, dtype=torch.float32, device=self.device)
                    self._floor_tilt = (p, r)
        # Beam dropout has its own random stream: switching it on leaves the range noise as it was.
        self._scan_drop_rng = np.random.default_rng([cfg.seed % 2**64, 2])
        # Chassis IMU noise (imu_noise), its own random stream as well.
        self._imu_noise = None
        if cfg.imu_noise:
            from unicorn_sim.sim.imu_noise import IMU_NOISE_MODELS, ImuNoise

            if cfg.imu_noise not in IMU_NOISE_MODELS:
                raise ValueError(f"imu_noise must be '' or one of {tuple(IMU_NOISE_MODELS)}, got {cfg.imu_noise!r}")
            self._imu_noise = ImuNoise(IMU_NOISE_MODELS[cfg.imu_noise], cfg.num_envs, self.dt,
                                       np.random.default_rng([cfg.seed % 2**64, 4]), cfg.dynamics)
        self._scan_max = float(cfg.scan_max_range) if cfg.scan_max_range > 0.0 else float(car.LASER_RANGE[1])
        # laser origin in the USD base_link frame (the ray caster's pos_w is that body's origin)
        self._laser_usd = torch.tensor(
            [p + o for p, o in zip(car.LASER_MOUNT, car.ROS_BASE_IN_USD_BASE)], dtype=torch.float32, device=self.device
        )
        # Per-beam timing (scan_sweep): how long before the scan() call each beam is measured [s], and the chassis
        # pose history of the last physics steps it is interpolated in (filled by reset() and step()).
        self._sweep = bool(cfg.scan_sweep) and "scan" in cfg.sensors
        self._hist = None
        if self._sweep:
            if not cfg.scan_from_laser:
                raise ValueError("scan_sweep needs scan_from_laser (ranges measured from the laser)")
            if not (cfg.scan_time_increment > 0.0 and cfg.scan_sweep_lag >= 0.0):
                raise ValueError("scan_time_increment must be > 0 and scan_sweep_lag >= 0")
            nbeam = self.scan_geometry()[2]
            back = cfg.scan_sweep_lag + cfg.scan_time_increment * (nbeam - 1 - np.arange(nbeam))
            self._sweep_back = np.asarray(back, dtype=np.float64)
            from collections import deque

            self._hist = deque(maxlen=int(math.ceil(float(back[0]) / self.dt)) + 2)

        # --- track from the occupancy map
        self.map: OccupancyMap | None = None
        if cfg.map_yaml:
            self.map = load_map(cfg.map_yaml)
            spawn_map_track(self.TRACK_PATH, self.map, height=cfg.wall_height, color=cfg.wall_color,
                            shape=cfg.wall_shape)
        # --- the floor the ray casters intersect (RacingSimCfg.lidar_ground), then the walls
        targets = []
        self.lidar_ground_extent: tuple[float, float, float, float] | None = None
        if cfg.lidar_ground == "plane":
            targets.append(self.GROUND_PATH)
        elif "scan" in cfg.sensors or "mid360" in cfg.sensors:
            reach = max(self._scan_max if "scan" in cfg.sensors else 0.0,
                        float(car.LIVOX_RANGE[1]) if "mid360" in cfg.sensors else 0.0)
            margin = max(self.LIDAR_GROUND_MARGIN, reach + GROUND_TILE)
            if self.map is not None:
                x0, x1, y0, y1 = map_extent(self.map)
            else:
                x0 = x1 = float(cfg.start_pose[0])
                y0 = y1 = float(cfg.start_pose[1])
            self.lidar_ground_extent = (x0 - margin, x1 + margin, y0 - margin, y1 + margin)
            spawn_ground_tiles(self.LIDAR_GROUND_PATH, self.lidar_ground_extent)
            targets.append(self.LIDAR_GROUND_PATH)
        if self.map is not None:
            targets.append(self.TRACK_PATH)
        targets.extend(cfg.raycast_extra_targets)

        # --- scene
        robot_ns = "{ENV_REGEX_NS}/Robot"
        members: dict = {
            "ground": AssetBaseCfg(
                prim_path=self.GROUND_PATH,
                spawn=sim_utils.GroundPlaneCfg(
                    color=cfg.ground_color,
                    physics_material=sim_utils.RigidBodyMaterialCfg(
                        static_friction=cfg.ground_friction[0],
                        dynamic_friction=cfg.ground_friction[1],
                        restitution=0.0,
                    ),
                ),
            ),
            "light": AssetBaseCfg(
                prim_path="/World/Light", spawn=sim_utils.DomeLightCfg(intensity=cfg.light_intensity, color=(0.9, 0.9, 0.9))
            ),
            "robot": replace(car.make_cfg(cfg.wheel_actuator, **vehicle_overrides(cfg)), prim_path=robot_ns),
        }
        if cfg.detection_box:
            if not hasattr(car, "make_detection_box"):
                raise ValueError(f"detection_box: {car.__name__} has no detection box")
            members["detection_box"] = car.make_detection_box(robot_ns)
        if "scan" in cfg.sensors:
            hokuyo = {}
            if tuple(cfg.scan_tilt_deg) != (0.0, 0.0):
                hokuyo["tilt_deg"] = tuple(float(v) for v in cfg.scan_tilt_deg)
            if cfg.scan_max_range > 0.0:
                hokuyo["max_distance"] = float(cfg.scan_max_range)
            members["scan"] = replace(car.make_hokuyo(robot_ns, targets, **hokuyo), update_period=0.0)
        # Mount (position, xyzw rotation) of each ray caster in the USD base_link frame: the ray
        # caster bakes it into its rays only, its pos_w / quat_w are those of base_link.
        self._mounts: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
        if "mid360" in cfg.sensors:
            members["mid360"] = replace(
                car.make_mid360(
                    robot_ns, targets, points_per_frame=cfg.mid360_points, downsample=cfg.mid360_downsample
                ),
                update_period=0.0,
            )
            off = members["mid360"].offset
            self._mounts["mid360"] = (
                torch.tensor(tuple(off.pos), dtype=torch.float32, device=self.device),
                torch.tensor(tuple(off.rot), dtype=torch.float32, device=self.device),
            )
        if "camera" in cfg.sensors:
            types = ("rgb", "distance_to_image_plane") if cfg.camera_depth else ("rgb",)
            members["camera"] = replace(
                car.make_camera(robot_ns, width=cfg.camera_size[0], height=cfg.camera_size[1], data_types=types,
                                mount=cfg.camera_mount, pitch_deg=cfg.camera_pitch_deg),
                update_period=0.0,
            )
        if "imu" in cfg.sensors:
            members["imu"] = replace(car.make_imu(robot_ns), update_period=0.0)
            if "mid360" in cfg.sensors:
                # the Mid-360 has its own IMU, published by the real driver on /livox/imu
                members["imu_livox"] = replace(car.make_imu(robot_ns, mount=car.LIVOX_MOUNT), update_period=0.0)

        scene_members(cfg, members, robot_ns)
        scene_cls = configclass(type("RacingSceneCfg", (InteractiveSceneCfg,), members))
        self.scene = instantiate(
            scene_cls(num_envs=cfg.num_envs, env_spacing=float(cfg.spawn_spacing), replicate_physics=True, lazy_sensor_update=True)
        )
        self.robot = self.scene["robot"]
        self.num_envs = cfg.num_envs
        # suspension model: authored on the spawned stage before the simulation starts (stock: nothing)
        self._arb_ids: list[int] | None = None
        if cfg.dynamics == "physx" and cfg.suspension != "stock":
            car.apply_suspension([f"{p}/Robot" for p in self.scene.env_prim_paths], cfg.suspension)
        self._has = {k: (k in cfg.sensors) for k in ("scan", "mid360", "camera", "imu")}
        self._has["imu_livox"] = "imu" in cfg.sensors and "mid360" in cfg.sensors

        self._cmd_speed = torch.zeros(self.num_envs, device=self.device)
        self._cmd_steer = torch.zeros(self.num_envs, device=self.device)
        # Steering zero offset of each car in the current episode [rad, positive = left]: actual
        # minus commanded front-wheel angle, drawn at every reset (RacingSimCfg.steer_zero_std_deg).
        self.steer_zero_offset = torch.zeros(self.num_envs, device=self.device)
        self._wheel_odom = torch.zeros(self.num_envs, 3, device=self.device)   # x, y, yaw
        self._root_buf = torch.zeros(self.num_envs, 7, device=self.device)
        self._has_viz = bool(sim.has_active_visualizers())
        self._render_every = max(1, int(round(1.0 / (max(cfg.viz_hz, 0.1) * self.dt))))
        off = car.ROS_BASE_IN_USD_BASE
        self._ros_off = torch.tensor(off, device=self.device, dtype=torch.float32)
        self._occluders: list = []   # add_occluder(): moving things the ray casters cannot see by themselves
        self._single_track = None
        self.tires = None                  # O3 tire adapter (start(), with tire_model)
        self._graph_step = None            # O3 CUDA-graph step (start(), tire_options["cuda_graph"])
        self.steer_act = None              # fitted steering servo (start(), steer_actuator)
        self._sus_targets = None           # slider preload of the light chassis (start())
        self._last_clearance = None
        self._prev_clearance = None
        self._model_wall_hit = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self._model_imu_prev: dict = {}
        z3 = torch.zeros(self.num_envs, 3, device=self.device)
        g3 = z3.clone()
        g3[:, 2] = 9.80665
        self._model_imu = {"imu": (z3, g3), "imu_livox": (z3, g3)}
        self._edt = self._distance_field()
        x0, x1 = self.FOOTPRINT_X
        hw = self.FOOTPRINT_HALF_WIDTH
        xs = np.linspace(x0, x1, int(np.ceil((x1 - x0) / 0.065)) + 1)
        ys = np.linspace(-hw, hw, int(np.ceil(2 * hw / 0.065)) + 1)
        outline = [(x, -hw) for x in xs] + [(x, hw) for x in xs] + [(x0, y) for y in ys[1:-1]] + [(x1, y) for y in ys[1:-1]]
        self._outline = torch.tensor(outline, dtype=torch.float32, device=self.device)   # (P, 2)

    # ------------------------------------------------------------------ walls
    FOOTPRINT_X = (-0.08, 0.44)
    """Extent of the car body along its axis in the ROS base frame [m]."""
    FOOTPRINT_HALF_WIDTH = 0.15

    def _distance_field(self) -> torch.Tensor | None:
        """Distance from each cell centre to the nearest occupied cell [m], row 0 at the bottom."""
        if self.map is None:
            return None
        from scipy.ndimage import distance_transform_edt

        edt = distance_transform_edt(~self.map.occupied()) * self.map.resolution
        return torch.as_tensor(edt, dtype=torch.float32, device=self.device)

    def collisions(self, x: torch.Tensor | None = None, y: torch.Tensor | None = None,
                   yaw: torch.Tensor | None = None) -> torch.Tensor:
        """True where the car body is within one map cell of a wall.

        Points on the outline of the body are looked up in the map: a point in an occupied cell or
        in a cell next to one counts (the physical wall surface is the cell boundary, so a car
        pressed against it never enters the occupied cell itself). Poses default to the current ones.
        """
        if x is None:
            x, y, yaw = self.pose()
        if self._edt is None:
            return torch.zeros_like(x, dtype=torch.bool)
        m = self.map
        ox, oy, oyaw = m.origin
        c, s = torch.cos(yaw).unsqueeze(-1), torch.sin(yaw).unsqueeze(-1)
        fx, fy = self._outline[:, 0].unsqueeze(0), self._outline[:, 1].unsqueeze(0)
        px = x.unsqueeze(-1) + c * fx - s * fy - ox
        py = y.unsqueeze(-1) + s * fx + c * fy - oy
        if oyaw != 0.0:
            co, so = math.cos(-oyaw), math.sin(-oyaw)
            px, py = co * px - so * py, so * px + co * py
        h, w = self._edt.shape
        ix = torch.clamp(torch.floor(px / m.resolution).long(), 0, w - 1)
        iy = torch.clamp(torch.floor(py / m.resolution).long(), 0, h - 1)
        self._last_clearance = self._edt[iy, ix].min(dim=-1).values
        return self._last_clearance <= 1.01 * m.resolution

    def wall_contact(self) -> torch.Tensor:
        """True for the cars touching a wall now.

        Physics-engine cars: the body is within one map cell of a wall. Model-driven cars: the last
        step was undone because it ran into a wall.
        """
        if self._single_track is not None:
            return self._model_wall_hit
        return self.collisions()

    def clearance(self) -> torch.Tensor | None:
        """Smallest wall distance over the body outline from the last :meth:`collisions` call [m]."""
        return self._last_clearance

    # ------------------------------------------------------------------ lifecycle
    def start(self) -> None:
        """Call once after ``sim.reset()``."""
        names = list(self.robot.joint_names)
        self._wheel_ids = [names.index(n) for n in self.car.WHEEL_JOINTS]
        self._steer_ids = [names.index(n) for n in self.car.STEER_JOINTS]
        self._rear_ids = [names.index(n) for n in self.car.WHEEL_JOINTS[2:]]     # rl, rr
        if self.cfg.dynamics == "physx" and self.cfg.suspension == "real" and self.car.UNDER_ARM_JOINT_PRIMS:
            # the lower-arm pivots, found by prim path (their joint names are all "RevoluteJoint")
            if self.robot.data.has_joint_ordering:
                raise RuntimeError("suspension='real' expects the backend joint order (no joint reordering)")
            paths = list(self.robot.root_view.dof_paths[0])
            self._arb_ids = []
            for tail in self.car.UNDER_ARM_JOINT_PRIMS:
                hits = [i for i, p in enumerate(paths) if p.endswith("/" + tail)]
                if len(hits) != 1:
                    raise RuntimeError(f"lower-arm pivot {tail}: {len(hits)} matches in {paths}")
                self._arb_ids.append(hits[0])
            self._arb_ref = torch.tensor(self.car.ARB_REFERENCE_ANGLES, dtype=torch.float32, device=self.device)
            self._arb_pair = torch.tensor([1, 0, 3, 2], device=self.device)       # the other lower arm of the same axle
            self._arb_idx = torch.tensor(self._arb_ids, device=self.device)      # (tensor indices: CUDA-graph capturable)
        if self.cfg.dynamics == "single_track":
            from unicorn_sim.sim.single_track import SingleTrackDriver

            self._single_track = SingleTrackDriver(
                self.num_envs, self.device, self.cfg.single_track_params, dt=self.dt
            )
        elif self.cfg.dynamics != "physx":
            raise ValueError(f"unknown dynamics {self.cfg.dynamics!r}")
        self._sus_targets = None
        if self.cfg.dynamics == "physx" and getattr(self.car, "SUSPENSION_TARGETS", None):
            self._sus_ids = [names.index(n) for n in self.car.SUSPENSION_JOINTS]
            self._sus_targets = torch.tensor(self.car.SUSPENSION_TARGETS, dtype=torch.float32, device=self.device).repeat(self.num_envs, 1)
        from unicorn_sim.sim.steer_actuator import make_steer_actuator
        from unicorn_sim.sim.tire_forces import make_adapter, make_graph_step

        self.steer_act = make_steer_actuator(self)
        self.tires = make_adapter(self)
        self._graph_step = make_graph_step(self)
        self.reset()

    def reset(self, pose: tuple[float, float, float] | torch.Tensor | None = None, env_ids=None) -> None:
        """Put the car(s) at ``pose`` (ROS base frame in the map frame) at rest.

        Starts a new episode for these cars: each draws its steering zero offset
        (:attr:`steer_zero_offset`) when ``steer_zero_std_deg`` or ``steer_zero_mean_deg`` is set.
        """
        if env_ids is None:
            env_ids = torch.arange(self.num_envs, device=self.device)
        n = len(env_ids)
        if pose is None:
            pose = self.cfg.start_pose
        pose_t = torch.as_tensor(pose, dtype=torch.float32, device=self.device).reshape(-1, 3).expand(n, 3)
        x, y, yaw = pose_t[:, 0], pose_t[:, 1], pose_t[:, 2]
        c, s = torch.cos(yaw), torch.sin(yaw)
        ox, oy, _ = self.car.ROS_BASE_IN_USD_BASE
        root = torch.zeros(n, 7, device=self.device)
        root[:, 0] = x - (c * ox - s * oy)
        root[:, 1] = y - (s * ox + c * oy)
        root[:, 2] = self.car.INIT_HEIGHT
        root[:, 5] = torch.sin(0.5 * yaw)   # quaternion (x, y, z, w)
        root[:, 6] = torch.cos(0.5 * yaw)
        self.robot.write_root_pose_to_sim_index(root_pose=root, env_ids=env_ids)
        if self._hist is not None:
            self._sweep_reset(env_ids, root)
        self.robot.write_root_velocity_to_sim_index(root_velocity=torch.zeros(n, 6, device=self.device), env_ids=env_ids)
        jp = _torch(self.robot.data.default_joint_pos)[env_ids].clone()
        jv = torch.zeros_like(jp)
        self.robot.write_joint_position_to_sim_index(position=jp, env_ids=env_ids)
        self.robot.write_joint_velocity_to_sim_index(velocity=jv, env_ids=env_ids)
        self._cmd_speed[env_ids] = 0.0
        self._cmd_steer[env_ids] = 0.0
        self._wheel_odom[env_ids] = 0.0
        zero = self._draw_steer_zero(n)
        self.steer_zero_offset[env_ids] = torch.as_tensor(zero, dtype=torch.float32, device=self.device)
        if self._imu_noise is not None:
            self._imu_noise.reset(torch.as_tensor(env_ids).cpu().numpy())
        if self._single_track is not None:
            self._single_track.reset(env_ids, pose_t, steer_zero_offset=zero)
            self._model_imu_prev.clear()
        if getattr(self, "tires", None) is not None:
            self.tires.reset(env_ids)
        if getattr(self, "steer_act", None) is not None:
            self.steer_act.reset(env_ids, self.steer_zero_offset[env_ids])
        self.scene.reset(env_ids)

    def _sweep_reset(self, env_ids, root: torch.Tensor) -> None:
        """Pose history of the per-beam scan timing for cars just put at ``root`` (n, 7: USD base_link position and
        xyzw quaternion): their whole history becomes that pose, so a sweep never interpolates across a reset."""
        ids = torch.as_tensor(env_ids).cpu().numpy().astype(np.int64).reshape(-1)
        r = root.detach().cpu().numpy().astype(np.float64)
        if not self._hist:
            pos = np.zeros((self.num_envs, 3))
            quat = np.zeros((self.num_envs, 4))
            quat[:, 3] = 1.0
            pos[ids], quat[ids] = r[:, :3], r[:, 3:7]
            for k in range(self._hist.maxlen):
                self._hist.append((self.time - (self._hist.maxlen - 1 - k) * self.dt, pos.copy(), quat.copy()))
            return
        for _, pos, quat in self._hist:
            pos[ids] = r[:, :3]
            quat[ids] = r[:, 3:7]

    def _draw_steer_zero(self, n: int) -> np.ndarray:
        """Steering zero offsets of ``n`` cars starting an episode [rad]: N(mean, std) in degrees,
        clipped to mean +- 3 std. Draws nothing when the std is 0."""
        mean, std = self.cfg.steer_zero_mean_deg, self.cfg.steer_zero_std_deg
        z = np.clip(self._steer_zero_rng.standard_normal(n), -3.0, 3.0) if std > 0.0 else np.zeros(n)
        return np.radians(mean + std * z)

    # ------------------------------------------------------------------ control
    def set_command(self, speed, steer) -> None:
        """Ackermann command: speed [m/s] and steering angle [rad] of the bicycle model."""
        self._cmd_speed[:] = torch.as_tensor(speed, dtype=torch.float32, device=self.device)
        self._cmd_steer[:] = torch.as_tensor(steer, dtype=torch.float32, device=self.device).clamp(
            -self.car.MAX_STEER, self.car.MAX_STEER
        )

    def _apply_physx(self) -> None:
        if self._graph_step is not None:
            self._graph_step()            # O3 with tire_options["cuda_graph"]: _physx_targets replayed as one CUDA graph
            return
        self._write_physx_targets(*self._physx_targets())

    def _physx_targets(self):
        """This physics step's joint targets, pure tensor maths: wheel speeds (N, 4), steering angles (N, 2) and the
        anti-roll-bar efforts (N, 4) or None; with ``tire_model`` also the tire wrenches (kept in the adapter)."""
        # The actual bicycle-model angle is the command plus the episode's zero offset; splitting it
        # (not the command) keeps the wheel angles and wheel speeds consistent with the real turn.
        v, d = self._cmd_speed, self._cmd_steer + self.steer_zero_offset
        if self.steer_act is not None:
            d = self.steer_act.step(d)                              # fitted servo: dead time, lag, rate limit
        r = self.car.WHEEL_RADIUS
        if self.cfg.use_ackermann_split:
            from unicorn_sim.wheel_control import AckermannParams, ackermann_split, wheel_velocities

            p = AckermannParams(
                wheelbase=self.car.WHEELBASE, track_width=self.car.TRACK_WIDTH, wheel_radius=r,
                max_steer=self.car.MAX_STEER, max_speed=100.0,
            )
            wheel = wheel_velocities(v, d, p)                       # (N, 4) fl fr rl rr
            dl, dr = ackermann_split(d, p)
            steer = torch.stack([dl, dr], dim=-1)
        else:
            wheel = (v / r).unsqueeze(-1).expand(self.num_envs, 4).contiguous()
            steer = d.unsqueeze(-1).expand(self.num_envs, 2).contiguous()
        if self.tires is not None:
            wheel = self.tires.compute_wrench(v)                    # O3: wheel speeds of the drivetrain and the tire wrenches
        tau = None
        if self._arb_ids is not None:
            # anti-roll bars, every physics step: the lower-arm joint axes are mirrored left/right, so the sum of
            # the two arms' angles (from the bars' rest angles) is the left/right travel difference of the axle
            q = _torch(self.robot.data.joint_pos)[:, self._arb_idx] - self._arb_ref
            qd = _torch(self.robot.data.joint_vel)[:, self._arb_idx]
            pair = self._arb_pair
            tau = (-self.car.REAL_ARB_STIFFNESS * (q + q[:, pair]) - self.car.REAL_ARB_DAMPING * (qd + qd[:, pair])).contiguous()
        return wheel, steer, tau

    def _write_physx_targets(self, wheel, steer, tau) -> None:
        if self.tires is not None:
            self.tires.write_wrench()
        cmd = self.robot.actuators.target_command
        cmd.set_velocity_index(value=wheel, joint_ids=self._wheel_ids)
        cmd.set_position_index(value=steer, joint_ids=self._steer_ids)
        if self._sus_targets is not None:
            cmd.set_position_index(value=self._sus_targets, joint_ids=self._sus_ids)     # light chassis: spring preload
        if tau is not None:
            cmd.set_effort_index(value=tau, joint_ids=self._arb_ids)

    def step(self, render: bool | None = None) -> None:
        """Advance one physics step with the current command.

        Args:
            render: Refresh the visualizers after this step. ``None`` refreshes them at about 30 Hz
                when a visualizer is open. Camera sensors do not need it: reading one renders.
        """
        if render is None:
            render = self._has_viz and (self.step_count % self._render_every == 0)
        if self._single_track is None:
            self._apply_physx()
            self.scene.write_data_to_sim()
            self.sim.step(render=render)
        else:
            # The model moves the car: the pose is written and the kinematics refreshed; the
            # physics engine does not integrate anything in this mode.
            self._apply_single_track()
            self.sim.forward()
            if render:
                self.sim.render()
        self.scene.update(self.dt)
        self.time += self.dt
        self.step_count += 1
        self._integrate_wheel_odom()
        if self._imu_noise is not None:
            # vibration level from the chassis speed (numpy: torch's thread pool costs more than these tiny ops)
            if self._single_track is not None:
                vx, vy, _ = self._single_track.twist()
                speed = np.hypot(vx.cpu().numpy(), vy.cpu().numpy())
            else:
                speed = np.linalg.norm(_torch(self.robot.data.root_link_lin_vel_b).cpu().numpy()[:, :2], axis=1)
            self._imu_noise.advance(speed)
        if self._hist is not None:
            # chassis (USD base_link) pose at this step for the per-beam scan timing, float64 copies (on the CPU device
            # the data are views of buffers the simulator overwrites)
            self._hist.append((self.time, _torch(self.robot.data.root_link_pos_w).cpu().numpy().astype(np.float64),
                               _torch(self.robot.data.root_link_quat_w).cpu().numpy().astype(np.float64)))

    def _apply_single_track(self) -> None:
        st = self._single_track
        before = st.cg_pose()
        st.step(self._cmd_speed, self._cmd_steer, self.dt)
        # The model knows no walls. A step that brings the body closer to a wall it already touches
        # is undone and the car is left at rest; steps that move away are allowed, so the car can
        # still back out.
        hit = self.collisions(*st.pose())
        if self._prev_clearance is not None:
            hit = hit & (self._last_clearance < self._prev_clearance - 1e-6)
        if bool(hit.any()):
            st.stop(hit.cpu().numpy(), *before)
            self.collisions(*st.pose())
        self._model_wall_hit = hit
        self._prev_clearance = self._last_clearance
        x, y, yaw = st.pose()
        vx, vy, wz = st.twist()
        self._update_model_imu(vx, vy, wz)
        c, s = torch.cos(yaw), torch.sin(yaw)
        ox, oy, oz = self.car.ROS_BASE_IN_USD_BASE
        n = self.num_envs
        root = self._root_buf
        root[:, 0] = x - (c * ox - s * oy)
        root[:, 1] = y - (s * ox + c * oy)
        root[:, 2] = self.car.WHEEL_RADIUS - oz
        root[:, 5] = torch.sin(0.5 * yaw)
        root[:, 6] = torch.cos(0.5 * yaw)
        self.robot.write_root_pose_to_sim_index(root_pose=root)

    def _update_model_imu(self, vx: torch.Tensor, vy: torch.Tensor, wz: torch.Tensor) -> None:
        """IMU readings of the planar model (the articulation's own motion is overwritten every
        step in this mode, so the physics-based IMU sensor would report nonsense).

        Specific force at a mount point p in the vehicle frame: a = dv_p/dt + w x v_p, plus gravity
        on z. Roll and pitch do not exist in the model.
        """
        out = {}
        for name, mount in (("imu", self.car.IMU_MOUNT), ("imu_livox", self.car.LIVOX_MOUNT)):
            vpx = vx - wz * mount[1]
            vpy = vy + wz * mount[0]
            prev = self._model_imu_prev.get(name)
            if prev is None:
                ax, ay = torch.zeros_like(vx), torch.zeros_like(vx)
            else:
                ax = (vpx - prev[0]) / self.dt - wz * vpy
                ay = (vpy - prev[1]) / self.dt + wz * vpx
            self._model_imu_prev[name] = (vpx, vpy)
            gyro = torch.stack([torch.zeros_like(wz), torch.zeros_like(wz), wz], dim=-1)
            acc = torch.stack([ax, ay, torch.full_like(ax, 9.80665)], dim=-1)
            out[name] = (gyro, acc)
        self._model_imu = out

    # ------------------------------------------------------------------ state
    def pose(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """``(x, y, yaw)`` of the ROS base frame in the map frame, each of shape (num_envs,)."""
        if self._single_track is not None:
            return self._single_track.pose()
        pos = _torch(self.robot.data.root_link_pos_w)
        quat = _torch(self.robot.data.root_link_quat_w)
        yaw = _yaw_from_quat_xyzw(quat)
        c, s = torch.cos(yaw), torch.sin(yaw)
        ox, oy = self._ros_off[0], self._ros_off[1]
        return pos[:, 0] + c * ox - s * oy, pos[:, 1] + s * ox + c * oy, yaw

    def twist(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """``(vx, vy, yaw_rate)`` of the ROS base frame, expressed in that frame."""
        if self._single_track is not None:
            return self._single_track.twist()
        v = _torch(self.robot.data.root_link_lin_vel_b)
        w = _torch(self.robot.data.root_link_ang_vel_b)
        ox, oy = self._ros_off[0], self._ros_off[1]
        wz = w[:, 2]
        return v[:, 0] - wz * oy, v[:, 1] + wz * ox, wz

    def attitude(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """``(roll, pitch, height)`` of the chassis (USD base_link) [rad, rad, m]: roll > 0 lifts the left side,
        pitch > 0 points the nose DOWN (rotation about +y), height = the body origin above the floor.
        ``single_track``: the planar model has no roll or pitch (zeros)."""
        q = _torch(self.robot.data.root_link_quat_w)
        z = _torch(self.robot.data.root_link_pos_w)[:, 2]
        if self._single_track is not None:
            zero = torch.zeros_like(z)
            return zero, zero, z
        x, y, qz, w = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
        roll = torch.atan2(2.0 * (w * x + y * qz), 1.0 - 2.0 * (x * x + y * y))
        pitch = torch.asin(torch.clamp(2.0 * (w * y - qz * x), -1.0, 1.0))
        return roll, pitch, z

    def laser_height(self) -> torch.Tensor:
        """Height of the 2D lidar's origin above the floor (z = 0) [m], from the chassis pose."""
        from isaaclab.utils.math import quat_apply

        pos = _torch(self.robot.data.root_link_pos_w)
        quat = _torch(self.robot.data.root_link_quat_w)
        return (pos + quat_apply(quat, self._laser_usd.expand(pos.shape[0], 3)))[:, 2]

    def wheel_speed(self) -> torch.Tensor:
        """Speed from the mean rear-wheel rotation [m/s] (what the motor encoder sees)."""
        if self._single_track is not None:
            return self._single_track.wheel_speed()
        src = self.cfg.wheel_speed_source
        if src not in ("auto", "motor", "joint"):
            raise ValueError(f"wheel_speed_source {src!r}: auto, motor or joint")
        if src != "joint" and self.tires is not None:
            return self.tires.tf.vw.clone()
        if src == "motor":
            raise ValueError("wheel_speed_source='motor' needs a tire model (tire_model, --o3)")
        jv = _torch(self.robot.data.joint_vel)
        return jv[:, self._rear_ids].mean(dim=-1) * self.car.WHEEL_RADIUS

    def steer_angle(self) -> torch.Tensor:
        """Mean front steering joint angle [rad]."""
        if self._single_track is not None:
            return self._single_track.steer_angle()
        jp = _torch(self.robot.data.joint_pos)
        return jp[:, self._steer_ids].mean(dim=-1)

    def _integrate_wheel_odom(self) -> None:
        v = self.wheel_speed()
        wz = v * torch.tan(self._cmd_steer) / self.car.WHEELBASE
        yaw = self._wheel_odom[:, 2]
        self._wheel_odom[:, 0] += v * torch.cos(yaw) * self.dt
        self._wheel_odom[:, 1] += v * torch.sin(yaw) * self.dt
        self._wheel_odom[:, 2] += wz * self.dt

    def wheel_odom(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Dead-reckoned ``(x, y, yaw, v, yaw_rate)`` as ``vesc_to_odom`` computes it on the car:
        speed from the motor, yaw rate from the commanded steering angle."""
        v = self.wheel_speed()
        wz = v * torch.tan(self._cmd_steer) / self.car.WHEELBASE
        return self._wheel_odom[:, 0], self._wheel_odom[:, 1], self._wheel_odom[:, 2], v, wz

    # ------------------------------------------------------------------ sensors
    def add_occluder(self, fn) -> None:
        """Something moving that the lidars should see but the ray casters do not (they read static meshes once;
        tracking needs a physics body), e.g. a walking person (``unicorn_sim.worlds.people``).

        ``fn(origins, directions) -> t``: world ray origins and unit directions (N, 3) -> distance along each ray to
        the first hit, inf for none. :meth:`scan` (not with ``scan_sweep``) and :meth:`points` keep the nearer of
        the mesh hit and the occluder hit. No occluder (the default): the hits are unchanged."""
        self._occluders.append(fn)

    def _occlude(self, name: str, hits: torch.Tensor) -> torch.Tensor:
        """World hits (n, rays, 3) of ray caster ``name`` with the occluders' nearer hits put in."""
        if not self._occluders:
            return hits
        import warp as wp

        sensor = self.scene[name]
        o = wp.to_torch(sensor._ray_starts_w).reshape(hits.shape)
        d = wp.to_torch(sensor._ray_directions_w).reshape(hits.shape)
        t = torch.full(hits.shape[:-1], float("inf"), device=hits.device)
        for fn in self._occluders:
            t = torch.minimum(t, fn(o.reshape(-1, 3), d.reshape(-1, 3)).reshape(t.shape))
        dh = torch.linalg.norm(hits - o, dim=-1)
        dh = torch.where(torch.isfinite(dh), dh, torch.full_like(dh, float("inf")))
        nearer = (t < dh).unsqueeze(-1)
        return torch.where(nearer, o + t.unsqueeze(-1) * d, hits)

    def _lidar_local(self, name: str) -> torch.Tensor:
        """Hit points of a ray caster in its own sensor frame, shape (num_envs, rays, 3); misses are
        inf or nan.

        The ray caster's ``pos_w`` / ``quat_w`` are those of the body it is attached to (USD
        ``base_link``); its mount (``cfg.offset``) is only baked into the rays. So the hits are
        expressed in the body frame first, then the mount position is subtracted and the mount
        rotation undone: the points are in the frame that :func:`UNICORN_5.static_transforms`
        publishes for the sensor (``livox_frame`` for the Mid-360). Until 2026-11-15 the mount was
        not removed: Mid-360 points were 0.134 m ahead of and 0.189 m above their place in
        ``livox_frame``, and a mount pitch was not undone.
        """
        from isaaclab.utils.math import quat_apply_inverse

        data = self.scene[name].data
        hits = self._occlude(name, _torch(data.ray_hits_w))
        pos = _torch(data.pos_w)
        quat = _torch(data.quat_w)
        rel = hits - pos.unsqueeze(1)
        n_rays = rel.shape[1]
        body = quat_apply_inverse(quat.unsqueeze(1).expand(-1, n_rays, -1).reshape(-1, 4), rel.reshape(-1, 3))
        mount_pos, mount_rot = self._mounts[name]
        local = quat_apply_inverse(mount_rot.expand(body.shape[0], 4), body - mount_pos)
        return local.reshape(rel.shape)

    def scan(self) -> torch.Tensor:
        """2D lidar ranges [m], shape (num_envs, 1081), -135 deg to +135 deg; no return is inf.

        In this order: range from the laser (``scan_from_laser``, the default) or the body origin,
        no return beyond ``scan_max_range``, floor returns (``scan_floor_tilt_deg``), random
        ``scan_dropout``, then the range noise on what is left. With ``scan_sweep`` each beam is cast
        from the laser pose at its own instant (:meth:`scan_beam_times`); otherwise all from the pose now.
        """
        if self._sweep:
            pos, quat, hits = self._sweep_rays()        # per beam: laser origin, chassis quaternion, hit point
            rng = torch.linalg.norm(hits - pos, dim=-1)
        else:
            data = self.scene["scan"].data
            hits = self._occlude("scan", _torch(data.ray_hits_w))
            pos = _torch(data.pos_w)
            if self.cfg.scan_from_laser:
                from isaaclab.utils.math import quat_apply

                quat = _torch(data.quat_w)
                pos = pos + quat_apply(quat, self._laser_usd.expand(pos.shape[0], 3))
            rng = torch.linalg.norm(hits - pos.unsqueeze(1), dim=-1)
        rng = torch.where(torch.isfinite(rng), rng, torch.full_like(rng, float("inf")))
        lo, hi = self.car.LASER_RANGE[0], self._scan_max
        rng = torch.where(rng > hi, torch.full_like(rng, float("inf")), rng)
        if self._floor_on:
            from isaaclab.utils.math import quat_apply

            n, b = rng.shape
            if self._sweep:
                d = quat_apply(quat, self._floor_beam_dirs(n).expand(n, b, 3))
                height = pos[..., 2]
            else:
                quat = _torch(data.quat_w)
                d = quat_apply(quat.unsqueeze(1).expand(n, b, 4), self._floor_beam_dirs(n).expand(n, b, 3))
                height = pos[:, 2:3]
            down = -d[..., 2]
            r_floor = torch.where(down > 1e-6, height / down.clamp_min(1e-6), torch.full_like(down, float("inf")))
            near, far = (float(v) for v in self.cfg.scan_floor_range)
            meets = (r_floor < rng) & (r_floor <= far)        # the lower edge meets the floor before the ray's hit
            if self.cfg.scan_floor_model == "v1":
                p = self.cfg.scan_floor_prob * ((far - r_floor) / (far - near)).clamp(0.0, 1.0) * (r_floor >= near)
            else:
                ratio = (r_floor.clamp_min(1e-6) / self.cfg.scan_floor_r50).clamp_max(1e3)
                p = self.cfg.scan_floor_prob / (1.0 + ratio ** self.cfg.scan_floor_k) * (r_floor >= near)
            u = torch.as_tensor(self._scan_drop_rng.random((n, b), dtype=np.float32), device=rng.device)
            floor = meets & (u < p)
            lost = meets & ~floor & (u < p + self.cfg.scan_floor_lost * (1.0 - p))
            rng = torch.where(floor, r_floor, rng)
            rng = torch.where(lost, torch.full_like(rng, float("inf")), rng)
        if self.cfg.scan_dropout > 0.0:
            u = torch.as_tensor(self._scan_drop_rng.random(tuple(rng.shape), dtype=np.float32), device=rng.device)
            rng = torch.where(u < self.cfg.scan_dropout, torch.full_like(rng, float("inf")), rng)
        if self.cfg.scan_noise_std > 0.0:
            noise = torch.randn(rng.shape, generator=self._gen).to(rng.device) * self.cfg.scan_noise_std
            rng = torch.where(torch.isfinite(rng), (rng + noise).clamp_min(lo), rng)
        return rng

    def _floor_beam_dirs(self, n: int) -> torch.Tensor:
        """Lower-edge beam directions in the body frame for :meth:`scan`: (1, beams, 3), or (n, beams, 3) with the
        v2 jitter, which advances here (one AR(1) step per call over the simulation time since the last call)."""
        if self._floor_jitter is None:
            return self._floor_dirs.unsqueeze(0)
        dt = None if self._floor_jitter_t is None else self.time - self._floor_jitter_t
        rho = math.exp(-dt / self.cfg.scan_floor_jitter_tau) if dt is not None and dt > 0.0 else 0.0
        z = self._floor_jitter_rng.standard_normal((n, 2)) * self._floor_jitter_sd
        self._floor_jitter = rho * self._floor_jitter[:n] + math.sqrt(1.0 - rho * rho) * z
        self._floor_jitter_t = self.time
        tilt = torch.as_tensor(self._floor_jitter, dtype=torch.float32, device=self.device)
        p = (self._floor_tilt[0] + tilt[:, 0]).unsqueeze(1)
        r = (self._floor_tilt[1] + tilt[:, 1]).unsqueeze(1)
        c, s = torch.cos(self._floor_th).unsqueeze(0), torch.sin(self._floor_th).unsqueeze(0)
        u1, u2 = s * torch.cos(r), s * torch.sin(r)
        return torch.stack([c * torch.cos(p) + u2 * torch.sin(p), u1, -c * torch.sin(p) + u2 * torch.cos(p)], dim=-1)

    def scan_beam_times(self) -> np.ndarray:
        """Simulation time [s] at which each beam of a :meth:`scan` called now is measured, shape (beams,): all now
        without ``scan_sweep``; with it, beam i at now - ``scan_sweep_lag`` - (beams - 1 - i) * ``scan_time_increment``."""
        if not self._sweep:
            return np.full(self.scan_geometry()[2], self.time)
        return self.time - self._sweep_back

    def _sweep_rays(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """``scan_sweep``: per beam the laser origin (n, b, 3), the chassis quaternion (n, b, 4, xyzw) and the hit point
        (n, b, 3, inf for no hit), each beam cast from the chassis pose at its instant (:meth:`scan_beam_times`),
        interpolated in the pose history of the last physics steps. The rays are the scan sensor's own (mount, tilt,
        targets, max distance), cast with the same warp kernels as the sensor; the sensor itself does not cast."""
        # numpy (float64): on these small arrays torch's intra-op thread pool costs ~8 ms per scan, numpy ~0.1 ms
        import warp as wp
        from isaaclab.sensors.ray_caster.kernels import fill_ray_hits_distance_inf_kernel
        from isaaclab.utils.warp import kernels as warp_kernels

        def rotate(q, v):                                            # xyzw quaternions (..., 4) applied to (..., 3)
            xyz = q[..., :3]
            t = 2.0 * np.cross(xyz, v)
            return v + q[..., 3:4] * t + np.cross(xyz, t)

        times = np.array([e[0] for e in self._hist])
        P = np.stack([e[1] for e in self._hist])                     # (H, n, 3)
        Q = np.stack([e[2] for e in self._hist])                     # (H, n, 4)
        t = self.time - self._sweep_back                             # (b,)
        k = np.clip(np.searchsorted(times, t, side="right") - 1, 0, len(times) - 2)
        w = np.clip((t - times[k]) / (times[k + 1] - times[k]), 0.0, 1.0)[:, None, None]
        pos = (P[k] * (1.0 - w) + P[k + 1] * w).transpose(1, 0, 2)  # (n, b, 3)
        q0, q1 = Q[k], Q[k + 1]                                      # (b, n, 4)
        q1 = np.where((q0 * q1).sum(-1, keepdims=True) < 0.0, -q1, q1)
        quat = q0 * (1.0 - w) + q1 * w
        quat = (quat / np.linalg.norm(quat, axis=-1, keepdims=True)).transpose(1, 0, 2)
        sensor = self.scene["scan"]
        n, b = quat.shape[:2]
        dev = sensor._device
        buf = getattr(self, "_sweep_buf", None)
        if buf is None:
            buf = self._sweep_buf = {
                "mask": wp.array(np.ones(n, dtype=bool), dtype=wp.bool, device=dev),
                "hits": wp.empty((n, b), dtype=wp.vec3f, device=dev),
                "dist": wp.empty((n, b), dtype=wp.float32, device=dev),
                "normal": wp.empty((1, 1), dtype=wp.vec3f, device=dev),
                "face": wp.empty((1, 1), dtype=wp.int32, device=dev),
                "mesh": wp.empty((1, 1), dtype=wp.int16, device=dev),
                # the sensor's rays in the body frame (mount and tilt included), constant
                "starts": _torch(sensor.ray_starts).cpu().numpy().astype(np.float64),
                "dirs": _torch(sensor.ray_directions).cpu().numpy().astype(np.float64),
            }
        starts = (pos + rotate(quat, buf["starts"])).astype(np.float32)
        dirs = rotate(quat, buf["dirs"]).astype(np.float32)
        wp.launch(fill_ray_hits_distance_inf_kernel, dim=(n, b), inputs=[buf["mask"], False],
                  outputs=[buf["hits"], buf["dist"], buf["normal"]], device=dev)
        starts_wp = wp.array(starts, dtype=wp.vec3f, device=dev)
        dirs_wp = wp.array(dirs, dtype=wp.vec3f, device=dev)
        wp.launch(
            warp_kernels.raycast_dynamic_meshes_kernel,
            dim=(sensor._mesh_ids_wp.shape[1], n, b),
            inputs=[buf["mask"], sensor._mesh_ids_wp, starts_wp, dirs_wp, buf["hits"], buf["dist"], buf["normal"],
                    buf["face"], buf["mesh"], sensor._mesh_positions_w, sensor._mesh_orientations_w,
                    float(sensor.cfg.max_distance), 0, 0, 0],
            device=dev,
        )
        wp.synchronize_device(dev)
        hits = wp.to_torch(buf["hits"]).clone()
        return (torch.as_tensor(starts, device=hits.device), torch.as_tensor(quat.astype(np.float32), device=hits.device),
                hits)

    def scan_geometry(self) -> tuple[float, float, int]:
        """``(angle_min [rad], angle_increment [rad], beams)`` of :meth:`scan`."""
        fov = math.radians(self.car.LASER_FOV_DEG)
        beams = int(math.ceil(self.car.LASER_FOV_DEG / self.car.LASER_RES_DEG)) + 1
        return -0.5 * fov, fov / (beams - 1), beams

    def scan_range_limits(self) -> tuple[float, float]:
        """``(range_min, range_max)`` [m] of :meth:`scan` (``range_max`` follows ``scan_max_range``)."""
        return float(self.car.LASER_RANGE[0]), self._scan_max

    def scan_config(self) -> dict:
        """The 2D lidar fields of the configuration in use (:data:`SCAN_FIELDS`), tuples as lists."""
        return {k: (list(v) if isinstance(v, tuple) else v) for k, v in ((k, getattr(self.cfg, k)) for k in SCAN_FIELDS)}

    def scan_origin(self) -> torch.Tensor:
        """World position of each car's laser [m], shape (num_envs, 3) (where the rays start)."""
        from isaaclab.utils.math import quat_apply

        data = self.scene["scan"].data
        pos, quat = _torch(data.pos_w), _torch(data.quat_w)
        return pos + quat_apply(quat, self._laser_usd.expand(pos.shape[0], 3))

    def points(self, env: int = 0) -> np.ndarray:
        """Mid-360 returns of one car in ``livox_frame`` (origin and orientation of the sensor mount,
        as :func:`UNICORN_5.static_transforms` publishes it), float32 (M, 3); misses and returns
        outside ``LIVOX_RANGE`` (from the sensor) are dropped."""
        local = self._lidar_local("mid360")[env]
        rng = torch.linalg.norm(local, dim=-1)
        lo, hi = self.car.LIVOX_RANGE
        keep = torch.isfinite(rng) & (rng >= lo) & (rng <= hi)
        self._last_point_mask = keep
        return local[keep].float().cpu().numpy()

    def point_time_offsets(self) -> np.ndarray:
        """Offset of each kept point from the scan start [s] (firing order of the recorded pattern)."""
        n = int(self._last_point_mask.shape[0])
        t = torch.arange(n, device=self._last_point_mask.device, dtype=torch.float64) / n / self.car.LIVOX_RATE_HZ
        return t[self._last_point_mask].cpu().numpy()

    def image(self, env: int = 0) -> np.ndarray:
        """Front camera image of one car, uint8 (H, W, 3)."""
        rgb = _torch(self.scene["camera"].data.output["rgb"])[env]
        return rgb[..., :3].contiguous().cpu().numpy()

    def depth(self, env: int = 0) -> np.ndarray:
        d = _torch(self.scene["camera"].data.output["distance_to_image_plane"])[env]
        return d.squeeze(-1).cpu().numpy()

    def imu(self, livox: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
        """``(gyro [rad/s], specific force [m/s^2])`` in the IMU frame, each (num_envs, 3).

        ``livox=True`` reads the IMU inside the Mid-360 (present when both sensors are enabled).
        """
        name = "imu_livox" if livox else "imu"
        if self._single_track is not None:
            gyro, acc = self._model_imu[name]
        else:
            data = self.scene[name].data
            gyro, acc = _torch(data.ang_vel_b), _torch(data.lin_acc_b)
        if self._imu_noise is not None and not livox:
            # the noise of this physics step (RacingSimCfg.imu_noise)
            noise = torch.as_tensor(self._imu_noise.value, dtype=gyro.dtype, device=gyro.device)
            gyro, acc = gyro + noise[:, :3], acc + noise[:, 3:]
        return gyro, acc

    def has(self, sensor: str) -> bool:
        return self._has.get(sensor, False)


__all__ = ["RacingSimCfg", "RacingSim", "REAL_HOKUYO", "REAL_HOKUYO_V1", "REAL_HOKUYO_V2", "REAL_HOKUYO_V3", "REAL_HOKUYO_V2_POSE",
           "SCAN_FIELDS", "LIDAR_GROUNDS", "FLOOR_MODELS", "scan_options", "floor_tilt_for"]
