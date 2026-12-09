"""UNICORN_5 — SRC_dw chassis with the sensor set of the real car: Hokuyo 2D lidar,
Livox Mid-360, front camera and IMU.

Written for Isaac Lab 3.0 (schema fragments, joint-qualified actuator limits, XYZW quaternions).

The composition USD is ``UNICORN_5.usd``: ``UNICORN_4.usd`` (chassis + Mid-360 + camera + NUC)
without its payload to ``devices/detection_box/detection_box_single (1).usd``, a file that was
never committed. PhysX only warns about the missing file; the Newton importer refuses the stage.
The 2D lidar has no visual model; it exists as a ray caster only.

Frames
------
The USD ``base_link`` body has its origin at the chassis centre. The racing stack's ``base_link``
is the centre of the rear axle (on the real car ``base_link -> laser`` is 0.27 m forward). All
sensor mounts below are given in the stack's frame, called the **ROS base frame** here, and are
converted with :data:`ROS_BASE_IN_USD_BASE`.

Mount positions come from the real car SRX_R_1 (``static_transforms.launch.xml`` and
``config_sensors.json`` of 2026-11-11): laser (0.27, 0, 0.127), Mid-360 (0.30, 0, 0.225), VESC IMU
(0.10, 0, 0.127). The Mid-360 mounting pitch and the camera pose were not measured on the car.
"""
from __future__ import annotations

import math
import os
from typing import Any, Sequence

from unicorn_sim.paths import car_usd

USD_PATH = car_usd("UNICORN_5")
"""In the asset archive: ``<assets>/car/vehicles/UNICORN/UNICORN_5.usd`` (``racing-sim fetch-assets``)."""

# ────────────────────────────────────────────────────────────────────
# Geometry (from the SRC_dw USD)
# ────────────────────────────────────────────────────────────────────
WHEELBASE = 0.344
TRACK_WIDTH = 0.260
WHEEL_RADIUS = 0.0525
MAX_STEER = 0.45
"""Steering limit of the equivalent bicycle model [rad]."""
FRONT_AXLE_X = 0.178
REAR_AXLE_X = -0.166
AXLE_Z = -0.036
"""Wheel-centre height in the USD base_link frame [m]; the ground is ``AXLE_Z - WHEEL_RADIUS``."""
INIT_HEIGHT = 0.12
"""Spawn height of the USD base_link above the ground [m] (rest height is about 0.09)."""

ROS_BASE_IN_USD_BASE = (REAR_AXLE_X, 0.0, AXLE_Z)
"""Origin of the ROS base frame (rear-axle centre) in the USD base_link frame [m]."""

# ────────────────────────────────────────────────────────────────────
# Sensor mounts in the ROS base frame: (x, y, z) [m]
# ────────────────────────────────────────────────────────────────────
LASER_MOUNT = (0.270, 0.0, 0.127)
LIVOX_MOUNT = (0.300, 0.0, 0.225)
LIVOX_PITCH_DEG = 0.0
"""Nose-down pitch of the Mid-360 [deg]; not measured on the real car."""
IMU_MOUNT = (0.100, 0.0, 0.127)
CAMERA_MOUNT = (0.316, 0.0, 0.051)
"""The USD camera mount (0.15, 0, 0.015 in the USD base_link frame)."""

# ────────────────────────────────────────────────────────────────────
# Sensor models
# ────────────────────────────────────────────────────────────────────
LASER_RATE_HZ = 40.0
LASER_FOV_DEG = 270.0
LASER_RES_DEG = 0.25           # 1081 beams
LASER_RANGE = (0.06, 20.0)     # Hokuyo UST-20LX; the UST-10LX reaches 10 m

LIVOX_RATE_HZ = 10.0
LIVOX_POINTS_PER_FRAME = 24_000
LIVOX_RANGE = (0.1, 40.0)

# RoboRacer-style detection box: a 12 x 12 cm, 20 cm tall box standing on the chassis top over the rear axle (the
# chassis top there is z = 0.030 in the USD base_link frame, 0.066 above the axle centre)
DETECTION_BOX_SIZE = (0.12, 0.12, 0.20)
DETECTION_BOX_BOTTOM_Z = 0.066
"""Bottom of the detection box in the ROS base frame [m] (chassis top over the rear axle)."""
DETECTION_BOX_CENTER = (0.0, 0.0, DETECTION_BOX_BOTTOM_Z + 0.5 * DETECTION_BOX_SIZE[2])
"""Centre of the detection box in the ROS base frame [m]: right over the rear axle."""

BOX_CAMERA_MOUNT = (0.065, 0.0, 0.24)
"""Camera on the front face of the detection box (ROS base frame [m]), picked 2026-11-29 from the RTX candidates of
``scripts/camera_mount_search.py`` (z 0.12-0.24, pitch 0-30 deg): both front wheels whole at the bottom of the image, the
horizon at 44 % of the height, the lens 2.6 cm under the box top."""
BOX_CAMERA_PITCH_DEG = 10.0

CAMERA_RATE_HZ = 25.0
CAMERA_WIDTH = 640
CAMERA_HEIGHT = 480
CAMERA_FOCAL_LENGTH = 5.0
CAMERA_HORIZONTAL_APERTURE = 20.955
CAMERA_CLIPPING_RANGE = (0.05, 100.0)

IMU_RATE_HZ = 200.0

# ────────────────────────────────────────────────────────────────────
# Solver / rigid-body limits (same values as UNICORN_3)
# ────────────────────────────────────────────────────────────────────
SOLVER_POSITION_ITERATIONS = 4
SOLVER_VELOCITY_ITERATIONS = 0
MAX_LINEAR_VELOCITY = 1000.0
MAX_ANGULAR_VELOCITY = 100000.0
MAX_DEPENETRATION_VELOCITY = 100.0

# ────────────────────────────────────────────────────────────────────
# Actuators (same values as UNICORN_3)
# ────────────────────────────────────────────────────────────────────
WHEEL_SATURATION_EFFORT = 2.0      # N*m, stall torque of the DC-motor curve
WHEEL_EFFORT_LIMIT = 0.4           # N*m per wheel
# Unlike UNICORN_3, this limit is applied to the motor model (``actuator_effort_limit``): peak
# acceleration about 7 m/s^2 and a smooth wheel speed. In the 2.x configs the same number was only
# a solver joint limit, which PhysX does not apply to explicit actuators, so those cars are driven
# with up to 2 N*m, switching sign every step. ``make_cfg(wheel_effort_limit=None)`` gives that.
WHEEL_VELOCITY_LIMIT = 400.0       # rad/s, no-load speed (21 m/s at the wheel)
WHEEL_DAMPING = 1000.0             # N*m*s/rad, velocity gain

STEERING_EFFORT_LIMIT = 25.0
STEERING_STIFFNESS = 800.0
STEERING_DAMPING = 60.0
STEERING_VELOCITY_LIMIT = 60.0
STEERING_ARMATURE = 0.01
"""Joint-space inertia added to the steering joints [kg*m^2].

The steering bodies weigh 1 g. With the wheel torque really limited to 0.4 N*m (below), the solver
does not hold the steering drive against the tire forces at 4 position iterations: at 3 m/s a
0.10 rad command settles at 0.049 rad, on Isaac Sim 5.1 and 6.2 alike. The armature restores it
(0.098 rad) at no extra cost; 64 iterations reach 0.090 rad. Measured 2026-11-11/12, see
the Isaac Lab 3 upgrade notes of the lab's base repository."""

PASSIVE_PIVOT_DAMPING = 0.5

WHEEL_JOINTS = ("fl_wheel", "fr_wheel", "rl_wheel", "rr_wheel")
STEER_JOINTS = ("fl_steering", "fr_steering")

# ────────────────────────────────────────────────────────────────────
# Suspension (RacingSimCfg.suspension, ``--suspension`` in the scripts)
# ────────────────────────────────────────────────────────────────────
SUSPENSIONS: tuple[str, ...] = ("stock", "real")
"""Suspension models of the physx car.

``"stock"``: the SRC_dw USD as authored. Each corner rests on a shock, a prismatic joint between
``<c>_shock_upper`` and ``<c>_shock_lower`` that closes a loop of the articulation (excluded from it)
and carries a drive of 5e5 N/m and 1e5 N*s/m. At the car's 4 position / 0 velocity solver
iterations that damper makes the loop creep: the car sags until the shocks are 12.7 mm (front) and
10.0 mm (rear) into their +-15 mm stroke, the front upper arms are 0.01 rad from their +-15 deg
limits, and the chassis rolls 1.6 deg at 1.9 m/s^2 of lateral acceleration and up to 3.6 deg at
8 m/s^2, where the outer shocks reach the +15 mm stop. The real car rolls 0.5 / 1.0 / 1.3 deg at
3 / 5 / 7 m/s^2 (GLIM, 2026-11-11). Pitch is already about the real car's (about 1.1-1.3 deg nose
down at full braking, -6.9 m/s^2).

``"real"``: the same bodies and joints with a working spring and damper and an anti-roll bar
(2026-11-15, lab result folder ``2026-11-15-body-roll``):

- shock drives :data:`REAL_SHOCK_STIFFNESS`, :data:`REAL_SHOCK_DAMPING`, with per-corner targets
  (preload, :data:`REAL_SHOCK_TARGETS`) chosen so that the car at rest takes the stock static pose
  (base_link height, pitch and roll within 0.02 mm / 0.003 deg; laser 0.1625 m above the floor);
- the shocks' compression stop moved from +15 to :data:`REAL_SHOCK_UPPER_LIMIT` and the suspension
  pivots' limits widened to +-:data:`REAL_PIVOT_LIMIT_DEG`, so that the stock rest pose is no longer
  next to the stops (the USD's +-15 deg on every pivot is not a stop of the real car);
- an anti-roll bar on each axle (:data:`REAL_ARB_STIFFNESS`, :data:`REAL_ARB_DAMPING`): every
  physics step, equal torques on the two lower-arm pivots of an axle against the sum of their
  angles from :data:`ARB_REFERENCE_ANGLES` (the arms' joint axes are mirrored, so the sum is the
  left/right difference of the travel). It resists roll only; pitch and heave are unchanged.

The spring sets the pitch (0.19 deg per m/s^2 of deceleration, real 0.16-0.19), the bar the roll
(0.16-0.18 deg per m/s^2, real 0.14-0.20). Everything is applied to the spawned stage in code
(:func:`apply_suspension`) and through joint efforts; the USD files are not changed."""

SHOCK_JOINTS = ("fl_shock", "fr_shock", "rl_shock", "rr_shock")
"""The four shock prismatic joints under ``<robot>/joints``."""
SUSPENSION_PIVOT_PREFIXES = ("RevoluteJoint",)
"""Passive suspension pivots (the arm, knuckle and shock-end revolute joints), plus ``*_shock_upper``."""
UNDER_ARM_JOINT_PRIMS = ("fl_under_arm/RevoluteJoint", "fr_under_arm/RevoluteJoint",
                         "rl_under_arm/RevoluteJoint", "rr_under_arm/RevoluteJoint")
"""Lower-arm pivots (base_link -> ``<c>_under_arm``) relative to the robot prim, in the order fl, fr, rl, rr."""

REAL_SHOCK_STIFFNESS = 2000.0
"""Shock spring [N/m] of ``"real"`` (the stock USD: 5e5)."""
REAL_SHOCK_DAMPING = 50.0
"""Shock damper [N*s/m] of ``"real"`` (the stock USD: 1e5). At these solver settings the loop-closure
drive's damping also lowers its static stiffness: the preload below belongs to this value."""
REAL_SHOCK_TARGETS = {"fl": 0.00310, "fr": 0.00351, "rl": 0.00368, "rr": 0.00397}
"""Drive target (spring preload) of each shock [m], calibrated so that the car at rest takes the stock
static pose (the stock shocks rest at +12.71 / +13.01 / +10.03 / +10.23 mm)."""
REAL_SHOCK_UPPER_LIMIT = 0.030
"""Compression stop of the shocks [m] (stock +0.015; the extension stop stays at -0.015)."""
REAL_PIVOT_LIMIT_DEG = 30.0
"""Limits of the passive suspension pivots [deg] (stock +-15)."""
REAL_ARB_STIFFNESS = 6.0
"""Anti-roll bar stiffness per axle [N*m/rad of the arm-angle sum]."""
REAL_ARB_DAMPING = 0.05
"""Anti-roll bar damping per axle [N*m*s/rad]."""
ARB_REFERENCE_ANGLES = (0.19918644, -0.2038338, 0.15702932, -0.1601984)
"""Lower-arm pivot angles [rad] at which the bars are relaxed (fl, fr, rl, rr): the stock car at rest."""


def _usd(pos_ros: tuple[float, float, float]) -> tuple[float, float, float]:
    """A point of the ROS base frame expressed in the USD base_link frame."""
    return tuple(p + o for p, o in zip(pos_ros, ROS_BASE_IN_USD_BASE))


def _quat_pitch(deg: float) -> tuple[float, float, float, float]:
    """Quaternion (x, y, z, w) of a rotation about +y; positive ``deg`` points the nose down."""
    h = 0.5 * math.radians(deg)
    return (0.0, math.sin(h), 0.0, math.cos(h))


def _quat_pitch_roll(pitch_deg: float, roll_deg: float) -> tuple[float, float, float, float]:
    """Quaternion (x, y, z, w) of ``Ry(pitch) * Rx(roll)``: positive pitch points the front down,
    positive roll lifts the left side (right-handed rotations about +y and +x)."""
    hp, hr = 0.5 * math.radians(pitch_deg), 0.5 * math.radians(roll_deg)
    cp, sp, cr, sr = math.cos(hp), math.sin(hp), math.cos(hr), math.sin(hr)
    # (0, sp, 0, cp) * (sr, 0, 0, cr), Hamilton product in (x, y, z, w)
    return (cp * sr, sp * cr, -sp * sr, cp * cr)


def make_cfg(
    wheel_actuator: str = "dc_motor",
    solver_position_iterations: int = SOLVER_POSITION_ITERATIONS,
    solver_velocity_iterations: int = SOLVER_VELOCITY_ITERATIONS,
    steering_stiffness: float = STEERING_STIFFNESS,
    steering_damping: float = STEERING_DAMPING,
    steering_armature: float | None = STEERING_ARMATURE,
    wheel_armature: float | None = None,
    passive_effort_limit: float | None = 0.0,
    wheel_effort_limit: float | None = WHEEL_EFFORT_LIMIT,
):
    """Articulation configuration.

    Args:
        wheel_actuator: ``"dc_motor"`` (torque-speed curve, the UNICORN_3 setup) or ``"implicit"``
            (solver velocity drive).
        solver_position_iterations: PhysX position iterations of the articulation.
        solver_velocity_iterations: PhysX velocity iterations of the articulation.
        steering_stiffness: Position gain of the steering joints [N*m/rad].
        steering_damping: Velocity gain of the steering joints [N*m*s/rad].
        steering_armature: Joint-space inertia added to the steering joints [kg*m^2].
        wheel_armature: Joint-space inertia added to the wheel joints [kg*m^2].
        wheel_effort_limit: Torque limit of the DC-motor model per wheel [N*m]; ``None`` leaves
            it unset (the 2.x behaviour: only the torque-speed line bounds the torque).
        passive_effort_limit: Effort limit of the passive suspension pivots. 0 (the PhysX setup)
            switches their drive off; the MuJoCo solver of Newton rejects a zero force range, so
            pass ``None`` there.
    """
    from isaaclab_physx.sim.schemas import PhysxArticulationCfg, PhysxRigidBodyCfg

    import isaaclab.sim as sim_utils
    from isaaclab.actuators import DCMotorCfg, ImplicitActuatorCfg
    from isaaclab.assets import ArticulationCfg

    if wheel_actuator == "dc_motor":
        wheel = DCMotorCfg(
            joint_names_expr=[".*_wheel$"],
            saturation_effort=WHEEL_SATURATION_EFFORT,
            actuator_effort_limit=wheel_effort_limit,
            actuator_velocity_limit=WHEEL_VELOCITY_LIMIT,
            joint_effort_limit=WHEEL_EFFORT_LIMIT,
            joint_velocity_limit=WHEEL_VELOCITY_LIMIT,
            stiffness=0.0,
            damping=WHEEL_DAMPING,
            armature=wheel_armature,
        )
    elif wheel_actuator == "implicit":
        wheel = ImplicitActuatorCfg(
            joint_names_expr=[".*_wheel$"],
            joint_effort_limit=WHEEL_EFFORT_LIMIT,
            joint_velocity_limit=WHEEL_VELOCITY_LIMIT,
            stiffness=0.0,
            damping=WHEEL_DAMPING,
        )
    else:
        raise ValueError(f"unknown wheel_actuator {wheel_actuator!r}")

    return ArticulationCfg(
        spawn=sim_utils.UsdFileCfg(
            usd_path=USD_PATH,
            rigid_props=[
                sim_utils.UsdPhysicsRigidBodyCfg(rigid_body_enabled=True),
                PhysxRigidBodyCfg(
                    max_linear_velocity=MAX_LINEAR_VELOCITY,
                    max_angular_velocity=MAX_ANGULAR_VELOCITY,
                    max_depenetration_velocity=MAX_DEPENETRATION_VELOCITY,
                    enable_gyroscopic_forces=True,
                ),
            ],
            articulation_props=[
                PhysxArticulationCfg(
                    enabled_self_collisions=False,
                    solver_position_iteration_count=solver_position_iterations,
                    solver_velocity_iteration_count=solver_velocity_iterations,
                    sleep_threshold=0.005,
                    stabilization_threshold=0.001,
                ),
            ],
        ),
        init_state=ArticulationCfg.InitialStateCfg(pos=(0.0, 0.0, INIT_HEIGHT)),
        actuators={
            "wheel_drive": wheel,
            "steering": ImplicitActuatorCfg(
                joint_names_expr=list(STEER_JOINTS),
                joint_effort_limit=STEERING_EFFORT_LIMIT,
                joint_velocity_limit=STEERING_VELOCITY_LIMIT,
                stiffness=steering_stiffness,
                damping=steering_damping,
                armature=steering_armature,
            ),
            "passive_pivots": ImplicitActuatorCfg(
                joint_names_expr=[".*_shock_upper$", "RevoluteJoint.*"],
                joint_effort_limit=passive_effort_limit,
                stiffness=0.0,
                damping=PASSIVE_PIVOT_DAMPING,
            ),
        },
    )


def apply_suspension(robot_prim_paths: Sequence[str], suspension: str = "stock") -> int:
    """Author the suspension model on spawned cars (:data:`SUSPENSIONS`); call before the simulation starts.

    ``"stock"`` changes nothing. ``"real"`` sets the four shock drives (stiffness, damping, preload target),
    the shocks' compression stop and the limits of the passive suspension pivots on each robot prim. The
    anti-roll bars are joint efforts applied every physics step by the simulation loop
    (``RacingSim``); this function only authors the stage.

    Returns:
        The number of joint prims changed.
    """
    if suspension not in SUSPENSIONS:
        raise ValueError(f"suspension must be one of {SUSPENSIONS}, got {suspension!r}")
    if suspension == "stock":
        return 0
    import isaaclab.sim as sim_utils
    from pxr import Usd, UsdPhysics

    stage = sim_utils.get_current_stage()
    n = 0
    for root in robot_prim_paths:
        for name, corner in zip(SHOCK_JOINTS, ("fl", "fr", "rl", "rr")):
            prim = stage.GetPrimAtPath(f"{root}/joints/{name}")
            if not prim.IsValid():
                raise RuntimeError(f"no shock joint {root}/joints/{name}")
            prim.GetAttribute("drive:linear:physics:stiffness").Set(float(REAL_SHOCK_STIFFNESS))
            prim.GetAttribute("drive:linear:physics:damping").Set(float(REAL_SHOCK_DAMPING))
            prim.GetAttribute("drive:linear:physics:targetPosition").Set(float(REAL_SHOCK_TARGETS[corner]))
            prim.GetAttribute("physics:upperLimit").Set(float(REAL_SHOCK_UPPER_LIMIT))
            n += 1
        for prim in Usd.PrimRange(stage.GetPrimAtPath(root)):
            if not prim.IsA(UsdPhysics.RevoluteJoint):
                continue
            name = prim.GetName()
            if name.startswith(SUSPENSION_PIVOT_PREFIXES) or name.endswith("_shock_upper"):
                prim.GetAttribute("physics:lowerLimit").Set(-float(REAL_PIVOT_LIMIT_DEG))      # USD: degrees
                prim.GetAttribute("physics:upperLimit").Set(float(REAL_PIVOT_LIMIT_DEG))
                n += 1
    return n


def make_hokuyo(
    robot_prim_path: str,
    mesh_targets: Sequence[Any],
    *,
    rate_hz: float = LASER_RATE_HZ,
    horizontal_res_deg: float = LASER_RES_DEG,
    max_distance: float = LASER_RANGE[1],
    mount: tuple[float, float, float] = LASER_MOUNT,
    tilt_deg: tuple[float, float] = (0.0, 0.0),
):
    """2D lidar (270 deg, 1081 beams at 0.25 deg) at the real car's ``laser`` frame.

    Args:
        tilt_deg: Mount tilt of the scan plane relative to the car body, ``(pitch, roll)`` [deg]:
            positive pitch points the front of the scan plane down, positive roll lifts its left
            side. ``(0, 0)`` (the default) keeps the scan plane parallel to the body. The real
            car's scan plane is tilted (see ``docs/ros2_bridge.md``); its ``base_link -> laser``
            transform does not say so, and :func:`static_transforms` does not either.
    """
    from isaaclab.sensors.ray_caster import MultiMeshRayCasterCfg, patterns

    if tuple(tilt_deg) == (0.0, 0.0):
        offset = MultiMeshRayCasterCfg.OffsetCfg(pos=_usd(mount))
    else:
        offset = MultiMeshRayCasterCfg.OffsetCfg(pos=_usd(mount), rot=_quat_pitch_roll(*tilt_deg))
    return MultiMeshRayCasterCfg(
        prim_path=f"{robot_prim_path}/base_link",
        update_period=1.0 / rate_hz,
        offset=offset,
        ray_alignment="base",
        pattern_cfg=patterns.LidarPatternCfg(
            channels=1,
            vertical_fov_range=(0.0, 0.0),
            horizontal_fov_range=(-0.5 * LASER_FOV_DEG, 0.5 * LASER_FOV_DEG),
            horizontal_res=horizontal_res_deg,
        ),
        max_distance=max_distance,
        mesh_prim_paths=list(mesh_targets),
    )


def make_mid360(
    robot_prim_path: str,
    mesh_targets: Sequence[Any],
    *,
    rate_hz: float = LIVOX_RATE_HZ,
    points_per_frame: int = LIVOX_POINTS_PER_FRAME,
    downsample: int = 1,
    max_distance: float = LIVOX_RANGE[1],
    mount: tuple[float, float, float] = LIVOX_MOUNT,
    pitch_deg: float = LIVOX_PITCH_DEG,
    frame_index: int = 0,
):
    """Livox Mid-360 with the recorded non-repetitive scan pattern."""
    from unicorn_sim.sensors.mid360_pattern_cfg import Mid360PatternCfg
    from isaaclab.sensors.ray_caster import MultiMeshRayCasterCfg

    return MultiMeshRayCasterCfg(
        prim_path=f"{robot_prim_path}/base_link",
        update_period=1.0 / rate_hz,
        offset=MultiMeshRayCasterCfg.OffsetCfg(pos=_usd(mount), rot=_quat_pitch(pitch_deg)),
        ray_alignment="base",
        pattern_cfg=Mid360PatternCfg(
            points_per_frame=points_per_frame, frame_index=frame_index, downsample=downsample
        ),
        max_distance=max_distance,
        mesh_prim_paths=list(mesh_targets),
    )


def make_camera(
    robot_prim_path: str,
    *,
    rate_hz: float = CAMERA_RATE_HZ,
    width: int = CAMERA_WIDTH,
    height: int = CAMERA_HEIGHT,
    data_types: Sequence[str] = ("rgb",),
    mount: tuple[float, float, float] | None = None,
    pitch_deg: float = 0.0,
):
    """Front camera looking along +x. Default: spawned under the USD-authored ``base_link/cam`` mount (the placement the
    vision RL environment uses). ``mount`` (ROS base frame [m]) and ``pitch_deg`` (nose down) place it anywhere on the
    chassis instead, e.g. on the front face of the detection box."""
    import isaaclab.sim as sim_utils
    from isaaclab.sensors import CameraCfg

    if mount is not None:
        pos, rot, path = _usd(mount), _quat_pitch(pitch_deg), f"{robot_prim_path}/base_link/front_cam_mounted"
    else:
        pos, rot, path = (0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0), f"{robot_prim_path}/base_link/cam/front_cam"
    return CameraCfg(
        prim_path=path,
        update_period=1.0 / rate_hz,
        height=height,
        width=width,
        data_types=list(data_types),
        spawn=sim_utils.PinholeCameraCfg(
            focal_length=CAMERA_FOCAL_LENGTH,
            horizontal_aperture=CAMERA_HORIZONTAL_APERTURE,
            clipping_range=CAMERA_CLIPPING_RANGE,
        ),
        # "world" convention: the camera looks along +x of the mount with +z up.
        offset=CameraCfg.OffsetCfg(pos=pos, rot=rot, convention="world"),
    )


def make_detection_box(robot_prim_path: str, size: tuple[float, float, float] = DETECTION_BOX_SIZE,
                       center: tuple[float, float, float] = DETECTION_BOX_CENTER, color=(0.95, 0.95, 0.95)):
    """The detection box as a scene member: a visual cuboid under ``base_link`` (no collider, no mass: the chassis
    physics stay as they are). Cameras see it; lidars see it when its path is in their mesh targets."""
    import isaaclab.sim as sim_utils
    from isaaclab.assets import AssetBaseCfg

    return AssetBaseCfg(
        prim_path=f"{robot_prim_path}/base_link/detection_box",
        spawn=sim_utils.CuboidCfg(size=tuple(size), visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=tuple(color),
                                                                                               roughness=0.7)),
        init_state=AssetBaseCfg.InitialStateCfg(pos=_usd(center)),
    )


def camera_intrinsics(width: int = CAMERA_WIDTH, height: int = CAMERA_HEIGHT) -> tuple[float, float, float, float]:
    """Pinhole intrinsics ``(fx, fy, cx, cy)`` in pixels (square pixels)."""
    fx = width * CAMERA_FOCAL_LENGTH / CAMERA_HORIZONTAL_APERTURE
    return fx, fx, 0.5 * width, 0.5 * height


def make_imu(
    robot_prim_path: str,
    *,
    rate_hz: float = IMU_RATE_HZ,
    mount: tuple[float, float, float] = IMU_MOUNT,
):
    """IMU (angular velocity and specific force, gravity included) on the chassis."""
    from isaaclab.sensors import ImuCfg

    return ImuCfg(
        prim_path=f"{robot_prim_path}/base_link",
        update_period=1.0 / rate_hz,
        offset=ImuCfg.OffsetCfg(pos=_usd(mount)),
    )


def static_transforms(livox_pitch_deg: float = LIVOX_PITCH_DEG, camera_mount: tuple[float, float, float] | None = None,
                      camera_pitch_deg: float = 0.0) -> dict:
    """``child frame -> ((x, y, z), (qx, qy, qz, qw))`` relative to the ROS base frame."""
    identity = (0.0, 0.0, 0.0, 1.0)
    cam_pos = CAMERA_MOUNT if camera_mount is None else tuple(camera_mount)
    cam_rot = identity if camera_mount is None else _quat_pitch(camera_pitch_deg)
    # optical frame: z forward, x right, y down, i.e. cam_rot * (-0.5, 0.5, -0.5, 0.5)
    return {
        "laser": (LASER_MOUNT, identity),
        "livox_frame": (LIVOX_MOUNT, _quat_pitch(livox_pitch_deg)),
        "imu": (IMU_MOUNT, identity),
        "camera": (cam_pos, cam_rot),
        "camera_optical": (cam_pos, _qmul(cam_rot, (-0.5, 0.5, -0.5, 0.5))),
    }


def _qmul(a, b):
    """Hamilton product of two (x, y, z, w) quaternions."""
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return (aw * bx + ax * bw + ay * bz - az * by, aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw, aw * bw - ax * bx - ay * by - az * bz)


__all__ = [
    "USD_PATH", "WHEELBASE", "TRACK_WIDTH", "WHEEL_RADIUS", "MAX_STEER", "INIT_HEIGHT",
    "FRONT_AXLE_X", "REAR_AXLE_X", "AXLE_Z", "ROS_BASE_IN_USD_BASE",
    "LASER_MOUNT", "LIVOX_MOUNT", "LIVOX_PITCH_DEG", "IMU_MOUNT", "CAMERA_MOUNT",
    "DETECTION_BOX_SIZE", "DETECTION_BOX_CENTER", "make_detection_box", "BOX_CAMERA_MOUNT", "BOX_CAMERA_PITCH_DEG",
    "LASER_RATE_HZ", "LASER_FOV_DEG", "LASER_RES_DEG", "LASER_RANGE",
    "LIVOX_RATE_HZ", "LIVOX_POINTS_PER_FRAME", "LIVOX_RANGE",
    "CAMERA_RATE_HZ", "CAMERA_WIDTH", "CAMERA_HEIGHT", "IMU_RATE_HZ",
    "WHEEL_JOINTS", "STEER_JOINTS", "STEERING_ARMATURE",
    "SUSPENSIONS", "SHOCK_JOINTS", "UNDER_ARM_JOINT_PRIMS", "REAL_SHOCK_STIFFNESS", "REAL_SHOCK_DAMPING",
    "REAL_SHOCK_TARGETS", "REAL_SHOCK_UPPER_LIMIT", "REAL_PIVOT_LIMIT_DEG", "REAL_ARB_STIFFNESS", "REAL_ARB_DAMPING",
    "ARB_REFERENCE_ANGLES", "apply_suspension",
    "make_cfg", "make_hokuyo", "make_mid360", "make_camera", "camera_intrinsics", "make_imu",
    "static_transforms",
]
