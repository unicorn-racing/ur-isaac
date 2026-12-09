"""UNICORN_carbon — the carbon-plate car (2026-11-25): Traxxas Slash 4x4 drivetrain and suspension parts on the lab's
carbon chassis plate, with the UNICORN sensor set (the 2D lidar where the full-car photo shows it, the other sensors at the
UNICORN_5 mounts).

Built from the user's photos of the parts (mass written on each, ruler beside it) by the sim-assets tools
``tools/carbon/`` (``carbon_spec.py``: every part with its size, position, mass and source; ``build_visuals.py``: Blender
meshes, PBR materials; ``build_usd.py``: the articulation). The USD is
``<assets>/car/chassis/carbon/carbon.usda``.

Articulation (11 bodies, a tree, no loop closures): ``base_link`` (chassis, every sprung part), per corner a vertical
prismatic suspension slider ``<c>_suspension_joint`` to ``<c>_hub`` (spring and damper drive, preloaded so that the car
rests at the authored ride height), front ``<c>_steering_joint`` (revolute about z, +-30 deg) to ``<c>_steering``, and
``<c>_wheel_joint`` (revolute about y) to ``<c>_wheel``. Joint drives are authored in the USD, so the car stands and
steers without :func:`apply_suspension`.

What is measured and what is not (``carbon_spec.py`` has the source of every number). Weighed (2026-11-25/26): the whole car
3560 g, the rolling chassis 1940 g, wheel 123 g, shock 44 g, VESC 223 g, power board 34 g, link 8 g and the drivetrain parts.
Read from the photos with a ruler: plate, wheelbase 325 mm (+-10), track 275 mm (+-15), tyre 120 x 55 mm (+-6), part
positions. Assumed: how the 1128 g payload splits (battery, NUC, lidar), ride height, springs and dampers, part heights.

Frames as UNICORN_5: the USD ``base_link`` origin is on the centre line half way between the axles at wheel-centre height;
the ROS base frame (rear-axle centre) is :data:`ROS_BASE_IN_USD_BASE`. The sensor mounts are UNICORN_5's (ROS frame).
"""
from __future__ import annotations

import os
from typing import Any, Sequence

from unicorn_sim.paths import car_usd

from . import UNICORN_5 as _u5
from .UNICORN_5 import (  # noqa: F401  (same sensors, mounts in the ROS base frame, solver and actuator settings)
    CAMERA_MOUNT, IMU_MOUNT, IMU_RATE_HZ, LASER_FOV_DEG, LASER_RANGE, LASER_RATE_HZ, LASER_RES_DEG,
    LIVOX_MOUNT, LIVOX_PITCH_DEG, LIVOX_POINTS_PER_FRAME, LIVOX_RANGE, LIVOX_RATE_HZ, MAX_ANGULAR_VELOCITY,
    MAX_DEPENETRATION_VELOCITY, MAX_LINEAR_VELOCITY, MAX_STEER, SOLVER_POSITION_ITERATIONS, SOLVER_VELOCITY_ITERATIONS,
    STEERING_ARMATURE, STEERING_DAMPING, STEERING_EFFORT_LIMIT, STEERING_STIFFNESS, STEERING_VELOCITY_LIMIT, WHEEL_DAMPING,
    WHEEL_EFFORT_LIMIT, WHEEL_SATURATION_EFFORT, WHEEL_VELOCITY_LIMIT, camera_intrinsics, make_camera,
)

LASER_MOUNT = (0.299, 0.0, 0.084)
"""2D lidar in the ROS base frame [m]: 299 mm ahead of the rear axle on the centre line (full-car photo img35, 2026-11-26),
84 mm above the axle line (assumed: on a bracket on top of the front gearbox). UNICORN_5 (the SRX car): (0.27, 0, 0.127).
The car photographed carries no Mid-360 and no camera; their mounts stay UNICORN_5's so that the same sensor options work."""


def static_transforms(livox_pitch_deg: float = LIVOX_PITCH_DEG) -> dict:
    """UNICORN_5's static transforms with this car's laser mount."""
    t = _u5.static_transforms(livox_pitch_deg)
    t["laser"] = (LASER_MOUNT, t["laser"][1])
    return t

USD_PATH = car_usd("carbon")
WHEELBASE = 0.325
TRACK_WIDTH = 0.275
WHEEL_RADIUS = 0.060
FRONT_AXLE_X = 0.1625
REAR_AXLE_X = -0.1625
AXLE_Z = 0.0
"""Wheel-centre height in the USD base_link frame [m] (the origin is at wheel-centre height)."""
INIT_HEIGHT = 0.072
"""Spawn height of the USD base_link above the ground [m] (rest: the wheel radius, 0.060)."""
ROS_BASE_IN_USD_BASE = (REAR_AXLE_X, 0.0, AXLE_Z)

WHEEL_JOINTS = ("fl_wheel_joint", "fr_wheel_joint", "rl_wheel_joint", "rr_wheel_joint")
STEER_JOINTS = ("fl_steering_joint", "fr_steering_joint")
SUSPENSION_JOINTS = ("fl_suspension_joint", "fr_suspension_joint", "rl_suspension_joint", "rr_suspension_joint")
SUSPENSIONS: tuple[str, ...] = ("stock", "real")
"""Both are the USD as authored (springs, dampers and preload are in it); there is no anti-roll bar."""
UNDER_ARM_JOINT_PRIMS: tuple[str, ...] = ()
SPRING_STIFFNESS = 340.0
"""Suspension slider spring [N/m] per corner (assumed: about 3.5 Hz heave for 0.70 kg per corner; carbon_spec.SPRING_N_PER_M)."""
SPRING_DAMPING = 15.0
"""Suspension slider damper [N*s/m] per corner (assumed, damping ratio about 0.5)."""
SUSPENSION_TARGETS = (-0.0206, -0.0209, -0.0262, -0.0266)
"""Slider drive targets (spring preload) [m], fl fr rl rr, written by RacingSim every physics step: -(chassis weight on that
corner) / :data:`SPRING_STIFFNESS` (the USD's drive targets, ``build_usd.py``: -17.3, -17.6, -22.9, -23.3 mm) minus about
3.3 mm, the amount the sliders still sat compressed with the USD targets (2026-11-25 ``check_car.py``, CPU, 4 position / 0
velocity iterations: the implicit drive is softer than its stiffness at these solver settings, as UNICORN_5's shock preload).
Re-measured after every change of mass or spring (``check_car.py`` prints the sliders at rest)."""


def _shift(mount: tuple[float, float, float]) -> tuple[float, float, float]:
    """A ROS-frame mount for the UNICORN_5 sensor factories, which add UNICORN_5's ROS-base offset: give them the point
    that lands on this car's frame."""
    return tuple(m + a - b for m, a, b in zip(mount, ROS_BASE_IN_USD_BASE, _u5.ROS_BASE_IN_USD_BASE))


def make_hokuyo(robot_prim_path: str, mesh_targets: Sequence[Any], *, mount=LASER_MOUNT, **kw):
    return _u5.make_hokuyo(robot_prim_path, mesh_targets, mount=_shift(mount), **kw)


def make_mid360(robot_prim_path: str, mesh_targets: Sequence[Any], *, mount=LIVOX_MOUNT, **kw):
    return _u5.make_mid360(robot_prim_path, mesh_targets, mount=_shift(mount), **kw)


def make_imu(robot_prim_path: str, *, mount=IMU_MOUNT, **kw):
    return _u5.make_imu(robot_prim_path, mount=_shift(mount), **kw)


def make_cfg(
    wheel_actuator: str = "dc_motor",
    solver_position_iterations: int = SOLVER_POSITION_ITERATIONS,
    solver_velocity_iterations: int = SOLVER_VELOCITY_ITERATIONS,
    steering_stiffness: float = STEERING_STIFFNESS,
    steering_damping: float = STEERING_DAMPING,
    steering_armature: float | None = STEERING_ARMATURE,
    wheel_armature: float | None = None,
    wheel_effort_limit: float | None = WHEEL_EFFORT_LIMIT,
    spring_stiffness: float = SPRING_STIFFNESS,
    spring_damping: float = SPRING_DAMPING,
):
    """Articulation configuration: UNICORN_5's wheel and steering actuators plus the slider springs (as UNICORN_light)."""
    from isaaclab_physx.sim.schemas import PhysxArticulationCfg, PhysxRigidBodyCfg

    import isaaclab.sim as sim_utils
    from isaaclab.actuators import DCMotorCfg, ImplicitActuatorCfg
    from isaaclab.assets import ArticulationCfg

    if wheel_actuator == "dc_motor":
        wheel = DCMotorCfg(
            joint_names_expr=[".*_wheel_joint$"], saturation_effort=WHEEL_SATURATION_EFFORT,
            actuator_effort_limit=wheel_effort_limit, actuator_velocity_limit=WHEEL_VELOCITY_LIMIT,
            joint_effort_limit=WHEEL_EFFORT_LIMIT, joint_velocity_limit=WHEEL_VELOCITY_LIMIT, stiffness=0.0,
            damping=WHEEL_DAMPING, armature=wheel_armature,
        )
    elif wheel_actuator == "implicit":
        wheel = ImplicitActuatorCfg(joint_names_expr=[".*_wheel_joint$"], joint_effort_limit=WHEEL_EFFORT_LIMIT,
                                    joint_velocity_limit=WHEEL_VELOCITY_LIMIT, stiffness=0.0, damping=WHEEL_DAMPING)
    else:
        raise ValueError(f"unknown wheel_actuator {wheel_actuator!r}")
    return ArticulationCfg(
        spawn=sim_utils.UsdFileCfg(
            usd_path=os.path.abspath(USD_PATH),
            rigid_props=[
                sim_utils.UsdPhysicsRigidBodyCfg(rigid_body_enabled=True),
                PhysxRigidBodyCfg(max_linear_velocity=MAX_LINEAR_VELOCITY, max_angular_velocity=MAX_ANGULAR_VELOCITY,
                                  max_depenetration_velocity=MAX_DEPENETRATION_VELOCITY, enable_gyroscopic_forces=True),
            ],
            articulation_props=[
                PhysxArticulationCfg(enabled_self_collisions=False, solver_position_iteration_count=solver_position_iterations,
                                     solver_velocity_iteration_count=solver_velocity_iterations, sleep_threshold=0.005,
                                     stabilization_threshold=0.001),
            ],
        ),
        init_state=ArticulationCfg.InitialStateCfg(pos=(0.0, 0.0, INIT_HEIGHT)),
        actuators={
            "wheel_drive": wheel,
            "steering": ImplicitActuatorCfg(joint_names_expr=list(STEER_JOINTS), joint_effort_limit=STEERING_EFFORT_LIMIT,
                                            joint_velocity_limit=STEERING_VELOCITY_LIMIT, stiffness=steering_stiffness,
                                            damping=steering_damping, armature=steering_armature),
            "suspension": ImplicitActuatorCfg(joint_names_expr=list(SUSPENSION_JOINTS), joint_effort_limit=1000.0,
                                              stiffness=spring_stiffness, damping=spring_damping),
        },
    )


def apply_suspension(robot_prim_paths, suspension: str = "stock") -> int:
    """Nothing to author: the USD has the slider springs, dampers, preload and the steering drives."""
    if suspension not in SUSPENSIONS:
        raise ValueError(f"suspension must be one of {SUSPENSIONS}, got {suspension!r}")
    return 0
