"""UNICORN_light — the light SRC_simple chassis (11 bodies: base_link, per corner a vertical prismatic suspension slider,
the front steering bodies, four wheels) under the same sensor mounts and frames as :mod:`UNICORN_5`.

For RL throughput comparisons with the fully linked SRC_dw car (``RacingSimCfg.chassis = "light"``, 2026-11-23, O3 study).
The USD is ``<assets>/car/chassis/SRX/SRC_simple.usd`` (asset archive; the lab's 2026-05-04 backup of the light chassis,
not the older ``UNICORN_2.usd`` of the lab base, which despite its documentation is an SRC_dw double-wishbone car). No sensor visuals are in this USD; the ray-cast sensors and the IMU work as on UNICORN_5 (they sit on
``base_link``), the camera does not (no ``base_link/cam`` prim).

Suspension. The USD's sliders have +-10 mm limits and no drive (the chassis rests on the stops). This module gives every
slider a spring and damper (:data:`SPRING_STIFFNESS`, :data:`SPRING_DAMPING`; implicit drive, preload targets
:data:`SUSPENSION_TARGETS`) and
``suspension="real"`` (the only one) authors a linear drive on each slider (the USD has none, and without one the actuator's gains do
nothing) and widens the limits to +-:data:`REAL_TRAVEL` so that the car rests on its springs; the spring is chosen
so that the body roll per m/s^2 of lateral acceleration is in the real car's 0.14-0.20 deg (measured on this car,
2026-11-23-o3-tires). There is no anti-roll bar (:data:`UNDER_ARM_JOINT_PRIMS` is empty).

Wheel colliders: cylinders r 0.0525 m, 0.045 m wide, without a physics material in the USD (PhysX default material).
Track 0.304 m (SRC_dw: 0.259 m), wheelbase 0.344 m, authored mass 3.75 kg (SRC_dw car with its sensors: 4.23 kg).
"""
from __future__ import annotations

import os

from ur_isaac.paths import car_usd

from .UNICORN_5 import (  # noqa: F401  (same mounts, frames, sensor models)
    AXLE_Z, CAMERA_MOUNT, FRONT_AXLE_X, IMU_MOUNT, IMU_RATE_HZ, LASER_FOV_DEG, LASER_MOUNT, LASER_RANGE, LASER_RATE_HZ,
    LASER_RES_DEG, LIVOX_MOUNT, LIVOX_PITCH_DEG, LIVOX_POINTS_PER_FRAME, LIVOX_RANGE, LIVOX_RATE_HZ, MAX_STEER,
    MAX_ANGULAR_VELOCITY, MAX_DEPENETRATION_VELOCITY, MAX_LINEAR_VELOCITY, REAR_AXLE_X, ROS_BASE_IN_USD_BASE,
    SOLVER_POSITION_ITERATIONS, SOLVER_VELOCITY_ITERATIONS, STEERING_ARMATURE, STEERING_DAMPING, STEERING_EFFORT_LIMIT,
    STEERING_STIFFNESS, STEERING_VELOCITY_LIMIT, WHEEL_DAMPING, WHEEL_EFFORT_LIMIT, WHEEL_RADIUS, WHEEL_SATURATION_EFFORT,
    WHEEL_VELOCITY_LIMIT, WHEELBASE, camera_intrinsics, make_camera, make_hokuyo, make_imu, make_mid360, static_transforms,
)

USD_PATH = car_usd("SRC_simple")
TRACK_WIDTH = 0.304
INIT_HEIGHT = 0.12
WHEEL_JOINTS = ("fl_wheel_joint", "fr_wheel_joint", "rl_wheel_joint", "rr_wheel_joint")
STEER_JOINTS = ("fl_steering_joint", "fr_steering_joint")
SUSPENSION_JOINTS = ("fl_sus2_joint", "fr_sus2_joint", "rl_sus2_joint", "rr_sus2_joint")
SUSPENSIONS: tuple[str, ...] = ("real",)
"""Only ``"real"``: :func:`apply_suspension` must author the joint drives the USD lacks (RacingSim calls it for every
suspension but ``"stock"``)."""
UNDER_ARM_JOINT_PRIMS: tuple[str, ...] = ()
SPRING_STIFFNESS = 300.0
"""Suspension slider spring [N/m] per corner. With sliders the lateral tire forces reach the chassis at the hub height, so the
roll moment arm is short and the spring must be soft for the real roll gain (1000 N/m gave 0.04-0.06 deg/(m/s^2))."""
SPRING_DAMPING = 15.0
"""Suspension slider damper [N*s/m] per corner."""
REAL_TRAVEL = 0.050
"""Slider limits of ``suspension="real"`` [m] (USD: 0.010)."""
SUSPENSION_TARGETS = (-0.0287, -0.0287, -0.0323, -0.0323)
"""Slider drive targets (spring preload) [m], fl fr rl rr, = -(static corner load) / :data:`SPRING_STIFFNESS`, so that the car
rests near the authored slider position (0) instead of sagging 30 mm onto its body colliders. RacingSim writes them every
physics step (``RacingSim._apply_physx``; the actuator's position targets are zero otherwise)."""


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
    """Articulation configuration, the same actuators as :func:`UNICORN_5.make_cfg` plus the slider springs."""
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
    """Author what the USD lacks (call before the simulation starts): a linear drive on each suspension slider (spring,
    damper) with the limits widened to +-:data:`REAL_TRAVEL`, and an angular drive on the two steering joints. The USD has
    no joint drives at all; without them PhysX ignores the implicit actuators' gains (the steering joints then run to their
    +-30 deg limits under the tire forces and the chassis sits on its colliders)."""
    if suspension not in SUSPENSIONS:
        raise ValueError(f"suspension must be one of {SUSPENSIONS}, got {suspension!r}")
    import isaaclab.sim as sim_utils
    from pxr import UsdPhysics

    stage = sim_utils.get_current_stage()
    n = 0
    for root in robot_prim_paths:
        for name in SUSPENSION_JOINTS:
            prim = stage.GetPrimAtPath(f"{root}/{name}")
            if not prim.IsValid():
                raise RuntimeError(f"no suspension joint {root}/{name}")
            prim.GetAttribute("physics:lowerLimit").Set(-float(REAL_TRAVEL))
            prim.GetAttribute("physics:upperLimit").Set(float(REAL_TRAVEL))
            # the USD has no drive on the sliders; without one PhysX ignores the actuator's stiffness and damping
            drive = UsdPhysics.DriveAPI.Apply(prim, "linear")
            drive.CreateTypeAttr("force")
            drive.CreateStiffnessAttr(float(SPRING_STIFFNESS))
            drive.CreateDampingAttr(float(SPRING_DAMPING))
            drive.CreateTargetPositionAttr(0.0)
            n += 1
        for name in STEER_JOINTS:
            prim = stage.GetPrimAtPath(f"{root}/{name[:2]}_steering/{name}")
            if not prim.IsValid():
                raise RuntimeError(f"no steering joint {root}/{name[:2]}_steering/{name}")
            drive = UsdPhysics.DriveAPI.Apply(prim, "angular")
            drive.CreateTypeAttr("force")
            drive.CreateStiffnessAttr(float(STEERING_STIFFNESS))
            drive.CreateDampingAttr(float(STEERING_DAMPING))
            drive.CreateTargetPositionAttr(0.0)
            n += 1
    return n
