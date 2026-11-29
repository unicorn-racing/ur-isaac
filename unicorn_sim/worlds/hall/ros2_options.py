"""Options of ``scripts/ros2_sim.py`` for running the stack in a hall world like the real car (2026-11-23).

Three independent options, all off by default (then every function here is the identity and ``ros2_sim.py`` runs as
before, bit for bit):

``--world hall_v1_flat``
    The car drives in the hall USD of stream B2 (``results/2026-11-23-hall-v1/usd/hall_v1_flat.usda``, the 11-11 room
    in the floor frame F of ``scene_spec.json``; ``--hall-usd`` for another file) instead of between walls built from
    the map. ``--map`` is then only the map the stack gets on ``/map`` (the car's virtual track, the driven path +- 1 m:
    the room has no walls along the track); no walls are built from it. The 2D lidar and the Mid-360 intersect the
    hall's visual meshes (walls, curtains, pilasters, objects, panel, ceiling) and the ray-caster floor tiles at
    z = 0. Physics: the RacingSim ground plane stays the floor (z = 0, the same plane as the flat hall's floor, and it
    carries the car's floor material: O3's zero-friction ground or ``--ground-friction``); the hall's own floor collider
    is switched off; its wall/pilaster/object colliders stay (friction 1.0 / 0.9). Wall contact (``wall_contact``,
    ``/pitwall/events``) then means "the body is within one cell of the virtual track's boundary", i.e. a track-limit
    exit, not a physical contact.

``--command-map car``
    The Ackermann command goes through the real car's VESC driver and the identified actuator maps, as on 2026-11-11:
    ERPM = 3447.54 * speed (car's vesc.yaml), servo = clip(0.5153 * steer + 0.41, servo_min, servo_max) (the car's gain and
    offset, the servo range the fit found), wheel angle = 1.4622 * (servo - 0.4394), wheel speed = ERPM / ERPM per m/s of
    the tire set (normal 3172). So the car runs 8.7 % faster than commanded and steers 0.7535 * steer - 2.46 deg, as the
    real one (``sysid/out/vehicle_params_v2.yaml``: ``ackermann``, ``steering``, ``erpm_per_mps``). These are the static maps
    the validation harness uses for the physx backends; the dynamics of the servo and the motor are the PhysX car's own
    (steering drive) or O3's drivetrain.

``--imu-frame car``
    ``/imu/data`` in the real MicroStrain's orientation: the car's IMU x axis points backwards (on 11-11 its a_x is the
    negative forward acceleration, correlation -0.99), so gyro and accelerometer x and y change sign and the
    ``base_link -> imu`` transform gets a 180 deg yaw. The stack's controller scales the steering with
    ``-linear_acceleration.x`` of ``/imu/data`` (``dec_scaler_for_steer`` when it is <= -3 m/s^2); with the sim's default
    frame that sign is the opposite of the car's. ``/livox/imu`` is not changed.
"""
from __future__ import annotations

import os

from unicorn_sim import paths

# world name -> hall USD under the assets root (RACING_SIM_ASSETS, unicorn_sim/paths.py). hall_v1_flat is not in the
# 0.1.1-beta asset archive; it works when <assets>/hall_v1_flat/ is there or with --hall-usd.
# room_i104 (2026-11-26): lab room I104, walls/floor/pillars from the MID-360 map, furniture and the flexible ducts on the
# floor as separate Blender assets (sim-assets tools/room_i104), lidar-checked in Isaac (scripts/check_world.py).
WORLDS = {"hall_v2": paths.hall_usd("hall_v2"),
          "hall_v1_flat": os.path.join(paths.assets_root(), "hall_v1_flat", "hall_v1_flat.usda"),
          "room_i104": paths.hall_usd("room_i104")}
# RTX exposure per world in stops (hall_world.set_exposure): what makes the RTX frames about as bright as the real ones.
WORLD_EXPOSURE = {"hall_v2": 1.0, "hall_v1_flat": 1.0, "room_i104": 0.5}
HALL_PRIM = "/World/Hall"
PARAMS_FILE = paths.params_file("vehicle_params_v2.yaml")


def add_args(parser) -> None:
    g = parser.add_argument_group("world and car interface (unicorn_sim/worlds/hall/ros2_options.py)")
    g.add_argument("--world", default="", choices=["", *WORLDS],
                   help="hall_v1_flat = drive in the 11-11 hall (floor frame F) instead of between walls from --map; "
                        "--map is then only what /map carries (the virtual track). hall_v2 = the same room, image-textured, "
                        "objects as assets, curtains closed (stream B, 2026-11-23). room_i104 = lab room I104 (12.6 x 29.1 m, "
                        "L-shaped; furniture and the aluminium ducts on the floor as they were mapped on 2026-11-26). "
                        "Default: walls from --map")
    g.add_argument("--world-exposure", type=float, default=None,
                   help="--world: RTX exposure in stops (camera images, viewport, livestream). Default: per world "
                        "(hall_v2 +1, room_i104 +0.5; WORLD_EXPOSURE)")
    g.add_argument("--viz-hz", type=float, default=30.0, help="redraw rate of an open GUI window / livestream [Hz] "
                   "(RacingSimCfg.viz_hz; lower it to keep real time, e.g. 10)")
    g.add_argument("--detection-box", action="store_true",
                   help="RoboRacer-style detection box (12 x 12 x 20 cm) on the chassis over the rear axle (visual only)")
    g.add_argument("--camera-mount", default="",
                   help="front camera pose: 'box' = on the detection box's front face (UNICORN_5.BOX_CAMERA_MOUNT, 10 deg down), "
                        "or x,y,z,pitch_deg in the ROS base frame. Default: the bumper mount of the car USD")
    g.add_argument("--view", default="", help="GUI camera eye and target ex,ey,ez,tx,ty,tz (default: behind the start pose)")
    g.add_argument("--hall-usd", default="", help="--world: the hall USD (default: <assets>/<world>/<world>_flat.usda)")
    g.add_argument("--command-map", default="", choices=["", "car"],
                   help="car = the real car's VESC conversion and identified actuator maps on every command (speed x 1.087, "
                        "steer 0.7535 x - 2.46 deg for normal tires). Default: the command is the wheel target")
    g.add_argument("--command-map-tire", default="normal", help="--command-map car: tire set of the ERPM per m/s")
    from unicorn_sim.worlds.duct import ros2_track

    ros2_track.add_args(g)
    g.add_argument("--imu-frame", default="", choices=["", "car"],
                   help="car = /imu/data in the real MicroStrain orientation (x backwards). Default: aligned with base_link")


def resolve_args(args) -> None:
    """After parse_args: --track fills --world, --map (the ducts' own map) and --start when they are not given."""
    from unicorn_sim.worlds.duct import ros2_track

    ros2_track.resolve_args(args)
    if not args.map:
        raise SystemExit("ros2_sim.py: --map is required (or --track <layout>)")


def published_map(rs, args):
    """The map /map carries: rs.map (default), --map when a duct track gives rs.map the ducts, or none (--no-map-publish)."""
    from unicorn_sim.worlds.duct import ros2_track

    return ros2_track.published_map(rs, args)


def track_map_yaml(args) -> str:
    """The map RacingSim builds walls from: none in a hall world."""
    return "" if args.world else args.map


def camera_mount(args) -> tuple[tuple[float, float, float] | None, float]:
    """(mount, pitch_deg) of --camera-mount (mount None = the USD's bumper mount)."""
    v = getattr(args, "camera_mount", "")
    if not v:
        return None, 0.0
    if v == "box":
        from unicorn_sim.vehicles import UNICORN_5 as car

        return tuple(car.BOX_CAMERA_MOUNT), float(car.BOX_CAMERA_PITCH_DEG)
    x, y, z, p = (float(t) for t in v.split(","))
    return (x, y, z), p


def cfg_kwargs(args) -> dict:
    viz = {"viz_hz": args.viz_hz} if getattr(args, "viz_hz", 30.0) != 30.0 else {}
    mount, pitch = camera_mount(args)
    if mount is not None:
        viz.update(camera_mount=mount, camera_pitch_deg=pitch)
    if getattr(args, "detection_box", False):
        viz["detection_box"] = True
    if not args.world:
        return viz
    from unicorn_sim.worlds.duct import ros2_track

    return {"raycast_extra_targets": (HALL_PRIM + "/visual",) + ros2_track.raycast_targets(args), **viz}


def setup(rs, args) -> dict:
    """After ``RacingSim(...)``, before ``sim.reset()``: spawn the hall, give the sim the stack's map for ``/map`` and the
    track-limit check, and turn the chassis IMU into the car's frame. Returns what was done (for the summary)."""
    info: dict = {}
    if args.world:
        import isaaclab.sim as sim_utils

        from unicorn_sim.worlds.hall.hall_world import spawn_hall
        from unicorn_sim.worlds.map_track import load_map

        usd = paths.require(os.path.abspath(args.hall_usd or WORLDS[args.world]), f"hall USD of --world {args.world}")
        n_col = spawn_hall(usd, prim_path=HALL_PRIM, disable_ground=False)
        from unicorn_sim.worlds.hall.hall_world import set_exposure

        exposure = args.world_exposure if args.world_exposure is not None else WORLD_EXPOSURE.get(args.world, 0.0)
        set_exposure(exposure)
        floor = sim_utils.get_current_stage().GetPrimAtPath(HALL_PRIM + "/collision/floor_col")
        if not floor.IsValid():
            raise RuntimeError(f"{usd}: no {HALL_PRIM}/collision/floor_col (expected the B2 hall layout)")
        floor.SetActive(False)
        from unicorn_sim.worlds.duct import ros2_track

        ros2_track.write_track_map(args)      # --track: the ducts' map may be --map
        rs.map = load_map(args.map)
        rs._edt = rs._distance_field()
        info = {"world": args.world, "hall_usd": usd, "exposure_stops": exposure, "hall_colliders": n_col - 1, "hall_floor_collider": "off",
                "raycast_targets": list(rs.cfg.raycast_extra_targets), "stack_map": os.path.abspath(args.map)}
        info.update(ros2_track.setup(rs, args))
    if args.imu_frame == "car":
        import torch

        imu = rs.imu
        flip = torch.tensor([-1.0, -1.0, 1.0], device=rs.device)

        def imu_car_frame(livox: bool = False):
            gyro, acc = imu(livox=livox)
            return (gyro, acc) if livox else (gyro * flip, acc * flip)

        rs.imu = imu_car_frame
        info["imu_frame"] = "car (x backwards)"
    return info


def static_transforms(transforms: dict, args) -> dict:
    if args.imu_frame == "car" and "imu" in transforms:
        transforms = dict(transforms)
        transforms["imu"] = (transforms["imu"][0], (0.0, 0.0, 1.0, 0.0))
    return transforms


class CarCommandMap:
    """Ackermann (speed, steer) -> the wheel speed and wheel angle the real car makes of it (see the module docstring)."""

    def __init__(self, tire: str = "normal", params_file: str = PARAMS_FILE):
        import yaml

        with open(params_file) as f:
            m = yaml.safe_load(f)["model"]
        a, s = m["ackermann"], m["steering"]
        if s.get("cubic", 0.0):
            raise ValueError("CarCommandMap: a cubic steering map is not implemented")
        self.erpm_gain = float(a["speed_to_erpm_gain"])
        self.servo_gain = float(a["steering_angle_to_servo_gain"])
        self.servo_offset = float(a["steering_angle_to_servo_offset"])
        self.servo_zero, self.angle_gain = float(s["servo_zero"]), float(s["gain"])
        self.servo_min, self.servo_max = float(s["servo_min"]), float(s["servo_max"])
        self.kerpm = float(m["erpm_per_mps"][tire])

    def __call__(self, speed: float, steer: float) -> tuple[float, float]:
        servo = min(max(self.servo_gain * steer + self.servo_offset, self.servo_min), self.servo_max)
        return self.erpm_gain * speed / self.kerpm, self.angle_gain * (servo - self.servo_zero)

    def describe(self) -> dict:
        return {"speed_scale": self.erpm_gain / self.kerpm, "steer_scale": self.angle_gain * self.servo_gain,
                "steer_offset_rad": self.angle_gain * (self.servo_offset - self.servo_zero),
                "servo_range": [self.servo_min, self.servo_max], "erpm_per_mps": self.kerpm}


def command_map(args):
    """``(speed, steer) -> (speed, steer)`` applied before ``RacingSim.set_command``; the identity by default."""
    if args.command_map == "car":
        return CarCommandMap(args.command_map_tire)
    return None
