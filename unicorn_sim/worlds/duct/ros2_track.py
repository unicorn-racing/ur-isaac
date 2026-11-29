"""``scripts/ros2_sim.py --track <layout>``: a static duct track in a hall world (2026-11-24). Off by default.

``--track hall_oval_v1`` (a name in ``layouts/`` or a yaml path):
  * ``--world`` defaults to the layout's hall, ``--start`` to the layout's start pose (in F);
  * the ducts are spawned at ``/World/Duct`` (``spawn.py``): visual tube meshes that the 2D lidar and the Mid-360 ray-cast,
    static capsule colliders;
  * the sim's own map (wall-contact check, ``wall_contacts`` / ``/pitwall/events``) is the ducts' footprint rasterised at
    5 cm in F (``geometry.rasterize``), written to ``--track-map-dir``. Contact then means "the car body is within one cell
    (5 cm) of a duct's footprint" — a physical touch of the duct, not a track-limit exit;
  * ``/map`` carries ``--map`` when it is given (e.g. the stack's own SLAM map), else the ducts' map; ``--no-map-publish``
    sends none (the stack's map_server or SLAM owns ``/map``).
"""
from __future__ import annotations

import math
import os

DEFAULT_MAP_DIR = os.path.expanduser("~/.cache/unicorn-sim/duct_maps")


def add_args(g) -> None:
    g.add_argument("--track", default="",
                   help="duct track layout (unicorn_sim/worlds/duct/layouts/<name>.yaml or a yaml path): static Ø0.4 m ducts "
                        "in the hall; sets --world/--start from the layout and checks contact against the ducts. Default: none")
    g.add_argument("--track-map-dir", default=DEFAULT_MAP_DIR, help="--track: where the ducts' occupancy map is written")
    g.add_argument("--no-map-publish", action="store_true", help="do not publish /map (the stack's map_server or SLAM owns it)")
    g.add_argument("--duct-look", default="yellow", choices=["yellow", "grey"],
                   help="--track: duct colours: yellow fabric + black hoops (duct_sim, default) or grey + dark hoops (the hall's real ducts)")


def resolve_args(args) -> None:
    if not args.track:
        return
    args._map_given = bool(args.map)
    from .layout import load_layout

    lay = load_layout(args.track)
    args._duct_layout = lay
    if not args.world:
        args.world = lay.hall
    if not args.start and not args.sim_yaml:
        x, y, yaw = lay.start_pose()
        args.start = f"{x:.4f},{y:.4f},{yaw:.5f}"
    # the map file itself is written in setup(): scipy must not be imported before Kit starts (its OpenBLAS threads
    # crash Kit's fork at startup: pthread_join in blas_thread_shutdown_)
    args._duct_map = os.path.join(args.track_map_dir, f"{lay.name}_ducts.yaml")
    if not args.map:
        args.map = args._duct_map


def raycast_targets(args) -> tuple:
    if not getattr(args, "track", ""):
        return ()
    from .spawn import DUCT_PRIM

    return (DUCT_PRIM + "/visual",)


def write_track_map(args) -> None:
    """Write the ducts' occupancy map (after Kit has started; idempotent)."""
    if not getattr(args, "track", "") or getattr(args, "_duct_map_written", False):
        return
    from .geometry import rasterize, write_map

    lay = args._duct_layout
    os.makedirs(args.track_map_dir, exist_ok=True)
    occ, origin = rasterize(lay.runs_hall(), lay.diameter, 0.05, margin=3.0)
    write_map(args._duct_map[:-5], occ, origin, 0.05)
    args._duct_map_written = True


def setup(rs, args) -> dict:
    """After the hall is spawned: spawn the ducts and make the ducts' map the sim's contact map."""
    if not getattr(args, "track", ""):
        return {}
    from unicorn_sim.worlds.map_track import load_map

    from .spawn import spawn_duct_track

    lay = args._duct_layout
    write_track_map(args)
    info = spawn_duct_track(lay, look=getattr(args, "duct_look", "yellow"))
    rs.map = load_map(args._duct_map)
    rs._edt = rs._distance_field()
    sx, sy, syaw = (float(v) for v in args.start.split(","))
    return {"track": lay.describe(), "duct": info, "contact_map": args._duct_map,
            "start_F": [sx, sy, syaw], "start_yaw_deg": math.degrees(syaw)}


def published_map(rs, args):
    if getattr(args, "no_map_publish", False):
        return None
    if getattr(args, "track", "") and getattr(args, "_map_given", False):
        from unicorn_sim.worlds.map_track import load_map

        return load_map(args.map)
    return rs.map
