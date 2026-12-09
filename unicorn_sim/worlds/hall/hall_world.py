"""Put a hall USD (``blender/b2_hall_v1.py``) into a running Isaac Lab stage as the static world.

Used without touching :class:`~unicorn_sim.sim.racing_sim.RacingSim`: build the ``RacingSim`` with
``map_yaml=""`` (no walls), call :func:`spawn_hall` **before** ``sim.reset()``, and the car drives on the hall's
collision meshes (``/root/collision`` of the asset: floor slab or floor height field, wall and object boxes).
The ``RacingSim`` ground plane is deactivated by default, so with the as-mapped floor (heights -9 to +6 cm)
the car rests on the hall floor and not on z = 0.

    from unicorn_sim.worlds.hall import spawn_hall, floor_height_fn
    spawn_hall("/path/hall_v1_flat.usda")                         # after RacingSim(...), before sim.reset()
    h = floor_height_fn("/path/hall_v1_layout.json", "mapped")    # floor z at (x, y), for start poses
"""
from __future__ import annotations

import json
import math

import numpy as np


def spawn_hall(usd_path: str, prim_path: str = "/World/Hall", ground_prim: str = "/World/ground",
               disable_ground: bool = True, friction: tuple[float, float] = (1.0, 0.9), light_scale: float = 1.0,
               hide_ground: bool = True) -> int:
    """Reference ``usd_path`` at ``prim_path``, give its colliders the ground's friction, optionally deactivate
    the ``RacingSim`` ground plane, multiply the intensity of the world's own lights by ``light_scale`` (1 = as
    authored). With the ground kept (``disable_ground=False``) its plane is made invisible (``hide_ground``): it lies at
    z = 0 like the world's own floor, and the two fought in RTX (flickering blocks and streaks on the floor, 2026-11-26);
    its collider stays the car's floor. Returns the number of collision meshes found."""
    import isaaclab.sim as sim_utils
    from pxr import Usd, UsdPhysics

    stage = sim_utils.get_current_stage()
    prim = stage.DefinePrim(prim_path, "Xform")
    prim.GetReferences().AddReference(usd_path)
    mat_path = prim_path + "_physics_material"
    cfg = sim_utils.RigidBodyMaterialCfg(static_friction=friction[0], dynamic_friction=friction[1], restitution=0.0)
    cfg.func(mat_path, cfg)
    n = 0
    for p in Usd.PrimRange(prim):
        if p.HasAPI(UsdPhysics.CollisionAPI):
            sim_utils.bind_physics_material(str(p.GetPath()), mat_path)
            n += 1
    if light_scale != 1.0:
        from pxr import UsdLux

        for p in Usd.PrimRange(prim):
            if p.HasAPI(UsdLux.LightAPI) or p.GetTypeName().endswith("Light"):
                a = UsdLux.LightAPI(p).GetIntensityAttr()
                if a and a.Get() is not None:
                    a.Set(float(a.Get()) * light_scale)
    g = stage.GetPrimAtPath(ground_prim)
    if disable_ground:
        if g.IsValid():
            g.SetActive(False)
    elif hide_ground and g.IsValid():
        from pxr import UsdGeom

        UsdGeom.Imageable(g).MakeInvisible()
    return n


def set_exposure(stops: float) -> None:
    """RTX camera exposure for every camera and the viewport: ``filmIso = 100 * 2^stops`` (the tone mapper's ISO; 0 = the
    renderer's default). The twins' lights are guesses (no measured lux), so their brightness is set here, like a
    camera's exposure, rather than by scaling lights: x2.5 on hall v2's lights moved the mean grey 0.29 -> 0.31,
    +1 stop moved it to 0.45 (the real frames: 0.42-0.61), 2026-11-26."""
    import carb

    carb.settings.get_settings().set("/rtx/post/tonemap/filmIso", 100.0 * 2.0 ** float(stops))


def floor_height_fn(layout_json: str, variant: str):
    """``f(x, y) -> z`` of the hall floor in the floor frame F: 0 for ``flat``, the smoothed height field
    (bilinear, as the Blender script) for ``mapped``."""
    if variant == "flat":
        return lambda x, y: 0.0
    L = json.load(open(layout_json))
    e1, e2 = np.array(L["room_frame"]["e1"]), np.array(L["room_frame"]["e2"])
    fh = L["floor_heightfield"]
    a0, b0, c = fh["a0"], fh["b0"], fh["cell"]
    Z = np.array(fh["z"])

    def f(x, y):
        a, b = x * e1[0] + y * e1[1], x * e2[0] + y * e2[1]
        fi, fj = (a - a0) / c - 0.5, (b - b0) / c - 0.5
        i0 = int(np.clip(math.floor(fi), 0, Z.shape[0] - 2))
        j0 = int(np.clip(math.floor(fj), 0, Z.shape[1] - 2))
        ti, tj = float(np.clip(fi - i0, 0, 1)), float(np.clip(fj - j0, 0, 1))
        return float((1 - ti) * (1 - tj) * Z[i0, j0] + ti * (1 - tj) * Z[i0 + 1, j0]
                     + (1 - ti) * tj * Z[i0, j0 + 1] + ti * tj * Z[i0 + 1, j0 + 1])

    return f
