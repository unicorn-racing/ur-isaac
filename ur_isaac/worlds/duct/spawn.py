"""Spawn a static duct track (``layout.DuctLayout``) into the running Isaac stage.

    /World/Duct/visual/<run>        Mesh: the fabric tube (UsdPreviewSurface, yellow or grey fabric (``look``) + weave normal/roughness maps)
    /World/Duct/visual/<run>_ribs   Mesh: dark hoop bands every 0.1 m
    /World/Duct/collision/<run>/cNNNN  static Capsule colliders on the duct axis (z = D/2), radius D/2

The 2D lidar and the Mid-360 ray-cast ``/World/Duct/visual`` (RacingSimCfg.raycast_extra_targets). Static: no rigid
body, so PhysX treats the capsules as fixed world geometry. Colours and weave maps follow duct_sim (builder.py:
cloth (0.78, 0.60, 0.05), hoops (0.03, 0.03, 0.03); geometry.py: fabric roughness 1.0, ior 1.02).
The UsdPreviewSurface material block with the weave texture readers (``_material``) is adapted from duct_sim's
``geometry.py`` (``matte_look``), the lab's flexible_duct_isaac repository, commit 3936853 (no licence file there; NOTICE.md).
"""
from __future__ import annotations

import math
import os

import numpy as np

from .geometry import capsule_chain, rib_mesh, tube_mesh
from .layout import DuctLayout

DUCT_PRIM = "/World/Duct"
TEX = os.path.join(os.path.dirname(os.path.abspath(__file__)), "textures")
CLOTH_COLOUR = (0.78, 0.60, 0.05)
RIB_COLOUR = (0.03, 0.03, 0.03)
LOOKS = {
    # duct_sim's yellow fabric with black hoops (default, as before)
    "yellow": {"cloth": CLOTH_COLOUR, "rib": RIB_COLOUR},
    # the hall's real ducts (2026-11-24): grey flexible duct, dark hoops. Linear albedo from video frames 548 and 700 of
    # the 2026-11-23 hall capture: duct median / floor median in the same frame x the hall v2 floor albedo
    # (textures.json floor_laminate, lin 0.27/0.15/0.065) -> lin (0.109, 0.110, 0.089) and (0.102, 0.108, 0.111), mean used;
    # the hoops/grooves (10th percentile luminance of the duct pixels) are 0.12-0.20 of the median -> dark grey 0.02
    "grey": {"cloth": (0.106, 0.109, 0.100), "rib": (0.02, 0.02, 0.02)},
    # aluminium-foil flex duct (lab room I104, 2026-11-28): silver sleeve, darker corrugation rings every 3 cm, metallic
    "alu": {"cloth": (0.80, 0.80, 0.82), "rib": (0.52, 0.52, 0.55), "metallic": 0.35, "roughness": 0.35, "weave": False,
            "rib_period": 0.03},
}


def _material(stage, path: str, colour, roughness: float, ior: float, weave: bool, metallic: float = 0.0):
    from pxr import Gf, Sdf, UsdShade

    mat = UsdShade.Material.Define(stage, path)
    sh = UsdShade.Shader.Define(stage, path + "/surface")
    sh.CreateIdAttr("UsdPreviewSurface")
    sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*colour))
    sh.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(float(metallic))
    sh.CreateInput("ior", Sdf.ValueTypeNames.Float).Set(float(ior))
    rough = sh.CreateInput("roughness", Sdf.ValueTypeNames.Float)
    rough.Set(float(roughness))
    if weave:
        st = UsdShade.Shader.Define(stage, path + "/stReader")
        st.CreateIdAttr("UsdPrimvarReader_float2")
        st.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
        stout = st.CreateOutput("result", Sdf.ValueTypeNames.Float2)
        tn = UsdShade.Shader.Define(stage, path + "/weaveNormal")
        tn.CreateIdAttr("UsdUVTexture")
        tn.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(os.path.join(TEX, "weave_normal.png"))
        tn.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(stout)
        tn.CreateInput("wrapS", Sdf.ValueTypeNames.Token).Set("repeat")
        tn.CreateInput("wrapT", Sdf.ValueTypeNames.Token).Set("repeat")
        tn.CreateInput("scale", Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(2, 2, 2, 1))
        tn.CreateInput("bias", Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(-1, -1, -1, 0))
        tn.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("raw")
        sh.CreateInput("normal", Sdf.ValueTypeNames.Normal3f).ConnectToSource(tn.CreateOutput("rgb", Sdf.ValueTypeNames.Float3))
        tr = UsdShade.Shader.Define(stage, path + "/weaveRough")
        tr.CreateIdAttr("UsdUVTexture")
        tr.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(os.path.join(TEX, "weave_rough.png"))
        tr.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(stout)
        tr.CreateInput("wrapS", Sdf.ValueTypeNames.Token).Set("repeat")
        tr.CreateInput("wrapT", Sdf.ValueTypeNames.Token).Set("repeat")
        tr.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("raw")
        rough.ConnectToSource(tr.CreateOutput("r", Sdf.ValueTypeNames.Float))
    mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface")
    return mat


def _mesh(stage, path: str, verts: np.ndarray, tris: np.ndarray, colour, uv: np.ndarray | None = None):
    from pxr import Gf, Sdf, UsdGeom, Vt

    m = UsdGeom.Mesh.Define(stage, path)
    m.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(verts, np.float32)))
    m.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(tris), 3, np.int32)))
    m.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(np.ascontiguousarray(tris.reshape(-1), np.int32)))
    m.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    m.CreateDisplayColorAttr().Set([Gf.Vec3f(*colour)])
    lo, hi = verts.min(0), verts.max(0)
    m.CreateExtentAttr([Gf.Vec3f(*map(float, lo)), Gf.Vec3f(*map(float, hi))])
    if uv is not None:
        pv = UsdGeom.PrimvarsAPI(m).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.faceVarying)
        pv.Set(Vt.Vec2fArray.FromNumpy(np.ascontiguousarray(uv, np.float32)))
    return m


def spawn_duct_track(layout: DuctLayout, prim_path: str = DUCT_PRIM, friction: tuple[float, float] = (0.8, 0.7),
                     collision: bool = True, ribs: bool = True, look: str = "yellow") -> dict:
    """Author the duct track (in the hall frame F) on the current stage. Call after ``RacingSim(...)``, before
    ``sim.reset()``. ``look``: a key of :data:`LOOKS` (colours only; geometry, weave maps and colliders are the same).
    Returns counts for the run summary."""
    import isaaclab.sim as sim_utils
    from pxr import Gf, UsdGeom, UsdPhysics, UsdShade

    stage = sim_utils.get_current_stage()
    UsdGeom.Xform.Define(stage, prim_path)
    UsdGeom.Xform.Define(stage, prim_path + "/visual")
    look = layout.track.get("duct", {}).get("look", look)     # the track's own look (track.json duct.look) wins
    if look not in LOOKS:
        raise ValueError(f"duct look {look!r}: use one of {sorted(LOOKS)}")
    L = LOOKS[look]
    cloth_c, rib_c = L["cloth"], L["rib"]
    mt = L.get("metallic", 0.0)
    cloth = _material(stage, prim_path + "/Looks/fabric", cloth_c, L.get("roughness", 1.0), 1.02, weave=L.get("weave", True), metallic=mt)
    rib = _material(stage, prim_path + "/Looks/hoop", rib_c, 0.55 if not mt else 0.45, 1.45, weave=False, metallic=mt)
    rib_period = L.get("rib_period", 0.1)
    D = layout.diameter
    info = {"duct_prim": prim_path, "diameter": D, "look": look, "runs": {}}
    n_caps = 0
    if collision:
        UsdGeom.Xform.Define(stage, prim_path + "/collision")
        mat_path = prim_path + "/physics_material"
        cfg = sim_utils.RigidBodyMaterialCfg(static_friction=friction[0], dynamic_friction=friction[1], restitution=0.0)
        cfg.func(mat_path, cfg)
    for k, run in enumerate(layout.runs_hall()):
        name = "".join(ch if ch.isalnum() else "_" for ch in run.get("name", f"run{k}"))
        closed = bool(run.get("closed", False))
        v, t, uv = tube_mesh(run["points"], closed, D, spacing=0.05)
        m = _mesh(stage, f"{prim_path}/visual/{name}", v, t, cloth_c, uv)
        UsdShade.MaterialBindingAPI.Apply(m.GetPrim()).Bind(cloth)
        nr = 0
        if ribs:
            rv, rt = rib_mesh(run["points"], closed, D, period=rib_period)
            rm = _mesh(stage, f"{prim_path}/visual/{name}_ribs", rv, rt, rib_c)
            UsdShade.MaterialBindingAPI.Apply(rm.GetPrim()).Bind(rib)
            nr = len(rt)
        caps = []
        if collision:
            UsdGeom.Xform.Define(stage, f"{prim_path}/collision/{name}")
            caps = capsule_chain(run["points"], closed, D, seg_len=0.3)
            for i, (cx, cy, cz, yaw, hh, r) in enumerate(caps):
                c = UsdGeom.Capsule.Define(stage, f"{prim_path}/collision/{name}/c{i:04d}")
                c.CreateAxisAttr("X")
                c.CreateRadiusAttr(r)
                c.CreateHeightAttr(2.0 * hh)
                c.CreatePurposeAttr(UsdGeom.Tokens.guide)       # collider only, not rendered
                xf = UsdGeom.Xformable(c)
                xf.AddTranslateOp().Set(Gf.Vec3d(cx, cy, cz))
                xf.AddRotateZOp().Set(math.degrees(yaw))
                UsdPhysics.CollisionAPI.Apply(c.GetPrim())
                sim_utils.bind_physics_material(str(c.GetPath()), mat_path)
            n_caps += len(caps)
        info["runs"][name] = {"closed": closed, "tube_triangles": int(len(t)), "rib_triangles": int(nr), "capsules": len(caps)}
    info["capsules"] = n_caps
    info["raycast_target"] = prim_path + "/visual"
    return info
