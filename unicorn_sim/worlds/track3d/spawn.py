"""Spawn a :class:`~unicorn_sim.worlds.track3d.geometry.Track3D` into the running Isaac stage: one static triangle mesh
(top surface and side skirts) with a collider and a physics material, and two thin edge lines; optionally a terrain
mesh under it (:func:`spawn_terrain`).

    /World/Track3D/surface   Mesh, collision approximation "none" (the triangle mesh itself; static, no rigid body)
    /World/Track3D/edges     BasisCurves along both edges (visual only)
"""
from __future__ import annotations

import numpy as np

from .geometry import Track3D

TRACK3D_PRIM = "/World/Track3D"
ASPHALT = (0.09, 0.09, 0.10)
EDGE = (0.75, 0.20, 1.00)


def _preview_material(stage, path: str, colour, roughness: float = 0.85, emissive=None):
    from pxr import Gf, Sdf, UsdShade

    mat = UsdShade.Material.Define(stage, path)
    sh = UsdShade.Shader.Define(stage, path + "/shader")
    sh.CreateIdAttr("UsdPreviewSurface")
    sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*colour))
    sh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(roughness)
    if emissive is not None:
        sh.CreateInput("emissiveColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*emissive))
    mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface")
    return mat


def spawn_track3d(track: Track3D, prim_path: str = TRACK3D_PRIM, friction: tuple[float, float] = (1.0, 0.9),
                  colour=ASPHALT, edge_colour=EDGE) -> None:
    import omni.usd
    from pxr import Gf, Sdf, UsdGeom, UsdPhysics, UsdShade, Vt

    stage = omni.usd.get_context().get_stage()
    UsdGeom.Xform.Define(stage, prim_path)
    V, F = track.mesh()
    mesh = UsdGeom.Mesh.Define(stage, prim_path + "/surface")
    mesh.CreatePointsAttr(Vt.Vec3fArray([Gf.Vec3f(*map(float, p)) for p in V]))
    mesh.CreateFaceVertexCountsAttr(Vt.IntArray([3] * len(F)))
    mesh.CreateFaceVertexIndicesAttr(Vt.IntArray([int(i) for i in F.reshape(-1)]))
    mesh.CreateSubdivisionSchemeAttr("none")
    mesh.CreateDoubleSidedAttr(True)
    lo, hi = V.min(0), V.max(0)
    mesh.CreateExtentAttr(Vt.Vec3fArray([Gf.Vec3f(*map(float, lo)), Gf.Vec3f(*map(float, hi))]))
    prim = mesh.GetPrim()
    UsdPhysics.CollisionAPI.Apply(prim)
    UsdPhysics.MeshCollisionAPI.Apply(prim).CreateApproximationAttr("none")
    vis = _preview_material(stage, prim_path + "/Looks/asphalt", colour)
    UsdShade.MaterialBindingAPI.Apply(prim).Bind(vis)
    phys = UsdShade.Material.Define(stage, prim_path + "/Looks/physics")
    pm = UsdPhysics.MaterialAPI.Apply(phys.GetPrim())
    pm.CreateStaticFrictionAttr(float(friction[0]))
    pm.CreateDynamicFrictionAttr(float(friction[1]))
    pm.CreateRestitutionAttr(0.0)
    UsdShade.MaterialBindingAPI(prim).Bind(phys, UsdShade.Tokens.weakerThanDescendants, "physics")
    # edge lines, 1 cm above the surface
    n = len(track.xy)
    idx = np.r_[np.arange(0, n, 4), 0]
    curves = UsdGeom.BasisCurves.Define(stage, prim_path + "/edges")
    pts = []
    for side in (-1.0, 1.0):
        o = side * (track.spec.width / 2 - 0.03)
        p = track.xy[idx] + o * track.nrm[idx]
        z = track.z_at(idx, o) + 0.01
        pts += [Gf.Vec3f(float(a), float(b), float(c)) for (a, b), c in zip(p, z)]
    curves.CreateTypeAttr("linear")
    curves.CreatePointsAttr(Vt.Vec3fArray(pts))
    curves.CreateCurveVertexCountsAttr(Vt.IntArray([len(idx), len(idx)]))
    curves.CreateWidthsAttr(Vt.FloatArray([0.04] * len(pts)))
    curves.SetWidthsInterpolation(UsdGeom.Tokens.vertex)
    UsdShade.MaterialBindingAPI.Apply(curves.GetPrim()).Bind(
        _preview_material(stage, prim_path + "/Looks/edge", edge_colour, 0.4, emissive=edge_colour))




def spawn_terrain(vertices: np.ndarray, faces: np.ndarray, uv: np.ndarray, prim_path: str = TRACK3D_PRIM + "/terrain",
                  texture: str = "", colour=(0.22, 0.30, 0.12), friction: tuple[float, float] = (0.8, 0.7)) -> None:
    """A terrain mesh (``terrain.Heightfield.carved_mesh``) as a static triangle-mesh collider, textured with
    ``texture`` (an albedo image tiled by ``uv``) or a flat ``colour``."""
    import omni.usd
    from pxr import Gf, Sdf, UsdGeom, UsdPhysics, UsdShade, Vt

    stage = omni.usd.get_context().get_stage()
    mesh = UsdGeom.Mesh.Define(stage, prim_path)
    mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(vertices.astype(np.float32)))
    mesh.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(faces), 3, np.int32)))
    mesh.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(faces.reshape(-1).astype(np.int32)))
    mesh.CreateSubdivisionSchemeAttr("none")
    lo, hi = vertices.min(0), vertices.max(0)
    mesh.CreateExtentAttr(Vt.Vec3fArray([Gf.Vec3f(*map(float, lo)), Gf.Vec3f(*map(float, hi))]))
    st = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex)
    st.Set(Vt.Vec2fArray.FromNumpy(uv.astype(np.float32)))
    prim = mesh.GetPrim()
    UsdPhysics.CollisionAPI.Apply(prim)
    UsdPhysics.MeshCollisionAPI.Apply(prim).CreateApproximationAttr("none")
    mpath = prim_path + "_looks/grass"
    mat = UsdShade.Material.Define(stage, mpath)
    sh = UsdShade.Shader.Define(stage, mpath + "/shader")
    sh.CreateIdAttr("UsdPreviewSurface")
    sh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.95)
    if texture:
        rd = UsdShade.Shader.Define(stage, mpath + "/st")
        rd.CreateIdAttr("UsdPrimvarReader_float2")
        rd.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
        tx = UsdShade.Shader.Define(stage, mpath + "/albedo")
        tx.CreateIdAttr("UsdUVTexture")
        tx.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(texture)
        tx.CreateInput("wrapS", Sdf.ValueTypeNames.Token).Set("repeat")
        tx.CreateInput("wrapT", Sdf.ValueTypeNames.Token).Set("repeat")
        tx.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("sRGB")
        tx.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(rd.ConnectableAPI(), "result")
        sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(tx.ConnectableAPI(), "rgb")
    else:
        sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*colour))
    mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface")
    UsdShade.MaterialBindingAPI.Apply(prim).Bind(mat)
    phys = UsdShade.Material.Define(stage, prim_path + "_looks/physics")
    pm = UsdPhysics.MaterialAPI.Apply(phys.GetPrim())
    pm.CreateStaticFrictionAttr(float(friction[0]))
    pm.CreateDynamicFrictionAttr(float(friction[1]))
    UsdShade.MaterialBindingAPI(prim).Bind(phys, UsdShade.Tokens.weakerThanDescendants, "physics")


__all__ = ["spawn_track3d", "spawn_terrain", "TRACK3D_PRIM"]
