"""Spawn a :class:`~unicorn_sim.worlds.track3d.geometry.Track3D` into the running Isaac stage: one static triangle mesh
(top surface and side skirts) with a collider and a physics material, and two thin edge lines.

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


__all__ = ["spawn_track3d", "TRACK3D_PRIM"]
