"""Things on the track besides the simulated car: other cars moved from outside (visible to cameras, no physics) and
static obstacle boxes (visible, with a collider).

Call after ``RacingSim(...)`` and before ``sim.reset()``, like the duct track. Poses are those of the rear-axle centre on
the floor in the world (hall) frame.

    car = GhostCar("opp1", box_color=(0.72, 0.55, 0.35))
    car.set_pose(x, y, yaw)                      # every tick, from a model (e.g. the single-track model)
    spawn_box("box1", x, y, yaw)                 # a RoboRacer-style obstacle (up to 35 x 32 x 30 cm, cardboard)

A GhostCar is a stand-in built from boxes and cylinders with the car's main dimensions (chassis plate, wheels, bumper,
computer, lidar, detection box): cameras see something car-shaped where a car is; it is not the car's own mesh.
The lidars (ray casters on static meshes) do not see it.
"""
from __future__ import annotations

import math

CARDBOARD = (0.72, 0.55, 0.35)


def _stage():
    import isaaclab.sim as sim_utils

    return sim_utils.get_current_stage()


def _material(stage, path: str, color, roughness: float = 0.7):
    from pxr import Sdf, UsdShade

    mat = UsdShade.Material.Define(stage, path)
    sh = UsdShade.Shader.Define(stage, path + "/shader")
    sh.CreateIdAttr("UsdPreviewSurface")
    sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(tuple(float(c) for c in color))
    sh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(float(roughness))
    mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface")
    return mat


def _cube(stage, path: str, center, size, mat):
    from pxr import Gf, UsdGeom, UsdShade

    c = UsdGeom.Cube.Define(stage, path)
    c.CreateSizeAttr(1.0)
    c.AddTranslateOp().Set(Gf.Vec3d(*center))
    c.AddScaleOp().Set(Gf.Vec3f(*size))
    UsdShade.MaterialBindingAPI.Apply(c.GetPrim()).Bind(mat)
    return c


def _wheel(stage, path: str, center, radius: float, width: float, mat):
    from pxr import Gf, UsdGeom, UsdShade

    c = UsdGeom.Cylinder.Define(stage, path)
    c.CreateRadiusAttr(radius)
    c.CreateHeightAttr(width)
    c.CreateAxisAttr("Y")
    c.AddTranslateOp().Set(Gf.Vec3d(*center))
    UsdShade.MaterialBindingAPI.Apply(c.GetPrim()).Bind(mat)
    return c


class GhostCar:
    """A car-shaped visual moved from outside (no rigid body, no collider)."""

    WHEELBASE, TRACK, WHEEL_R = 0.344, 0.26, 0.0525

    def __init__(self, name: str, body_color=(0.08, 0.08, 0.09), box_color=CARDBOARD, detection_box: bool = True,
                 prim_root: str = "/World/Opponents"):
        from pxr import Gf, UsdGeom

        stage = _stage()
        UsdGeom.Xform.Define(stage, prim_root)
        self.path = f"{prim_root}/{name}"
        root = UsdGeom.Xform.Define(stage, self.path)
        self._t = root.AddTranslateOp()
        self._r = root.AddRotateZOp()
        self._Gf = Gf
        body = _material(stage, self.path + "/mat_body", body_color, 0.5)
        tire = _material(stage, self.path + "/mat_tire", (0.02, 0.02, 0.02), 0.9)
        light = _material(stage, self.path + "/mat_light", (0.85, 0.85, 0.85), 0.6)
        r = self.WHEEL_R
        _cube(stage, self.path + "/chassis", (0.17, 0.0, 0.065), (0.54, 0.20, 0.07), body)
        _cube(stage, self.path + "/bumper", (0.45, 0.0, 0.06), (0.05, 0.28, 0.05), body)
        _cube(stage, self.path + "/computer", (0.17, 0.0, 0.12), (0.115, 0.115, 0.04), light)
        _wheel(stage, self.path + "/lidar", (0.27, 0.0, 0.16), 0.03, 0.06, light).CreateAxisAttr("Z")
        for nm, x, y in (("rl", 0.0, 0.5 * self.TRACK), ("rr", 0.0, -0.5 * self.TRACK),
                         ("fl", self.WHEELBASE, 0.5 * self.TRACK), ("fr", self.WHEELBASE, -0.5 * self.TRACK)):
            _wheel(stage, f"{self.path}/wheel_{nm}", (x, y, r), r, 0.045, tire)
        if detection_box:
            # 12 x 12 x 20 cm on the chassis top over the rear axle (bottom 0.119 m above the floor, as on the simulated car)
            _cube(stage, self.path + "/detection_box", (0.0, 0.0, 0.219), (0.12, 0.12, 0.20), _material(stage, self.path + "/mat_box", box_color))
        self.set_pose(0.0, 0.0, 0.0)

    def set_pose(self, x: float, y: float, yaw: float) -> None:
        self._t.Set(self._Gf.Vec3d(float(x), float(y), 0.0))
        self._r.Set(math.degrees(float(yaw)))


def spawn_box(name: str, x: float, y: float, yaw: float = 0.0, size=(0.35, 0.32, 0.30), color=CARDBOARD,
              collision: bool = True, prim_root: str = "/World/Obstacles") -> str:
    """A static box standing on the floor (centre (x, y), ``size`` = length, width, height)."""
    from pxr import Gf, UsdGeom, UsdPhysics, UsdShade

    stage = _stage()
    UsdGeom.Xform.Define(stage, prim_root)
    path = f"{prim_root}/{name}"
    c = UsdGeom.Cube.Define(stage, path)
    c.CreateSizeAttr(1.0)
    c.AddTranslateOp().Set(Gf.Vec3d(float(x), float(y), 0.5 * float(size[2])))
    c.AddRotateZOp().Set(math.degrees(float(yaw)))
    c.AddScaleOp().Set(Gf.Vec3f(*(float(s) for s in size)))
    UsdShade.MaterialBindingAPI.Apply(c.GetPrim()).Bind(_material(stage, path + "_mat", color))
    if collision:
        UsdPhysics.CollisionAPI.Apply(c.GetPrim())
    return path


__all__ = ["GhostCar", "spawn_box", "CARDBOARD"]
