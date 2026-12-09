"""A chase camera for RTX frames of a RacingSim car (used by replay_viz.py and render_still.py).

The articulated car does not show in RTX camera images, so a physics-free copy of its USD (/World/CarVis) is drawn
instead and moved onto the simulated links before every frame. Create the ChaseCam before ``sim.reset()``: an Isaac Lab
Camera made after the reset has no render product, and a bare replicator render product made then gives empty frames.

    cc = ChaseCam(rs, W, H)                  # before sim.reset()
    ...
    img = cc.render(sim, eye, target)        # HxWx3 uint8; eye/target in the world frame
"""
from __future__ import annotations

import numpy as np
import torch


def _torch(x):
    return x.torch if hasattr(x, "torch") else torch.as_tensor(x)


class ChaseCam:
    def __init__(self, rs, width: int, height: int, focal_length: float = 12.0, prim_path: str = "/World/ChaseCam",
                 renders_per_frame: int = 2, hide_car_between: bool = False):
        """hide_car_between: show the drawn car only while a chase frame renders (keeps it out of other cameras)."""
        import isaaclab.sim as sim_utils
        from isaaclab.sensors import Camera, CameraCfg
        from pxr import Usd, UsdGeom, UsdPhysics

        self.rs = rs
        self.renders_per_frame = renders_per_frame
        stage = sim_utils.get_current_stage()
        vis = stage.DefinePrim("/World/CarVis", "Xform")
        vis.GetReferences().AddReference(rs.car.USD_PATH)
        for p in list(Usd.PrimRange(vis)):
            if p.IsInstanceable():
                p.SetInstanceable(False)
        for p in list(Usd.PrimRange(vis)):
            if p.IsA(UsdPhysics.Joint):
                p.SetActive(False)
                continue
            for api in (UsdPhysics.ArticulationRootAPI, UsdPhysics.RigidBodyAPI, UsdPhysics.CollisionAPI, UsdPhysics.MassAPI):
                if p.HasAPI(api):
                    p.RemoveAPI(api)
            if p.HasAttribute("physics:collisionEnabled"):
                p.GetAttribute("physics:collisionEnabled").Set(False)
        self.vis = UsdGeom.Imageable(vis)
        self.hide_car_between = hide_car_between
        if hide_car_between:
            self.vis.MakeInvisible()
        self.vis_links = {p.GetName(): UsdGeom.Xformable(p) for p in vis.GetChildren() if p.IsA(UsdGeom.Xformable)}
        self.cam = Camera(CameraCfg(prim_path=prim_path, update_period=0.0, height=height, width=width, data_types=["rgb"],
                                    spawn=sim_utils.PinholeCameraCfg(focal_length=focal_length, horizontal_aperture=20.955,
                                                                     clipping_range=(0.05, 100.0))))

    def sync_car(self) -> None:
        """Put the drawn car copy onto the simulated links."""
        from pxr import Gf, UsdGeom

        rs = self.rs
        bp = _torch(rs.robot.data.body_link_pose_w)[0].cpu().numpy().astype(np.float64)
        for bi, bn in enumerate(rs.robot.body_names):
            xf = self.vis_links.get(bn)
            if xf is None:
                continue
            qx, qy, qz, qw = bp[bi, 3:7]
            M = Gf.Matrix4d().SetRotate(Gf.Quatd(float(qw), float(qx), float(qy), float(qz)))
            M.SetTranslateOnly(Gf.Vec3d(*map(float, bp[bi, :3])))
            if not xf.GetOrderedXformOps() or xf.GetOrderedXformOps()[0].GetOpType() != UsdGeom.XformOp.TypeTransform:
                xf.ClearXformOpOrder()
                xf.AddTransformOp()
            xf.GetOrderedXformOps()[0].Set(M)

    def render(self, sim, eye, target) -> np.ndarray:
        rs = self.rs
        self.sync_car()
        if self.hide_car_between:
            self.vis.MakeVisible()
        self.cam.set_world_poses_from_view(torch.tensor([list(eye)], device=rs.device, dtype=torch.float32),
                                           torch.tensor([list(target)], device=rs.device, dtype=torch.float32))
        for _ in range(self.renders_per_frame):
            sim.render()
        self.cam.update(rs.dt, force_recompute=True)
        img = _torch(self.cam.data.output["rgb"])[0, ..., :3].cpu().numpy()
        if self.hide_car_between:
            self.vis.MakeInvisible()
        return img.astype(np.uint8)
