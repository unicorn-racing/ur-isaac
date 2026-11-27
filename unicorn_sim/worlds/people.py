"""People in a world: a rigged avatar (sim-assets tools/people/build_avatar.py) that walks a route or stands, seen by the
cameras (UsdSkel skinning) and by both lidars (capsules on its bones, RacingSim.add_occluder).

    from unicorn_sim.worlds.people import Pedestrian
    p = Pedestrian(rs, "<avatar>.usda", "walker", route=[(0.3, -1.0, 2.0), (0.3, 5.0, 2.0)], speed=1.2)   # before sim.reset()
    ...
    p.update(rs.time)     # every step (or every few), before reading the sensors

route: waypoints (x, y, pause_s) in the world frame. The person walks the polyline (loop: back to the first point), stops
``pause_s`` at each point and turns towards the next one there (``turn_rate``). One point = stands there (``heading``).
Gait: a procedural walk cycle (stride ``stride_m``, cadence = speed / stride): hip flexion +-24 deg, knee flexion up to
55 deg in swing, ankle, arm swing opposite to the legs, pelvis yaw +-4 deg with the chest turning back; the body is lowered so that the lowest
heel or toe touches the floor (this makes the bob);
standing = the rest pose with a slow sway. The ray casters of RacingSim read static meshes once (tracking a mesh needs a
physics body), so the avatar's mesh is not in them; instead its bones carry capsules (radii from the avatar's
customLayerData) that :meth:`occlude` intersects with each lidar ray. No physics: the car drives through a person.
"""
from __future__ import annotations

import json
import math

import numpy as np
import torch


def _ry(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def _rz(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def _rx(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


class Pedestrian:
    def __init__(self, rs, usd_path: str, name: str, route, speed: float = 1.2, stride_m: float | None = None,
                 heading: float = 0.0, turn_rate: float = math.radians(180.0), loop: bool = True,
                 prim_root: str = "/World/People"):
        import isaaclab.sim as sim_utils
        from pxr import Gf, Sdf, UsdGeom, UsdSkel

        self.rs, self.name, self.speed, self.loop = rs, name, float(speed), loop
        self.route = [(float(p[0]), float(p[1]), float(p[2]) if len(p) > 2 else 0.0) for p in route]
        self.turn_rate = turn_rate
        meta = Sdf.Layer.FindOrOpen(usd_path).customLayerData
        self.height = float(meta["height_m"])
        self.stride = stride_m or 0.8 * self.height          # two steps
        jd = json.loads(meta["joints"])
        self.order = list(jd)                                 # parents come before children
        self.parent = {k: v["parent"] for k, v in jd.items()}
        self.rest = {k: np.array(v["rest"], float) for k, v in jd.items()}
        self.bones = json.loads(meta["bones"])
        self.caps = list(json.loads(meta["capsules"]).values())   # [joint a, joint b, radius]
        jmap = json.loads(meta["joint_map"]) if "joint_map" in meta else None   # USD joint -> semantic joint
        self.arm_down = math.radians(float(meta.get("arm_down_deg", 0.0)))     # rig's arms up from hanging
        stage = sim_utils.get_current_stage()
        UsdGeom.Xform.Define(stage, prim_root)
        self.path = f"{prim_root}/{name}"
        root = UsdGeom.Xform.Define(stage, self.path)
        root.GetPrim().GetReferences().AddReference(usd_path)
        self._xf_t = root.AddTranslateOp()
        self._xf_r = root.AddRotateZOp()
        top = "/" + meta["skeleton"].split("/")[1]
        skel = UsdSkel.Skeleton(stage.GetPrimAtPath(self.path + meta["skeleton"][len(top):]))
        self.anim = UsdSkel.Animation(stage.GetPrimAtPath(self.path + meta["animation"][len(top):]))
        jt = list(skel.GetJointsAttr().Get())
        self.usd_names = [j.split("/")[-1] for j in jt]
        self.usd_parent = []
        for j in jt:
            par = j.rsplit("/", 1)[0] if "/" in j else None
            self.usd_parent.append(jt.index(par) if par else -1)
        self.bind = [np.array(Gf.Matrix4d(m)).T for m in skel.GetBindTransformsAttr().Get()]   # column convention
        # each USD joint moves with a semantic joint: its own (joint_map) or its nearest mapped ancestor's (fingers,
        # clavicles, extra spine joints); None = not moved (a root above the pelvis)
        self.usd_sem = []
        for i, nm in enumerate(self.usd_names):
            k = (jmap.get(nm) if jmap is not None else (nm if nm in self.rest else None))
            if k is None and self.usd_parent[i] >= 0:
                k = self.usd_sem[self.usd_parent[i]]
            self.usd_sem.append(k)
        self._Gf = Gf
        # state
        self.x, self.y = self.route[0][0], self.route[0][1]
        self.heading = heading if len(self.route) == 1 else math.atan2(self.route[1][1] - self.y, self.route[1][0] - self.x)
        self.seg, self.wait, self.phase, self.walking = 0, self.route[0][2], 0.0, False
        self.amp, self._pt = 0.0, None
        self._t = None
        self._caps_w = None
        rs.add_occluder(self.occlude)
        self.update(0.0)

    # --- motion along the route
    def _advance(self, dt: float) -> None:
        if len(self.route) < 2:
            self.walking = False
            return
        if self.wait > 0.0:
            self.wait -= dt
            self.walking = False
            return
        nxt = (self.seg + 1) % len(self.route)
        if nxt == 0 and not self.loop:
            self.walking = False
            return
        tx, ty, pause = self.route[nxt]
        want = math.atan2(ty - self.y, tx - self.x)
        dh = (want - self.heading + math.pi) % (2 * math.pi) - math.pi
        if abs(dh) > math.radians(20):                       # turn on the spot first
            self.heading += math.copysign(min(abs(dh), self.turn_rate * dt), dh)
            self.walking = False
            return
        self.heading += dh * min(1.0, 5.0 * dt)
        d = math.hypot(tx - self.x, ty - self.y)
        step = self.speed * dt
        self.walking = True
        if step >= d:
            self.x, self.y, self.seg, self.wait = tx, ty, nxt, pause
        else:
            self.x += step * math.cos(self.heading)
            self.y += step * math.sin(self.heading)
        self.phase = (self.phase + step / self.stride) % 1.0

    # --- pose: joint rotations (model frame: x forward, y left, z up) and forward kinematics
    def _pose(self, t: float):
        """Joint rotations for the gait phase. The gait amplitude ramps in and out over ~0.4 s (no snap between
        standing and walking). Walk: hip flexion +25 / -12 deg, knee flexes 12 deg in stance and ~60 in swing,
        ankle roll, pelvis twist 5 deg and side tilt 3 deg with a 2 cm sway over the stance foot, chest counter-turn,
        head kept looking ahead, a 3 deg forward lean, arms swinging opposite to the legs (18 deg forward, 10 back)
        with the elbow bending more on the forward swing. Standing: a slow weight sway and breathing."""
        th = 2 * math.pi * self.phase
        L = {k: np.eye(3) for k in self.order}
        down = {"l": _rx(-self.arm_down), "r": _rx(self.arm_down)}   # bring A-pose arms to hang
        dt = 0.0 if self._pt is None else max(0.0, t - self._pt)
        self._pt = t
        target = min(1.0, self.speed / 1.3) if self.walking else 0.0
        self.amp += (target - self.amp) * min(1.0, dt / 0.15)
        A = self.amp
        sway_y = 0.0
        for s, off, sg in (("l", 0.0, 1), ("r", math.pi, -1)):
            q = th + off
            sq = math.sin(q)
            hip = math.radians(18.5 * sq + 6.5) * A                                  # +25 forward, -12 back
            knee = math.radians(12 * max(0.0, math.sin(q + 0.6)) + 48 * max(0.0, math.cos(q + math.radians(35))) ** 3) * A
            ankle = math.radians(12) * A * math.sin(q - math.radians(40))
            L[f"{s}_hip"] = _ry(-hip)
            L[f"{s}_knee"] = _ry(knee)
            L[f"{s}_ankle"] = _ry(-ankle)
            swing = math.radians(14 * -sq + 4 * max(0.0, -sq)) * A                   # opposite to the leg
            L[f"{s}_shoulder"] = _ry(-swing) @ down[s] @ _rx(math.radians(3 * sg))
            L[f"{s}_elbow"] = _ry(-math.radians(12 + 22 * A * max(0.0, -sq)))
        breath = math.sin(2 * math.pi * 0.25 * t)
        L["pelvis"] = _rz(math.radians(5) * A * math.sin(th)) @ _rx(math.radians(3) * A * math.cos(th)
                                                                      + (1 - A) * math.radians(1.2) * math.sin(0.5 * t))
        L["spine"] = _ry(math.radians(3) * A)
        L["chest"] = _rz(-math.radians(7) * A * math.sin(th)) @ _rx(math.radians(0.6) * breath * (1 - A))
        L["neck"] = _rz(math.radians(2) * A * math.sin(th))
        sway_y = 0.02 * A * math.cos(th)
        bob = 0.0
        R, p = {}, {}
        for k in self.order:
            par = self.parent[k]
            if par is None:
                R[k], p[k] = L[k], self.rest[k] + np.array([0.0, sway_y, bob])
            else:
                R[k] = R[par] @ L[k]
                p[k] = p[par] + R[par] @ (self.rest[k] - self.rest[par])
        # the lowest heel or toe stays on the floor (the pelvis drops when the legs bend): no floating, natural bob
        feet = [k for k in ("l_heel", "l_toe", "r_heel", "r_toe") if k in p]
        if feet:
            dz = min(p[k][2] for k in feet) - min(self.rest[k][2] for k in feet)
            for k in p:
                p[k] = p[k] - np.array([0.0, 0.0, dz])
        return R, p

    def update(self, t: float) -> None:
        dt = 0.0 if self._t is None else max(0.0, t - self._t)
        self._t = t
        self._advance(dt)
        R, p = self._pose(t)
        Gf = self._Gf
        A = []
        for i, k in enumerate(self.usd_sem):
            G = np.eye(4)
            if k is not None:
                G[:3, :3] = R[k]; G[:3, 3] = p[k] - R[k] @ self.rest[k]
            A.append(G @ self.bind[i])
        rots, trs = [], []
        for i, Ai in enumerate(A):
            par = self.usd_parent[i]
            loc = Ai if par < 0 else np.linalg.solve(A[par], Ai)
            m = Gf.Matrix4d(*loc.T.flatten().tolist())
            q = m.ExtractRotationQuat()
            rots.append(Gf.Quatf(q.GetReal(), Gf.Vec3f(q.GetImaginary())))
            trs.append(Gf.Vec3f(*loc[:3, 3].tolist()))
        self.anim.GetRotationsAttr().Set(rots)
        self.anim.GetTranslationsAttr().Set(trs)
        self._xf_t.Set(Gf.Vec3d(self.x, self.y, 0.0))
        self._xf_r.Set(math.degrees(self.heading))
        Rw = _rz(self.heading)
        tw = np.array([self.x, self.y, 0.0])
        caps = [(Rw @ p[a] + tw, Rw @ p[b] + tw, r) for a, b, r in self.caps]
        dev = self.rs.device
        self._caps_w = (torch.tensor(np.array([c[0] for c in caps]), dtype=torch.float32, device=dev),
                        torch.tensor(np.array([c[1] for c in caps]), dtype=torch.float32, device=dev),
                        torch.tensor([c[2] for c in caps], dtype=torch.float32, device=dev))

    # --- lidar: ray vs capsules (Inigo Quilez's capsule intersection), nearest positive distance per ray
    def occlude(self, o: torch.Tensor, d: torch.Tensor) -> torch.Tensor:
        a, b, r = self._caps_w
        o, d = o.unsqueeze(1), d.unsqueeze(1)                 # (N, 1, 3)
        ba = (b - a).unsqueeze(0)                             # (1, C, 3)
        oa = o - a.unsqueeze(0)
        baba = (ba * ba).sum(-1); bard = (ba * d).sum(-1); baoa = (ba * oa).sum(-1)
        rdoa = (d * oa).sum(-1); oaoa = (oa * oa).sum(-1)
        r2 = (r * r).unsqueeze(0)
        A = baba - bard * bard
        B = baba * rdoa - baoa * bard
        Cc = baba * oaoa - baoa * baoa - r2 * baba
        h = B * B - A * Cc
        inf = torch.full_like(h, float("inf"))
        t_side = torch.where(h >= 0, (-B - torch.sqrt(h.clamp_min(0))) / A.clamp_min(1e-12), inf)
        y = baoa + t_side * bard
        side_ok = (h >= 0) & (y > 0) & (y < baba) & (t_side > 0)
        oc = torch.where((y <= 0).unsqueeze(-1), oa, o - b.unsqueeze(0))
        b2 = (d * oc).sum(-1); c2 = (oc * oc).sum(-1) - r2
        h2 = b2 * b2 - c2
        t_cap = torch.where(h2 > 0, -b2 - torch.sqrt(h2.clamp_min(0)), inf)
        t_cap = torch.where(t_cap > 0, t_cap, inf)
        t = torch.where(side_ok, t_side, t_cap)
        return t.min(dim=1).values
