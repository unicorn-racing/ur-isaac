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


# ----------------------------------------------------------------------------------------------- motion-capture people
LIB = "https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/6.2/Isaac/People"
# NVIDIA biped clip joint -> destination joint, per destination skeleton kind
_RL = {"Pelvis": "Hip", "Spine1": "Waist", "Spine2": "Spine01", "Chest": "Spine02", "Neck1": "NeckTwist01",
       "Neck2": "NeckTwist02", "Head": "Head"}
_OURS = {"Pelvis": "pelvis", "Spine1": "spine", "Chest": "chest", "Neck1": "neck", "Head": "head"}
for _s, _o in (("L", "l"), ("R", "r")):
    _RL.update({f"{_s}_UpLeg": f"{_s}_Thigh", f"{_s}_LoLeg": f"{_s}_Calf", f"{_s}_Ankle": f"{_s}_Foot",
                f"{_s}_Ball": f"{_s}_ToeBase", f"{_s}_Clavicle": f"{_s}_Clavicle", f"{_s}_UpArm": f"{_s}_Upperarm",
                f"{_s}_LoArm": f"{_s}_Forearm", f"{_s}_Wrist": f"{_s}_Hand"})
    for _f, _g in (("Thumb", "Thumb"), ("Index", "Index"), ("Middle", "Mid"), ("Ring", "Ring"), ("Pinky", "Pinky")):
        for _k in (1, 2, 3):
            _RL[f"{_s}_{_f}Finger{_k}"] = f"{_s}_{_g}{_k}"
    _OURS.update({f"{_s}_UpLeg": f"{_o}_hip", f"{_s}_LoLeg": f"{_o}_knee", f"{_s}_Ankle": f"{_o}_ankle",
                  f"{_s}_UpArm": f"{_o}_shoulder", f"{_s}_LoArm": f"{_o}_elbow", f"{_s}_Wrist": f"{_o}_wrist"})
KINDS = {  # mapping, (left arm, right arm, head, pelvis, left ankle) of the destination, lidar capsules (a, b, radius)
    "reallusion": (_RL, ("L_Upperarm", "R_Upperarm", "Head", "Hip", "L_Foot"),
                   [("Hip", "Spine02", 0.17), ("Spine02", "NeckTwist01", 0.16), ("NeckTwist01", "Head", 0.07)]
                   + [(f"{s}_{a}", f"{s}_{b}", r) for s in ("L", "R") for a, b, r in
                      (("Thigh", "Calf", 0.09), ("Calf", "Foot", 0.065), ("Foot", "ToeBase", 0.05),
                       ("Upperarm", "Forearm", 0.06), ("Forearm", "Hand", 0.05))]),
    "ours": (_OURS, ("l_shoulder", "r_shoulder", "head", "pelvis", "l_ankle"),
             [("pelvis", "chest", 0.17), ("chest", "neck", 0.17), ("neck", "head", 0.08)]
             + [(f"{s}_{a}", f"{s}_{b}", r) for s in ("l", "r") for a, b, r in
                (("hip", "knee", 0.095), ("knee", "ankle", 0.065), ("shoulder", "elbow", 0.065), ("elbow", "wrist", 0.055))]),
}
_CLIPS: dict = {}


def _m_col(M):
    from pxr import Gf
    return np.array(Gf.Matrix4d(M)).T


def _parents(joints):
    idx = {j: i for i, j in enumerate(joints)}
    return [idx.get(j.rsplit("/", 1)[0], -1) if "/" in j else -1 for j in joints]


def _globals(local, par):
    G = [None] * len(local)
    for i, M in enumerate(local):
        G[i] = M if par[i] < 0 else G[par[i]] @ M
    return G


def load_clip(name: str):
    """NVIDIA clip (Isaac/People/Animations/<name>.skelanim.usd) -> (joints, per-frame local 4x4, fps), cached, plus
    the biped's rest pose (biped_demo) for these joints."""
    if name in _CLIPS:
        return _CLIPS[name]
    from pxr import Usd, UsdSkel
    st = Usd.Stage.Open(f"{LIB}/Animations/{name}.skelanim.usd")
    a = next(UsdSkel.Animation(p) for p in st.Traverse() if p.IsA(UsdSkel.Animation))
    joints = list(a.GetJointsAttr().Get())
    ts = sorted(set(a.GetRotationsAttr().GetTimeSamples())) or [0.0]
    frames = []
    for t in ts:
        R, T, S = a.GetRotationsAttr().Get(t), a.GetTranslationsAttr().Get(t), a.GetScalesAttr().Get(t)
        frames.append([_m_col(UsdSkel.MakeTransform(T[q], R[q], S[q])) for q in range(len(joints))])
    if "_biped_rest" not in _CLIPS:
        bst = Usd.Stage.Open(f"{LIB}/Characters/biped_demo/biped_demo_meters.usd")
        bsk = next(UsdSkel.Skeleton(p) for p in bst.Traverse() if p.IsA(UsdSkel.Skeleton))
        _CLIPS["_biped_rest"] = {j.split("/")[-1]: _m_col(M) for j, M in zip(bsk.GetJointsAttr().Get(), bsk.GetRestTransformsAttr().Get())}
    rest = [_CLIPS["_biped_rest"][j.split("/")[-1]] for j in joints]
    _CLIPS[name] = (joints, frames, st.GetTimeCodesPerSecond() or 30.0, rest)
    return _CLIPS[name]


def retarget(clip, dst_joints, dst_rest_local, kind):
    """World-rotation retarget of an NVIDIA biped clip onto a destination skeleton. Both rests are taken as the same
    pose up to the arms: the destination's upper-arm chain is first lifted to the biped's T pose (an A-pose avatar's
    arms then hang as the clip's do). Returns per frame: local rotations (3x3) and translations of the destination
    joints, their global positions (skeleton space), and the destination's forward axis."""
    src_joints, frames, _fps, src_rest = clip
    mapping, (la, ra, hd, pv, an) = KINDS[kind][0], KINDS[kind][1]
    sp, dp = _parents(src_joints), _parents(dst_joints)
    sname = {j.split("/")[-1]: i for i, j in enumerate(src_joints)}
    dname = {j.split("/")[-1]: i for i, j in enumerate(dst_joints)}
    Gs0 = _globals(src_rest, sp); Gd0 = _globals(dst_rest_local, dp)

    def frame(G, names, l_, r_, h_, p_):
        left = G[names[l_]][:3, 3] - G[names[r_]][:3, 3]; up = G[names[h_]][:3, 3] - G[names[p_]][:3, 3]
        left = left / np.linalg.norm(left); up = up - left * (up @ left); up = up / np.linalg.norm(up)
        return np.stack([np.cross(left, up), left, up], 1)
    Fs = frame(Gs0, sname, "L_UpArm", "R_UpArm", "Head", "Pelvis")
    Fd = frame(Gd0, dname, la, ra, hd, pv)
    C = Fd @ Fs.T
    # rest-pose normalisation: each limb segment of the destination (upper arm, forearm, thigh, shin) is turned to the
    # direction of the biped's rest segment (minimal rotation), so an A-pose avatar with bent elbows takes the clip as
    # a T-pose character would (identity for NVIDIA's own T-pose characters)
    Gd0r = [g[:3, :3].copy() for g in Gd0]
    inv_map = {v: k for k, v in mapping.items()}
    for side in ("L", "R"):
        for a_, b_ in (("UpArm", "LoArm"), ("LoArm", "Wrist"), ("UpLeg", "LoLeg"), ("LoLeg", "Ankle")):
            sa, sb = f"{side}_{a_}", f"{side}_{b_}"
            da, db = mapping.get(sa), mapping.get(sb)
            if da not in dname or db not in dname:
                continue
            v_d = Gd0[dname[db]][:3, 3] - Gd0[dname[da]][:3, 3]
            v_s = C @ (Gs0[sname[sb]][:3, 3] - Gs0[sname[sa]][:3, 3])
            v_d, v_s = v_d / np.linalg.norm(v_d), v_s / np.linalg.norm(v_s)
            ax = np.cross(v_d, v_s); s_ = np.linalg.norm(ax); c_ = float(v_d @ v_s)
            if s_ < 1e-6:
                continue
            ax /= s_; K = np.array([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]], [-ax[1], ax[0], 0]])
            Gd0r[dname[da]] = (np.eye(3) + s_ * K + (1 - c_) * K @ K) @ Gd0[dname[da]][:3, :3]
    hs = np.linalg.norm(Gs0[sname["Head"]][:3, 3] - Gs0[sname["L_Ankle"]][:3, 3])
    hh = np.linalg.norm(Gd0[dname[hd]][:3, 3] - Gd0[dname[an]][:3, 3])
    scale = hh / max(hs, 1e-9)
    out = []
    for loc in frames:
        Gs = _globals(loc, sp)
        Rg, Rl, Tl, P = [None] * len(dst_joints), [], [], [None] * len(dst_joints)
        for i, j in enumerate(dst_joints):
            nm = j.split("/")[-1]
            src = inv_map.get(nm)
            if src is not None and src in sname:
                k = sname[src]
                # skinning = (clip's world delta) x (lift of the A-pose arm to the T pose): Rg = C d C^T lift Gd0
                Rg[i] = (C @ (Gs[k][:3, :3] @ Gs0[k][:3, :3].T) @ C.T) @ Gd0r[i]
            else:
                Rg[i] = (Rg[dp[i]] @ dst_rest_local[i][:3, :3]) if dp[i] >= 0 else Gd0[i][:3, :3]
            Rl.append(Rg[i] if dp[i] < 0 else Rg[dp[i]].T @ Rg[i])
            t = dst_rest_local[i][:3, 3].copy()
            if src == "Pelvis":                                   # the clip's hip bob (vertical), scaled
                k = sname["Pelvis"]
                dz = (C @ (Gs[k][:3, 3] - Gs0[k][:3, 3]))[2] * scale
                par = Gd0[dp[i]][:3, :3] if dp[i] >= 0 else np.eye(3)
                t = t + par.T @ np.array([0.0, 0.0, dz])
            Tl.append(t)
            P[i] = t if dp[i] < 0 else P[dp[i]] + Rg[dp[i]] @ t
        out.append((Rl, Tl, {dst_joints[i].split("/")[-1]: P[i] for i in range(len(P))}))
    return out, Fd


class MocapPerson(Pedestrian):
    """A person driven by NVIDIA's motion-capture clips (walk in place while moving along the route, idle when standing
    or turning, 0.3 s cross-fade). ``usd``: one of NVIDIA's characters (``kind="reallusion"``, e.g.
    ``f"{LIB}/Characters/F_Business_02/F_Business_02.usd"``) or one of ours (``kind="ours"``, rig_scan_avatar.py /
    build_avatar.py). Same route logic and lidar capsules as :class:`Pedestrian`."""

    def __init__(self, rs, usd_path: str, name: str, route, kind: str = "reallusion", speed: float = 1.25,
                 heading: float = 0.0, turn_rate: float = math.radians(150.0), loop: bool = True,
                 walk_clip: str = "stand_walk_loop_in_place", idle_clip: str = "stand_idle_loop",
                 prim_root: str = "/World/People"):
        import isaaclab.sim as sim_utils
        from pxr import Gf, Usd, UsdGeom, UsdSkel

        self.rs, self.name, self.speed, self.loop, self.turn_rate = rs, name, float(speed), loop, turn_rate
        self.route = [(float(p[0]), float(p[1]), float(p[2]) if len(p) > 2 else 0.0) for p in route]
        st = sim_utils.get_current_stage()
        UsdGeom.Xform.Define(st, prim_root)
        root = UsdGeom.Xform.Define(st, f"{prim_root}/{name}")
        self._xf_t, self._xf_r = root.AddTranslateOp(), root.AddRotateZOp()
        ch = UsdGeom.Xform.Define(st, f"{prim_root}/{name}/char")
        ch.GetPrim().GetReferences().AddReference(usd_path)
        skel = next(UsdSkel.Skeleton(p) for p in Usd.PrimRange(ch.GetPrim()) if p.IsA(UsdSkel.Skeleton))
        dj = list(skel.GetJointsAttr().Get())
        drest = [_m_col(M) for M in skel.GetRestTransformsAttr().Get()]
        self.clips = {}
        for key, cn in (("walk", walk_clip), ("idle", idle_clip)):
            clip = load_clip(cn)
            seq, Fd = retarget(clip, dj, drest, kind)
            self.clips[key] = (seq, len(seq) / clip[2])           # frames, duration [s]
        self.anim = UsdSkel.Animation.Define(st, f"{prim_root}/{name}/anim")
        self.anim.CreateJointsAttr(dj)
        self.anim.CreateScalesAttr([Gf.Vec3h(1, 1, 1)] * len(dj))
        UsdSkel.BindingAPI.Apply(skel.GetPrim()).CreateAnimationSourceRel().SetTargets([self.anim.GetPath()])
        M = np.array(UsdGeom.XformCache().ComputeRelativeTransform(skel.GetPrim(), root.GetPrim())[0]).T
        self._skel_R, self._skel_t = M[:3, :3], M[:3, 3]
        f3 = self._skel_R @ Fd[:, 0]
        self._yaw0 = math.atan2(f3[1], f3[0])
        self.caps = [c for c in KINDS[kind][2]]
        self._Gf = Gf
        self.x, self.y = self.route[0][0], self.route[0][1]
        self.heading = heading if len(self.route) == 1 else math.atan2(self.route[1][1] - self.y, self.route[1][0] - self.x)
        self.seg, self.wait, self.phase, self.walking = 0, self.route[0][2], 0.0, False
        self.stride = 1.0
        self._t, self._tw, self._ti, self._blend = None, 0.0, 0.0, 0.0
        rs.add_occluder(self.occlude)
        self.update(0.0)

    def _sample(self, key, t):
        seq, dur = self.clips[key]
        return seq[int((t % dur) / dur * (len(seq) - 1))]

    def update(self, t: float) -> None:
        dt = 0.0 if self._t is None else max(0.0, t - self._t)
        self._t = t
        self._advance(dt)
        self._blend += (1.0 if self.walking else -1.0) * dt / 0.3
        self._blend = min(1.0, max(0.0, self._blend))
        self._tw += dt * (self.speed / 1.25 if self.walking else 1.0)
        self._ti += dt
        w = self._sample("walk", self._tw); i_ = self._sample("idle", self._ti)
        b = self._blend
        Gf = self._Gf
        rots, trs = [], []
        for Rw_, Ri_, tw_, ti_ in zip(w[0], i_[0], w[1], i_[1]):
            qw = Gf.Matrix4d(Gf.Matrix3d(*Rw_.T.flatten().tolist()), Gf.Vec3d(0, 0, 0)).ExtractRotationQuat()
            qi = Gf.Matrix4d(Gf.Matrix3d(*Ri_.T.flatten().tolist()), Gf.Vec3d(0, 0, 0)).ExtractRotationQuat()
            q = Gf.Slerp(b, qi, qw)
            rots.append(Gf.Quatf(q.GetReal(), Gf.Vec3f(q.GetImaginary())))
            trs.append(Gf.Vec3f(*map(float, b * tw_ + (1 - b) * ti_)))
        self.anim.GetRotationsAttr().Set(rots)
        self.anim.GetTranslationsAttr().Set(trs)
        self._xf_t.Set(Gf.Vec3d(self.x, self.y, 0.0))
        yaw = self.heading - self._yaw0
        self._xf_r.Set(math.degrees(yaw))
        Rw = _rz(yaw); tw = np.array([self.x, self.y, 0.0])
        Pw, Pi = w[2], i_[2]
        P = {k: b * Pw[k] + (1 - b) * Pi[k] for k in Pw}
        caps = [(Rw @ (self._skel_R @ P[a] + self._skel_t) + tw, Rw @ (self._skel_R @ P[c] + self._skel_t) + tw, r)
                for a, c, r in self.caps if a in P and c in P]
        dev = self.rs.device
        self._caps_w = (torch.tensor(np.array([c[0] for c in caps]), dtype=torch.float32, device=dev),
                        torch.tensor(np.array([c[1] for c in caps]), dtype=torch.float32, device=dev),
                        torch.tensor([c[2] for c in caps], dtype=torch.float32, device=dev))
