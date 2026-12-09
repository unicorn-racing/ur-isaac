"""NVIDIA's own people (Isaac 6.2 asset library: Isaac/People/Characters + Isaac/People/Animations) walking in a world,
for comparison with our avatars. A fixed RTX camera, frames + GIF.

    OMNI_KIT_ACCEPT_EULA=YES PYTHONPATH=$PWD python scripts/check_isaac_people.py --out <dir> \
        [--chars male_adult_construction_05_new,F_Business_02] [--anim stand_walk_loop_in_place] [--seconds 8] [--inspect]

Each character walks a straight line back and forth (--routes "x0,y0,x1,y1;..."). The animation is NVIDIA's motion
capture clip (in place); its samples are copied into a SkelAnimation of our own every frame (time = distance / speed,
looped), the root is moved along the route by us. No behaviour scripts (IRA) needed. --inspect prints the structure.
"""
from __future__ import annotations

import argparse
import math
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from isaaclab.app import add_launcher_args, launch_simulation  # noqa: E402

LIB = "https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/6.2/Isaac/People"
parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--out", required=True)
parser.add_argument("--world", default="room_i104")
parser.add_argument("--chars", default="male_adult_construction_05_new,F_Business_02")
parser.add_argument("--routes", default="3.8,-0.5,3.8,3.0;2.6,3.0,2.6,-0.5")
parser.add_argument("--anim", default="stand_walk_loop_in_place")
parser.add_argument("--speed", type=float, default=1.25)
parser.add_argument("--seconds", type=float, default=8.0)
parser.add_argument("--eye", default="3.2,5.4,1.55")
parser.add_argument("--target", default="3.2,1.2,1.0")
parser.add_argument("--size", default="960x540")
parser.add_argument("--inspect", action="store_true")
add_launcher_args(parser)
args = parser.parse_args()
args.enable_cameras = True


# NVIDIA biped clip joints -> Reallusion character joints (the 6.2 characters use the Reallusion skeleton)
BIPED_TO_RL = {"Pelvis": "Hip", "Spine1": "Waist", "Spine2": "Spine01", "Chest": "Spine02", "Neck1": "NeckTwist01",
               "Neck2": "NeckTwist02", "Head": "Head"}
for _s in ("L", "R"):
    BIPED_TO_RL.update({f"{_s}_UpLeg": f"{_s}_Thigh", f"{_s}_LoLeg": f"{_s}_Calf", f"{_s}_Ankle": f"{_s}_Foot",
                        f"{_s}_Ball": f"{_s}_ToeBase", f"{_s}_Clavicle": f"{_s}_Clavicle", f"{_s}_UpArm": f"{_s}_Upperarm",
                        f"{_s}_LoArm": f"{_s}_Forearm", f"{_s}_Wrist": f"{_s}_Hand"})
    for _f, _g in (("Thumb", "Thumb"), ("Index", "Index"), ("Middle", "Mid"), ("Ring", "Ring"), ("Pinky", "Pinky")):
        for _k in (1, 2, 3):
            BIPED_TO_RL[f"{_s}_{_f}Finger{_k}"] = f"{_s}_{_g}{_k}"


def retarget(src_joints, src_rest_local, src_frames_local, dst_joints, dst_rest_local):
    """World-rotation retarget between two skeletons in the same rest pose (both T pose).
    *_local: lists of 4x4 numpy matrices in column convention (p' = M p), per joint (frames: per frame per joint).
    Returns per frame (rotations as 3x3, translations) of the destination joints' local transforms."""
    import numpy as np

    def parents(joints):
        idx = {j: i for i, j in enumerate(joints)}
        return [idx.get(j.rsplit("/", 1)[0], -1) if "/" in j else -1 for j in joints]

    def globals_(local, par):
        G = [None] * len(local)
        for i, M in enumerate(local):
            G[i] = M if par[i] < 0 else G[par[i]] @ M
        return G
    sp, dp = parents(src_joints), parents(dst_joints)
    sname = {j.split("/")[-1]: i for i, j in enumerate(src_joints)}
    dname = {j.split("/")[-1]: i for i, j in enumerate(dst_joints)}
    Gs0 = globals_(src_rest_local, sp); Gd0 = globals_(dst_rest_local, dp)

    def frame(G, names, l_arm, r_arm, head, pelvis):
        left = G[names[l_arm]][:3, 3] - G[names[r_arm]][:3, 3]; up = G[names[head]][:3, 3] - G[names[pelvis]][:3, 3]
        left /= np.linalg.norm(left); up -= left * (up @ left); up /= np.linalg.norm(up)
        fwd = np.cross(left, up)
        return np.stack([fwd, left, up], 1)                       # columns: forward, left, up
    Fs = frame(Gs0, sname, "L_UpArm", "R_UpArm", "Head", "Pelvis")
    Fd = frame(Gd0, dname, "L_Upperarm", "R_Upperarm", "Head", "Hip")
    C = Fd @ Fs.T                                                  # source world -> destination world
    hs = Gs0[sname["Head"]][:3, 3] - Gs0[sname["L_Ankle"]][:3, 3]
    hd = Gd0[dname["Head"]][:3, 3] - Gd0[dname["L_Foot"]][:3, 3]
    scale = float(np.linalg.norm(hd) / max(np.linalg.norm(hs), 1e-9))
    out = []
    for loc in src_frames_local:
        Gs = globals_(loc, sp)
        Rg = [None] * len(dst_joints); Tl = []
        Rl = []
        for i, j in enumerate(dst_joints):
            nm = j.split("/")[-1]
            src = next((b for b, r in BIPED_TO_RL.items() if r == nm), None)
            if src is not None and src in sname:
                k = sname[src]
                d = Gs[k][:3, :3] @ Gs0[k][:3, :3].T               # world delta of the source joint
                Rg[i] = (C @ d @ C.T) @ Gd0[i][:3, :3]
            else:
                Rg[i] = (Rg[dp[i]] @ dst_rest_local[i][:3, :3]) if dp[i] >= 0 else Gd0[i][:3, :3]
            Rl.append(Rg[i] if dp[i] < 0 else Rg[dp[i]].T @ Rg[i])
            t = dst_rest_local[i][:3, 3].copy()
            if nm == "Hip" and "Pelvis" in sname:                    # hip bob from the clip (vertical only, scaled)
                k = sname["Pelvis"]
                dz = (C @ (Gs[k][:3, 3] - Gs0[k][:3, 3]))[2] * scale
                par = Gd0[dp[i]][:3, :3] if dp[i] >= 0 else np.eye(3)
                t = t + par.T @ np.array([0.0, 0.0, dz])
            Tl.append(t)
        out.append((Rl, Tl))
    return out, Fd


def main() -> None:
    import isaaclab.sim as sim_utils
    import numpy as np
    import torch
    from PIL import Image

    W, H = (int(v) for v in args.size.split("x"))
    os.makedirs(os.path.join(args.out, "frames"), exist_ok=True)
    sim_cfg = sim_utils.SimulationCfg(dt=0.005, device=args.device or "cuda:0")
    with launch_simulation(sim_cfg, args):
        sim = sim_utils.SimulationContext(sim_cfg)
        from isaaclab.sensors import Camera, CameraCfg
        from pxr import Gf, Usd, UsdGeom, UsdSkel

        from unicorn_sim.sim.racing_sim import RacingSim, RacingSimCfg
        from unicorn_sim.worlds.hall.hall_world import set_exposure, spawn_hall
        from unicorn_sim.worlds.hall.ros2_options import WORLD_EXPOSURE, WORLDS

        rs = RacingSim(RacingSimCfg(map_yaml="", start_pose=(1.6, 1.2, 0.0), sensors=("scan",),
                                    raycast_extra_targets=("/World/Hall/visual",)), sim)
        spawn_hall(WORLDS[args.world], prim_path="/World/Hall", disable_ground=False)
        floor = sim_utils.get_current_stage().GetPrimAtPath("/World/Hall/collision/floor_col")
        if floor.IsValid():
            floor.SetActive(False)
        set_exposure(WORLD_EXPOSURE.get(args.world, 0.0))
        st = sim_utils.get_current_stage()
        # the clip
        src = st.DefinePrim("/World/PeopleAnims/src", "SkelAnimation")
        src.GetReferences().AddReference(f"{LIB}/Animations/{args.anim}.skelanim.usd")
        srcA = UsdSkel.Animation(src)
        tcs = sorted(set(srcA.GetRotationsAttr().GetTimeSamples()))
        tps = st.GetTimeCodesPerSecond() if not src.GetStage() else 30.0
        lay = Usd.Stage.Open(f"{LIB}/Animations/{args.anim}.skelanim.usd")
        tps = lay.GetTimeCodesPerSecond() or 30.0
        clip_s = (tcs[-1] - tcs[0]) / tps if len(tcs) > 1 else 1.0
        R_s = [srcA.GetRotationsAttr().Get(t) for t in tcs]
        T_s = [srcA.GetTranslationsAttr().Get(t) for t in tcs]
        S_s = [srcA.GetScalesAttr().Get(t) for t in tcs]
        bst = Usd.Stage.Open(f"{LIB}/Characters/biped_demo/biped_demo_meters.usd")
        bsk = next(UsdSkel.Skeleton(p) for p in bst.Traverse() if p.IsA(UsdSkel.Skeleton))
        import numpy as _np
        bj = list(bsk.GetJointsAttr().Get())
        _rest = {j.split("/")[-1]: _np.array(Gf.Matrix4d(M)).T for j, M in zip(bj, bsk.GetRestTransformsAttr().Get())}
        SREST = [_rest[j.split("/")[-1]] for j in srcA.GetJointsAttr().Get()]
        print(f"[isaac_people] clip {args.anim}: {len(tcs)} samples, {clip_s:.2f} s, joints {len(srcA.GetJointsAttr().Get() or [])}", flush=True)
        people = []
        routes = [tuple(float(v) for v in r.split(",")) for r in args.routes.split(";")]
        for i, (name, rt) in enumerate(zip(args.chars.split(","), routes)):
            root = UsdGeom.Xform.Define(st, f"/World/IsaacPeople/p{i}")       # ours: moved along the route
            xt = root.AddTranslateOp(); xr = root.AddRotateZOp()
            ch = UsdGeom.Xform.Define(st, f"/World/IsaacPeople/p{i}/char")      # theirs (has its own xform ops)
            ch.GetPrim().GetReferences().AddReference(f"{LIB}/Characters/{name}/{name}.usd")
            skel = next((UsdSkel.Skeleton(p) for p in Usd.PrimRange(root.GetPrim()) if p.IsA(UsdSkel.Skeleton)), None)
            sroot = next((p for p in Usd.PrimRange(root.GetPrim()) if p.IsA(UsdSkel.Root)), None)
            if args.inspect:
                for p in Usd.PrimRange(root.GetPrim()):
                    if p.GetTypeName() in ("SkelRoot", "Skeleton", "Mesh", "SkelAnimation"):
                        print("[inspect]", p.GetPath(), p.GetTypeName(), flush=True)
            import numpy as np_

            def m_col(M):
                return np_.array(Gf.Matrix4d(M)).T
            dj = list(skel.GetJointsAttr().Get()); drest = [m_col(M) for M in skel.GetRestTransformsAttr().Get()]
            sj = list(srcA.GetJointsAttr().Get())
            frames_local = [[m_col(UsdSkel.MakeTransform(T_s[f][q], R_s[f][q], S_s[f][q])) for q in range(len(sj))]
                            for f in range(len(tcs))]
            res, Fd = retarget(sj, SREST, frames_local, dj, drest)
            anim = UsdSkel.Animation.Define(st, f"/World/PeopleAnims/a{i}")
            anim.CreateJointsAttr(dj)

            def to_usd(Rl, Tl):
                rots = []
                for Rm in Rl:
                    q = Gf.Matrix4d(Gf.Matrix3d(*Rm.T.flatten().tolist()), Gf.Vec3d(0, 0, 0)).ExtractRotationQuat()
                    rots.append(Gf.Quatf(q.GetReal(), Gf.Vec3f(q.GetImaginary())))
                return rots, [Gf.Vec3f(*map(float, t)) for t in Tl]
            seq = [to_usd(Rl, Tl) for Rl, Tl in res]
            anim.CreateRotationsAttr(seq[0][0]); anim.CreateTranslationsAttr(seq[0][1])
            anim.CreateScalesAttr([Gf.Vec3h(1, 1, 1)] * len(dj))
            UsdSkel.BindingAPI.Apply(skel.GetPrim()).CreateAnimationSourceRel().SetTargets([anim.GetPath()])
            # yaw offset: the character's forward in our root frame
            xc = UsdGeom.XformCache()
            Msk = np_.array(xc.ComputeRelativeTransform(skel.GetPrim(), root.GetPrim())[0]).T
            f3 = Msk[:3, :3] @ Fd[:, 0]
            yaw0 = math.degrees(math.atan2(f3[1], f3[0]))
            people.append({"xt": xt, "xr": xr, "anim": anim, "route": rt, "s": 0.0, "name": name, "seq": seq, "yaw0": yaw0})
            print(f"[isaac_people] {name}: skeleton {skel.GetPath()}, skelroot {sroot.GetPath() if sroot else None}", flush=True)
        cam = Camera(CameraCfg(prim_path="/World/CheckCam", update_period=0.0, height=H, width=W, data_types=["rgb"],
                               spawn=sim_utils.PinholeCameraCfg(focal_length=18.0, horizontal_aperture=20.955,
                                                                clipping_range=(0.05, 100.0))))
        sim.reset()
        rs.start()
        vec = lambda s: tuple(float(v) for v in s.split(","))  # noqa: E731
        cam.set_world_poses_from_view(torch.tensor([vec(args.eye)], device=rs.device), torch.tensor([vec(args.target)], device=rs.device))
        frames = []
        k = 0
        every = max(1, int(round(0.1 / rs.dt)))
        while k * rs.dt < args.seconds:
            t = k * rs.dt
            for p in people:
                x0, y0, x1, y1 = p["route"]
                L = math.hypot(x1 - x0, y1 - y0)
                d = (args.speed * t) % (2 * L)
                fwd = d < L
                u = d / L if fwd else 2 - d / L
                p["xt"].Set(Gf.Vec3d(x0 + u * (x1 - x0), y0 + u * (y1 - y0), 0.0))
                hd = math.degrees(math.atan2(y1 - y0, x1 - x0)) + (0 if fwd else 180)
                p["xr"].Set(hd - p["yaw0"])
                j = int(((t % clip_s) / clip_s) * (len(tcs) - 1))
                p["anim"].GetRotationsAttr().Set(p["seq"][j][0]); p["anim"].GetTranslationsAttr().Set(p["seq"][j][1])
            rs.set_command(0.0, 0.0)
            rs.step()
            k += 1
            if k % every == 0:
                for _ in range(2):
                    sim.render()
                cam.update(rs.dt, force_recompute=True)
                img = cam.data.output["rgb"][0, ..., :3]
                img = (img.torch if hasattr(img, "torch") else torch.as_tensor(img)).cpu().numpy().astype(np.uint8)
                fn = os.path.join(args.out, "frames", f"f_{len(frames):03d}.png")
                Image.fromarray(img).save(fn); frames.append(fn)
        ims = [Image.open(f).resize((W // 2, H // 2)) for f in frames]
        ims[0].save(os.path.join(args.out, "walk.gif"), save_all=True, append_images=ims[1:], duration=100, loop=0)
        print("[isaac_people] frames", len(frames), flush=True)
        os._exit(0)


if __name__ == "__main__":
    main()
