"""GIFs/videos of a replayed full-stack lap (replay_viz.py output): A = RTX chase view of the car on the ducts,
B = RViz-like lidar top view following the car, C = A and B side by side, plus stills.

    python -I scripts/fullstack/viz_fullstack.py <replay dir> <fullstack results> <out dir> [--run d_race3] [--speedup 2.5]

B is drawn in the SLAM map frame, as RViz with the stack's TF would show it: the raw SLAM map slam_node localized on
(a_map/slam), the ducts (layout, moved into the SLAM frame with the trajectory fit of analyze_fullstack.py), the
stack's raceline (c_map global_waypoints.json, IQP), the 2D scan (the sim's scan model: floor returns, noise, dropout)
and the Mid-360 points (height 0.03-3 m, coloured by height 0-0.6 m: the ducts span the colour range) put at the SLAM pose (odom_est_truth.csv "est", the
pose the stack used), the car footprint at the SLAM pose (filled) and at the truth pose (outline). The scans are the
replayed ones (cast again in Isaac at the truth poses of the run); the stack saw scans of the same scene at the same
poses, but not these exact samples.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from unicorn_sim.worlds.duct.layout import load_layout  # noqa: E402

FOOT = np.array([[-0.08, -0.15], [0.44, -0.15], [0.52, 0.0], [0.44, 0.15], [-0.08, 0.15], [-0.08, -0.15]])


def rot(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s], [s, c]])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("replay")
    ap.add_argument("results")
    ap.add_argument("out")
    ap.add_argument("--run", default="d_race3")
    ap.add_argument("--lap", default="lap 4")
    ap.add_argument("--track", default="hall_oval_v1")
    ap.add_argument("--map", default="hall_oval_slam", help="the stack map name (a_map/slam/<map>.yaml, c_map/<map>/)")
    ap.add_argument("--speedup", type=float, default=2.5)
    ap.add_argument("--fps", type=float, default=10.0)
    a = ap.parse_args()
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd
    import yaml
    from matplotlib.path import Path as MPath
    from matplotlib.patches import PathPatch
    from PIL import Image, ImageDraw, ImageFont

    from analyze_fullstack import loc_error

    os.makedirs(a.out, exist_ok=True)
    Z = np.load(os.path.join(a.replay, "replay.npz"))
    info = json.load(open(os.path.join(a.replay, "replay.json")))
    T, pose, scan, origin = Z["t"], Z["pose"], Z["scan"], Z["origin"]
    mid_rows, mid_len, mid_pts = Z["mid_rows"], Z["mid_len"], Z["mid_pts"]
    mid_start = np.concatenate([[0], np.cumsum(mid_len)[:-1]])
    frame_rows = Z["frame_rows"]
    tr = pd.read_csv(os.path.join(a.results, a.run, "trace.csv"))
    vx = np.interp(T, tr.t.values, tr.vx.values)

    # ---- SLAM pose at the replayed instants: align trace time (sim) with the odom stamps (truth rows)
    od = pd.read_csv(os.path.join(a.results, a.run, "odom_est_truth.csv"))
    tru = od[od.topic == "truth"].sort_values("stamp")
    est = od[od.topic == "est"].sort_values("stamp")
    off0 = tru.stamp.values[0] - tr.t.values[0]
    best = None
    for off in off0 + np.arange(-3.0, 3.0, 0.005):
        ex = np.interp(T + off, tru.stamp.values, tru.x.values) - pose[:, 0]
        ey = np.interp(T + off, tru.stamp.values, tru.y.values) - pose[:, 1]
        e = float(np.sqrt(np.mean(ex ** 2 + ey ** 2)))
        if best is None or e < best[1]:
            best = (off, e)
    off = best[0]
    S = T + off
    ex = np.interp(S, est.stamp.values, est.x.values)
    ey = np.interp(S, est.stamp.values, est.y.values)
    eyaw = np.interp(S, est.stamp.values, np.unwrap(est.yaw.values))
    lo = loc_error(os.path.join(a.results, a.run, "odom_est_truth.csv"))
    phi = math.radians(lo["slam_frame_yaw_deg"])
    Rf, tf = rot(phi), np.array(lo["slam_frame_origin_F"])
    # truth in the SLAM frame
    txy = (pose[:, :2] - tf) @ Rf          # R^T (p - t), row form
    tyaw = pose[:, 2] - phi
    err = np.hypot(ex - txy[:, 0], ey - txy[:, 1])
    align = {"trace_to_stamp_offset_s": round(off, 4), "truth_match_rms_m": round(best[1], 4),
             "slam_vs_truth_err_m": {"median": float(np.median(err)), "p95": float(np.percentile(err, 95)), "max": float(err.max())}}
    print("[viz] alignment", align, flush=True)

    # ---- static layers in the SLAM frame
    my = yaml.safe_load(open(os.path.join(a.results, "a_map", "slam", f"{a.map}.yaml")))
    img = np.asarray(Image.open(os.path.join(a.results, "a_map", "slam", my["image"])))
    res = float(my["resolution"])
    ox, oy = my["origin"][:2]
    ext = [ox, ox + img.shape[1] * res, oy, oy + img.shape[0] * res]
    disp = np.full(img.shape + (3,), 0.86)
    disp[img > 250] = 1.0
    disp[img < 50] = 0.0
    lay = load_layout(a.track)
    rings = []
    for r in lay.runs_hall():
        p = np.asarray(r["points"], float)
        p = np.vstack([p, p[:1]])
        p = p[np.r_[True, np.hypot(*np.diff(p, axis=0).T) > 1e-6]]
        t_ = np.gradient(p, axis=0)
        nrm = np.c_[-t_[:, 1], t_[:, 0]] / np.linalg.norm(t_, axis=1, keepdims=True)
        rings.append([(q - tf) @ Rf for q in (p + 0.2 * nrm, p - 0.2 * nrm)])
    wp = json.load(open(os.path.join(a.results, "c_map", a.map, "global_waypoints.json")))["global_traj_wpnts_iqp"]["wpnts"]
    rl = np.array([[w["x_m"], w["y_m"]] for w in wp])
    rl = np.vstack([rl, rl[:1]])

    # laser in the ROS base frame (from the replayed origins), beam angles
    lb = np.median(np.einsum("nij,nj->ni", np.stack([rot(-y) for y in pose[:, 2]]), origin[:, :2] - pose[:, :2]), axis=0)
    ang = np.radians(-135.0 + 0.25 * np.arange(scan.shape[1]))

    def to_slam(i, pts_world_xy):
        """World (F) xy -> truth base frame -> SLAM frame at the SLAM pose (what RViz draws with the stack's TF)."""
        b = (pts_world_xy - pose[i, :2]) @ rot(pose[i, 2])
        return b @ rot(eyaw[i]).T + np.array([ex[i], ey[i]])

    def scan_xy(i):
        r = scan[i]
        ok = np.isfinite(r)
        pb = lb + np.c_[r[ok] * np.cos(ang[ok]), r[ok] * np.sin(ang[ok])]
        return pb @ rot(eyaw[i]).T + np.array([ex[i], ey[i]])

    def mid_xyz(i):
        j = int(np.searchsorted(mid_rows, i, side="right") - 1)
        j = max(j, 0)
        P = mid_pts[mid_start[j]:mid_start[j] + mid_len[j]].astype(np.float64)
        P = P[(P[:, 2] > 0.03) & (P[:, 2] < 3.0)]
        return to_slam(int(mid_rows[j]), P[:, :2]), P[:, 2]

    def draw_B(i, size, small=False):
        W, H = size
        fig = plt.figure(figsize=(W / 100, H / 100), dpi=100)
        ax = fig.add_axes([0, 0, 1, 1])
        ax.imshow(disp, extent=ext, origin="upper", interpolation="nearest")
        for o_, i_ in rings:
            verts = np.vstack([o_, i_[::-1]])
            codes = np.full(len(verts), MPath.LINETO)
            codes[0] = MPath.MOVETO
            codes[len(o_)] = MPath.MOVETO
            ax.add_patch(PathPatch(MPath(verts, codes), fc=(0.85, 0.65, 0.13, 0.30), ec=(0.7, 0.5, 0.0, 0.8), lw=0.5))
        ax.plot(rl[:, 0], rl[:, 1], "--", color="tab:green", lw=1.0 if small else 1.3)
        mxy, mz = mid_xyz(i)
        ax.scatter(mxy[:, 0], mxy[:, 1], c=mz, s=1.5 if small else 3.0, cmap="plasma", vmin=0.0, vmax=0.6, lw=0, alpha=0.9)
        sxy = scan_xy(i)
        ax.scatter(sxy[:, 0], sxy[:, 1], s=1.2 if small else 2.5, c="red", lw=0)
        k0 = max(0, i - 60)
        ax.plot(txy[k0:i + 1, 0], txy[k0:i + 1, 1], "-", color="k", lw=0.8)
        ax.plot(ex[k0:i + 1], ey[k0:i + 1], "-", color="tab:blue", lw=0.8)
        fe = FOOT @ rot(eyaw[i]).T + [ex[i], ey[i]]
        ft = FOOT @ rot(tyaw[i]).T + txy[i]
        ax.fill(fe[:, 0], fe[:, 1], color="tab:blue", alpha=0.9)
        ax.plot(ft[:, 0], ft[:, 1], "-", color="k", lw=1.0)
        span = 7.0 if small else 8.0
        c = np.array([ex[i], ey[i]]) + 1.2 * np.array([math.cos(eyaw[i]), math.sin(eyaw[i])])
        ax.set_xlim(c[0] - span / 2, c[0] + span / 2)
        ax.set_ylim(c[1] - span / 2 * H / W, c[1] + span / 2 * H / W)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        fs = 5.2 if small else 8
        t_lap = T[i] - T[0]
        if small:
            txt = (f"LiDAR (SLAM map frame), {a.speedup:g}x\nt {t_lap:4.1f} s  v {vx[i]:.1f} m/s\n"
                   f"SLAM-truth {err[i] * 100:3.0f} cm")
        else:
            txt = (f"replay of {a.run} {a.lap} (poses from the run, lidars re-cast in Isaac), {a.speedup:g}x\n"
                   f"t {t_lap:4.1f} s   v {vx[i]:.2f} m/s   SLAM pose - truth {err[i] * 100:3.0f} cm")
        ax.text(0.01, 0.99, txt, transform=ax.transAxes, va="top", ha="left", fontsize=fs,
                bbox=dict(fc="white", ec="none", alpha=0.8, pad=1.5))
        leg = ("red: 2D scan (incl. modelled floor returns)  dots: Mid-360 0.03-3 m,\ncoloured by height (purple 0 m - yellow >= 0.6 m)\ntan band: ducts (Ø0.4 m)  green: raceline  black: SLAM map\n"
               "blue car/path: SLAM pose  outline/black path: truth")
        if small:
            leg = "red: 2D scan  dots: Mid-360 by height\nblue: SLAM pose  outline: truth"
        ax.text(0.01, 0.01, leg, transform=ax.transAxes, va="bottom", ha="left", fontsize=fs - 0.8,
                bbox=dict(fc="white", ec="none", alpha=0.8, pad=1.5))
        fig.canvas.draw()
        im = Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3].copy())
        plt.close(fig)
        return im

    font_path = matplotlib.font_manager.findfont("DejaVu Sans")

    def label_A(im, i, small=False):
        im = im.convert("RGB").copy()
        d = ImageDraw.Draw(im)
        f = ImageFont.truetype(font_path, 9 if small else 13)
        t_lap = T[i] - T[0]
        txt = (f"Isaac RTX, {a.speedup:g}x  t {t_lap:4.1f} s  v {vx[i]:.1f} m/s" if small else
               f"Isaac Sim RTX replay: {a.run} {a.lap} (x0.4 race, SLAM loc.)  {a.speedup:g}x\n"
               f"t {t_lap:4.1f} s   v {vx[i]:.2f} m/s")
        bb = d.multiline_textbbox((4, 3), txt, font=f)
        d.rectangle((bb[0] - 2, bb[1] - 2, bb[2] + 2, bb[3] + 2), fill=(255, 255, 255))
        d.multiline_text((4, 3), txt, fill=(0, 0, 0), font=f)
        return im

    def save_gif(frames, path, colors=128):
        probe = Image.new("RGB", (frames[0].width, frames[0].height * 4))
        for k, j in enumerate(np.linspace(0, len(frames) - 1, 4).astype(int)):
            probe.paste(frames[j], (0, k * frames[0].height))
        pal = probe.quantize(colors=colors, method=Image.MEDIANCUT)
        q = [f.quantize(palette=pal, dither=Image.Dither.NONE) for f in frames]
        q[0].save(path, save_all=True, append_images=q[1:], duration=int(round(1000 / a.fps)), loop=0, optimize=True)
        return os.path.getsize(path)

    def save_mp4(frames, path):
        tmp = path + "_frames"
        os.makedirs(tmp, exist_ok=True)
        for k, f in enumerate(frames):
            f.save(os.path.join(tmp, f"{k:04d}.png"))
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(a.fps), "-i", os.path.join(tmp, "%04d.png"),
                        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "23", "-movflags", "+faststart", path], check=True)
        for f in os.listdir(tmp):
            os.remove(os.path.join(tmp, f))
        os.rmdir(tmp)
        return os.path.getsize(path)

    # frames: one per rendered camera frame (every 5th 20 Hz row = 0.25 s -> 2.5x at 10 fps)
    step = float(np.median(np.diff(T[frame_rows])))
    sp = step * a.fps
    if abs(sp - a.speedup) > 1e-3:
        print(f"[viz] note: frame step {step:.3f} s at {a.fps} fps is {sp:.2f}x, not {a.speedup}x; using {sp:.2f}x")
        a.speedup = round(sp, 2)
    A_raw = [Image.open(os.path.join(a.replay, "frames", f"chase_{k:04d}.png")).convert("RGB") for k in range(len(frame_rows))]
    A = [label_A(im, int(i)) for im, i in zip(A_raw, frame_rows)]
    B = [draw_B(int(i), (640, 480)) for i in frame_rows]
    Bs = [draw_B(int(i), (320, 240), small=True) for i in frame_rows]
    C = []
    for im, b, i in zip(A_raw, Bs, frame_rows):
        c = Image.new("RGB", (640, 240), (255, 255, 255))
        c.paste(label_A(im.resize((320, 180), Image.LANCZOS), int(i), small=True), (0, 30))
        c.paste(b, (320, 0))
        d = ImageDraw.Draw(c)
        f = ImageFont.truetype(font_path, 8)
        d.multiline_text((4, 214), f"{a.run} {a.lap}: stack on SLAM localization, x0.4.\nReplayed poses; the sensors re-cast in Isaac.",
                         fill=(60, 60, 60), font=f)
        C.append(c)
    out = {}
    from PIL import ImageFilter

    out["A_chase.gif"] = save_gif([f.filter(ImageFilter.SMOOTH).resize((512, 288), Image.LANCZOS) for f in A],
                                  os.path.join(a.out, "A_chase.gif"), colors=64)      # 640 x 360 is 6 MB; the mp4 is 640 x 360
    out["A_chase.mp4"] = save_mp4(A, os.path.join(a.out, "A_chase.mp4"))
    out["B_lidar.gif"] = save_gif(B, os.path.join(a.out, "B_lidar.gif"), colors=96)
    out["B_lidar.mp4"] = save_mp4(B, os.path.join(a.out, "B_lidar.mp4"))
    out["C_side_by_side.gif"] = save_gif([f.filter(ImageFilter.SMOOTH) for f in C], os.path.join(a.out, "C_side_by_side.gif"), colors=128)
    out["C_side_by_side.mp4"] = save_mp4(C, os.path.join(a.out, "C_side_by_side.mp4"))
    # stills: a corner (largest |yaw rate| frame) A over B; the overview; the side view
    yr = np.abs(np.gradient(pose[:, 2], T))[frame_rows]
    kc = int(np.argmax(yr))
    st = Image.new("RGB", (640, 840), (255, 255, 255))
    st.paste(A[kc], (0, 0))
    st.paste(B[kc], (0, 360))
    st.save(os.path.join(a.out, "still_corner_chase_lidar.png"))
    for nm in ("overview", "side"):
        p = os.path.join(a.replay, f"{nm}.png")
        if os.path.isfile(p):
            im = Image.open(p).convert("RGB")
            d = ImageDraw.Draw(im)
            f = ImageFont.truetype(font_path, 13)
            d.rectangle((0, 0, 455, 20), fill=(255, 255, 255))
            d.text((4, 3), f"Isaac Sim RTX: hall v2 + duct oval (Ø0.4 m), car at t {T[-1] - T[0]:.1f} s of {a.lap}", fill=(0, 0, 0), font=f)
            im.save(os.path.join(a.out, f"still_{nm}.png"))
    for nm in list(out) + ["still_corner_chase_lidar.png", "still_overview.png", "still_side.png"]:
        p = os.path.join(a.out, nm)
        if os.path.isfile(p):
            out[nm] = os.path.getsize(p)
    meta = {"frames": len(frame_rows), "fps": a.fps, "speedup": a.speedup, "duration_s": len(frame_rows) / a.fps,
            "sizes_bytes": out, "alignment": align, "corner_frame": kc, "replay": info.get("trace"), "t0": float(T[0]),
            "t1": float(T[-1]), "laser_in_base_xy": lb.round(4).tolist()}
    json.dump(meta, open(os.path.join(a.out, "viz.json"), "w"), indent=1)
    print(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main()
