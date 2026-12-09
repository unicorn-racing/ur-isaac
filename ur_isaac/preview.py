"""Top views without Isaac: a duct layout in its hall (PNG), and a recorded demo run (GIF). numpy + matplotlib only.

    python -m ur_isaac.preview layout <layout.yaml or name> --out layout.png [--min-clear 1.0]
    python -m ur_isaac.preview run <demo out dir>                       # demo.npz -> topview.gif + topview.png
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys

import numpy as np

from ur_isaac import paths

# car footprint in the ROS base frame (rear axle centre), metres
FOOT = np.array([[-0.08, -0.15], [0.44, -0.15], [0.52, 0.0], [0.44, 0.15], [-0.08, 0.15], [-0.08, -0.15]])


def run_points(r: dict) -> np.ndarray:
    """A duct run's points (in F), closed runs with the first point repeated."""
    from ur_isaac.worlds.duct.layout import closed_polyline

    return closed_polyline(r["points"]) if r.get("closed") else np.asarray(r["points"], float)


def hall_slice(npz: str, z0: float = 0.02, z1: float = 0.6, skip=("floor", "ceiling", "fixture")):
    """Triangles of the hall mesh between z0 and z1 -> sampled xy points with their part name."""
    z = np.load(npz)
    V, T, P, names = z["vertices"], z["triangles"], z["part"], [str(n) for n in z["part_names"]]
    pts, lab = [], []
    rng = np.random.default_rng(0)
    for i, n in enumerate(names):
        if n in skip:
            continue
        tri = V[T[P == i]]
        sel = (tri[:, :, 2].min(1) < z1) & (tri[:, :, 2].max(1) > z0)
        for t in tri[sel]:
            area = 0.5 * np.linalg.norm(np.cross(t[1] - t[0], t[2] - t[0]))
            k = int(min(2000, max(3, area / 0.0025)))
            u = rng.random((k, 2))
            m = u.sum(1) > 1
            u[m] = 1 - u[m]
            p = t[0] + u[:, :1] * (t[1] - t[0]) + u[:, 1:] * (t[2] - t[0])
            p = p[(p[:, 2] > z0) & (p[:, 2] < z1)]
            pts.append(p[:, :2])
            lab += [n] * len(p)
    return np.concatenate(pts), np.array(lab)


def check_layout(layout: str, min_clear: float = 1.0) -> dict:
    """Load a layout, check it (closed runs, centre line, start inside the lane, clearance to the hall) -> report."""
    from ur_isaac.worlds.duct.layout import load_layout

    lay = load_layout(layout)
    rep = {"layout": lay.name, "yaml": lay.yaml_path, "hall": lay.hall, "problems": [], "warnings": []}
    rep.update({k: v for k, v in lay.describe().items() if k.startswith("run_")})
    cl = lay.centerline_hall()
    if cl is None or len(cl) < 3:
        cl = None
        rep["problems"].append("no 'centerline' in the track json: the demo driver and the start pose need it")
    else:
        rep["centerline_m"] = float(np.hypot(*np.diff(np.vstack([cl, cl[:1]]), axis=0).T).sum())
    if lay.hall != "hall_v2":
        rep["warnings"].append(f"hall {lay.hall!r}: only hall_v2 is in the 0.1.1-beta assets")
    D = lay.diameter
    runs = lay.runs_hall()
    if len(runs) < 2:
        rep["warnings"].append(f"{len(runs)} duct run(s); a closed lane needs an outer and an inner run")
    # lane width along the centre line: distance to the nearest duct surface on both sides
    dense = []
    if cl is not None and runs:
        for r in runs:
            p = run_points(r)
            dense.append(np.concatenate([np.linspace(p[i], p[i + 1], 10, endpoint=False) for i in range(len(p) - 1)]))
        allp = np.concatenate(dense)
        d = np.sqrt(((cl[::5, None, :] - allp[None, :, :]) ** 2).sum(-1)).min(1) - 0.5 * D
        rep["half_lane_min_m"] = float(d.min())
        if d.min() < 0.35:
            rep["problems"].append(f"the centre line comes within {d.min():.2f} m of a duct surface (car half width 0.15 m + margin)")
        sx, sy, _ = lay.start_pose()
        ds = float(np.sqrt(((allp - [sx, sy]) ** 2).sum(1)).min() - 0.5 * D)
        rep["start_clearance_m"] = ds
        if ds < 0.3:
            rep["problems"].append(f"the start pose is {ds:.2f} m from a duct")
    npz = paths.hall_raycast_npz(lay.hall)
    if os.path.isfile(npz) and dense:
        from scipy.spatial import cKDTree

        pts, lab = hall_slice(npz)
        tree = cKDTree(pts)
        clear = {}
        for r, dn in zip(runs, dense):
            dd, j = tree.query(dn)
            k = int(np.argmin(dd))
            clear[r.get("name", "run")] = {"min_m": round(float(dd[k] - 0.5 * D), 3), "nearest_part": str(lab[j[k]])}
        rep["clearance_to_hall"] = clear
        for n, v in clear.items():
            if v["min_m"] < min_clear:
                rep["problems"].append(f"duct run {n}: {v['min_m']:.2f} m from the hall ({v['nearest_part']}), below {min_clear} m")
    else:
        rep["warnings"].append(f"no hall ray-cast mesh at {npz}: clearance to the hall not checked")
    rep["ok"] = not rep["problems"]
    return rep


def draw_hall(ax, hall: str = "hall_v2") -> None:
    npz = paths.hall_raycast_npz(hall)
    if os.path.isfile(npz):
        pts, lab = hall_slice(npz)
        ax.plot(pts[:, 0], pts[:, 1], ".", ms=0.5, color="0.55")


def layout_png(layout: str, out: str, min_clear: float = 1.0) -> dict:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from ur_isaac.worlds.duct.layout import load_layout

    rep = check_layout(layout, min_clear)
    lay = load_layout(layout)
    fig, ax = plt.subplots(figsize=(7, 8))
    draw_hall(ax, lay.hall)
    for r in lay.runs_hall():
        p = run_points(r)
        ax.plot(p[:, 0], p[:, 1], "-", color="goldenrod", lw=3.0)
    cl = lay.centerline_hall()
    if cl is not None:
        ax.plot(cl[:, 0], cl[:, 1], "k--", lw=0.6)
    sx, sy, syaw = lay.start_pose()
    ax.arrow(sx, sy, 0.8 * math.cos(syaw), 0.8 * math.sin(syaw), width=0.12, color="r")
    ax.set_aspect("equal")
    ax.grid(alpha=0.3)
    ax.set_title(f"{lay.name} in {lay.hall}: " + ("OK" if rep["ok"] else "PROBLEMS: " + "; ".join(rep["problems"]))[:110], fontsize=8)
    ax.set_xlabel("x [m] (hall frame)")
    ax.set_ylabel("y [m]")
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)
    rep["png"] = os.path.abspath(out)
    return rep


def run_gif(run_dir: str, every: float = 0.2, view: float = 6.0, max_frames: int = 400) -> dict:
    """demo.npz (ur_isaac.demo.Recorder) -> topview.png (whole run) + topview.gif (follow view, car + 2D scan)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image

    from ur_isaac.worlds.duct.layout import load_layout

    z = np.load(os.path.join(run_dir, "demo.npz"), allow_pickle=False)
    meta = json.loads(str(z["meta"]))
    lay = load_layout(meta["layout"])
    odom = z["odom"]                       # t, x, y, yaw, vx, vy, wz
    st, sr = z["scan_t"], z["scan_ranges"]
    ang = meta["angle_min"] + meta["angle_inc"] * np.arange(sr.shape[1]) if len(sr) else np.zeros(0)
    lx, ly = meta["laser_xy"]
    hall_pts = None
    npz = paths.hall_raycast_npz(lay.hall)
    if os.path.isfile(npz):
        hall_pts, _ = hall_slice(npz)
    runs = [run_points(r) for r in lay.runs_hall()]

    def base(ax):
        if hall_pts is not None:
            ax.plot(hall_pts[:, 0], hall_pts[:, 1], ".", ms=0.5, color="0.6")
        for p in runs:
            ax.plot(p[:, 0], p[:, 1], "-", color="goldenrod", lw=4.0, alpha=0.8)

    def car(ax, x, y, yaw, **kw):
        c, s = math.cos(yaw), math.sin(yaw)
        f = FOOT @ np.array([[c, s], [-s, c]]) + [x, y]
        ax.fill(f[:, 0], f[:, 1], **kw)

    # whole run
    fig, ax = plt.subplots(figsize=(6.4, 7.2))
    base(ax)
    sc = ax.scatter(odom[:, 1], odom[:, 2], c=odom[:, 4], s=2, cmap="viridis")
    fig.colorbar(sc, ax=ax, label="speed [m/s]", shrink=0.7)
    car(ax, *odom[-1, 1:4], color="crimson")
    ax.set_aspect("equal")
    ax.set_title(f"demo: {meta['layout_name']}, {odom[-1, 0]:.0f} s, laps {len(meta.get('lap_times', []))}", fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(run_dir, "topview.png"), dpi=110)
    plt.close(fig)
    # follow view GIF
    frames = []
    ts = np.arange(odom[0, 0], odom[-1, 0], every)[:max_frames]
    fig, ax = plt.subplots(figsize=(4.8, 4.8), dpi=80)
    for t in ts:
        i = int(np.searchsorted(odom[:, 0], t))
        i = min(i, len(odom) - 1)
        x, y, yaw = odom[i, 1:4]
        ax.clear()
        base(ax)
        if len(st):
            j = min(int(np.searchsorted(st, t)), len(st) - 1)
            r = sr[j]
            ok = np.isfinite(r) & (r < 30.0) & (r > 0.05)
            c, s = math.cos(yaw), math.sin(yaw)
            ox, oy = x + c * lx - s * ly, y + s * lx + c * ly
            px, py = ox + r[ok] * np.cos(yaw + ang[ok]), oy + r[ok] * np.sin(yaw + ang[ok])
            ax.plot(px, py, ".", ms=2.0, color="tab:red")
        car(ax, x, y, yaw, color="tab:blue")
        ax.set_xlim(x - view, x + view)
        ax.set_ylim(y - view, y + view)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(f"t = {t:5.1f} s   v = {odom[i, 4]:.2f} m/s", fontsize=9)
        fig.canvas.draw()
        frames.append(Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[:, :, :3]).convert("P", palette=Image.ADAPTIVE))
    plt.close(fig)
    gif = os.path.join(run_dir, "topview.gif")
    if frames:
        frames[0].save(gif, save_all=True, append_images=frames[1:], duration=int(every * 1000 / 2), loop=0)
    return {"png": os.path.join(run_dir, "topview.png"), "gif": gif, "frames": len(frames)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("layout")
    a.add_argument("layout")
    a.add_argument("--out", default="")
    a.add_argument("--min-clear", type=float, default=1.0)
    b = sub.add_parser("run")
    b.add_argument("run_dir")
    args = ap.parse_args(argv)
    if args.cmd == "layout":
        out = args.out or os.path.splitext(os.path.basename(args.layout))[0] + "_preview.png"
        rep = layout_png(args.layout, out, args.min_clear)
        print(json.dumps(rep, indent=1))
        return 0 if rep["ok"] else 1
    print(json.dumps(run_gif(args.run_dir), indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
