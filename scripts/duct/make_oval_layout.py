"""Make a simple closed duct track (rounded rectangle) for a hall: track.json (duct_sim planner format) + layouts/<name>.yaml.

    python scripts/duct/make_oval_layout.py --name hall_oval_v1 --hall hall_v2 --center-ab 9.0,5.5 --size 9,13 \
        --radii 2.0,3.0,2.5,2.0 --lane 1.8 --check-fig /tmp/oval.png

The centre line is a rounded rectangle in the track frame (x along the room axis a, y along b, origin at its centre),
counter-clockwise from the middle of the +x straight. The ducts are its offsets by +-(lane/2 + D/2): the lane is the free
width between the duct surfaces. The placement puts the track frame at room coordinates (a0, b0) with the room frame's
yaw (hall layout json ``room_frame``). --check-fig: top view with the hall's walls/objects/stage sliced at 0.02-0.6 m and
the smallest clearance from the outer duct surface to them (gate --min-clear).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from ur_isaac.worlds.duct.layout import LAYOUT_DIR, load_layout  # noqa: E402

from ur_isaac import paths  # noqa: E402

# hall -> (layout json, ray-cast triangles) under the assets root (UR_ISAAC_ASSETS)
HALLS = {"hall_v2": (paths.hall_layout_json("hall_v2"), paths.hall_raycast_npz("hall_v2"))}


def rounded_rect(w: float, h: float, radii, step: float = 0.02) -> np.ndarray:
    """Closed CCW centre line (N, 2) without the duplicate end point; corners NE, NW, SW, SE."""
    rne, rnw, rsw, rse = radii
    x, y = w / 2, h / 2
    segs = []

    def line(p, q):
        n = max(2, int(math.ceil(np.hypot(*(np.subtract(q, p))) / step)))
        return np.linspace(p, q, n, endpoint=False)

    def arc(c, r, a0, a1):
        n = max(2, int(math.ceil(r * abs(a1 - a0) / step)))
        t = np.linspace(a0, a1, n, endpoint=False)
        return np.column_stack([c[0] + r * np.cos(t), c[1] + r * np.sin(t)])

    segs.append(line((x, 0.0), (x, y - rne)))
    segs.append(arc((x - rne, y - rne), rne, 0.0, math.pi / 2))
    segs.append(line((x - rne, y), (-x + rnw, y)))
    segs.append(arc((-x + rnw, y - rnw), rnw, math.pi / 2, math.pi))
    segs.append(line((-x, y - rnw), (-x, -y + rsw)))
    segs.append(arc((-x + rsw, -y + rsw), rsw, math.pi, 1.5 * math.pi))
    segs.append(line((-x + rsw, -y), (x - rse, -y)))
    segs.append(arc((x - rse, -y + rse), rse, 1.5 * math.pi, 2 * math.pi))
    segs.append(line((x, -y + rse), (x, 0.0)))
    return np.concatenate(segs)


def offset(c: np.ndarray, d: float) -> np.ndarray:
    """Offset a closed CCW curve by d to the left (d > 0 = inside)."""
    t = np.roll(c, -1, 0) - np.roll(c, 1, 0)
    t /= np.linalg.norm(t, axis=1, keepdims=True)
    return c + d * np.column_stack([-t[:, 1], t[:, 0]])


def thin(p: np.ndarray, spacing: float) -> list:
    """Every ~spacing m (as drawn in the planner), closed by repeating the first point."""
    s = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(p, axis=0).T))])
    idx = np.unique(np.searchsorted(s, np.arange(0.0, s[-1], spacing)))
    q = p[idx]
    return np.vstack([q, q[:1]]).round(4).tolist()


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


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", required=True)
    ap.add_argument("--hall", default="hall_v2", choices=list(HALLS))
    ap.add_argument("--center-ab", default="9.0,5.5", help="track centre in the room frame (a, b) [m]")
    ap.add_argument("--size", default="9,13", help="centre-line extent along a, b [m]")
    ap.add_argument("--radii", default="2.0,3.0,2.5,2.0", help="corner radii of the centre line NE,NW,SW,SE [m]")
    ap.add_argument("--lane", type=float, default=1.8, help="free width between the duct surfaces [m]")
    ap.add_argument("--diameter", type=float, default=0.4)
    ap.add_argument("--start-s", type=float, default=0.0, help="car start: arc length on the centre line [m]")
    ap.add_argument("--min-clear", type=float, default=1.0, help="gate: outer duct surface to hall geometry [m]")
    ap.add_argument("--check-fig", default="")
    ap.add_argument("--out-dir", default=LAYOUT_DIR)
    a = ap.parse_args()
    L = json.load(open(HALLS[a.hall][0]))
    rf = L["room_frame"]
    e1, e2 = np.array(rf["e1"]), np.array(rf["e2"])
    a0, b0 = (float(v) for v in a.center_ab.split(","))
    w, h = (float(v) for v in a.size.split(","))
    radii = [float(v) for v in a.radii.split(",")]
    D = a.diameter
    d_duct = 0.5 * a.lane + 0.5 * D
    if min(radii) - d_duct < 0.5 * D + 0.1:
        raise SystemExit(f"corner radius {min(radii)} too small for the inner duct (offset {d_duct})")
    c = rounded_rect(w, h, radii)
    track = {"units": "m", "duct": {"diameter": D, "hoop_spacing": 0.05},
             "arena": {"note": f"track frame: x along room a, y along room b of {a.hall}; origin = room (a, b) = ({a0}, {b0})"},
             "runs": [{"name": "outer", "closed": True, "points": thin(offset(c, -d_duct), 0.3)},
                      {"name": "inner", "closed": True, "points": thin(offset(c, d_duct), 0.3)}],
             "centerline": thin(c, 0.1), "lane_width": a.lane,
             "generator": {"script": "scripts/duct/make_oval_layout.py", "size": [w, h], "radii": radii}}
    os.makedirs(a.out_dir, exist_ok=True)
    tj = os.path.join(a.out_dir, f"{a.name}.track.json")
    with open(tj, "w") as f:
        json.dump(track, f, indent=1)
    xy = a0 * e1 + b0 * e2
    yaw = math.degrees(math.atan2(e1[1], e1[0]))
    yml = os.path.join(a.out_dir, f"{a.name}.yaml")
    with open(yml, "w") as f:
        f.write(f"# duct track {a.name}: {w} x {h} m rounded rectangle (centre line), lane {a.lane} m, ducts D {D} m\n"
                f"# made by scripts/duct/make_oval_layout.py {' '.join(sys.argv[1:])}\n"
                f"name: {a.name}\nhall: {a.hall}\ntrack: {os.path.basename(tj)}\n"
                f"transform: {{x: {xy[0]:.4f}, y: {xy[1]:.4f}, yaw_deg: {yaw:.4f}}}   # track frame -> hall floor frame F "
                f"(room a, b = {a0}, {b0})\n"
                f"start: {{s: {a.start_s}, d: 0.0}}   # on the centre line, heading along it (counter-clockwise)\n")
    lay = load_layout(yml)
    print(json.dumps(lay.describe(), indent=1))
    pts, lab = hall_slice(HALLS[a.hall][1])
    from scipy.spatial import cKDTree

    tree = cKDTree(pts)
    clear = {}
    for r in lay.runs_hall():
        p = np.array(r["points"])
        dense = np.concatenate([np.linspace(p[i], p[i + 1], 10, endpoint=False) for i in range(len(p) - 1)])
        d, j = tree.query(dense)
        k = int(np.argmin(d))
        clear[r["name"]] = {"min_m": float(d[k] - 0.5 * D), "nearest_part": str(lab[j[k]]), "at_F": dense[k].round(2).tolist()}
    print("clearance (duct surface -> hall geometry 0.02-0.6 m):", json.dumps(clear))
    ok = all(v["min_m"] >= a.min_clear for v in clear.values())
    if a.check_fig:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(7, 8))
        for n in np.unique(lab):
            m = lab == n
            ax.plot(pts[m, 0], pts[m, 1], ".", ms=0.6, label=n)
        for r in lay.runs_hall():
            p = np.array(r["points"])
            ax.plot(p[:, 0], p[:, 1], "-", color="goldenrod", lw=3.0)
        cl = lay.centerline_hall()
        ax.plot(cl[:, 0], cl[:, 1], "k--", lw=0.6)
        sx, sy, syaw = lay.start_pose()
        ax.arrow(sx, sy, 0.8 * math.cos(syaw), 0.8 * math.sin(syaw), width=0.12, color="r")
        ax.set_aspect("equal")
        ax.grid(alpha=0.3)
        ax.legend(markerscale=10, fontsize=7, loc="upper left")
        ax.set_title(f"{a.name} in {a.hall}: min clearance " + ", ".join(f"{k} {v['min_m']:.2f} m ({v['nearest_part']})" for k, v in clear.items()), fontsize=8)
        ax.set_xlabel("x F [m]")
        ax.set_ylabel("y F [m]")
        fig.tight_layout()
        fig.savefig(a.check_fig, dpi=130)
    if not ok:
        raise SystemExit(f"clearance below {a.min_clear} m")


if __name__ == "__main__":
    main()
