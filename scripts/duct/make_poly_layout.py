"""Make a closed duct track from a rounded polygon (any corners, each with its own radius): track.json + layouts/<name>.yaml.

    python scripts/duct/make_poly_layout.py --name hall_asym_v1 \
        --vertices "5,-6,2.0; 5,-1,3.0; 4,1.5,3.0; 4,6.8,1.8; -3.5,7.3,3.2; -4.8,-4,2.4" --lane 1.8 --check-fig fig.png

Same output and placement as ``make_oval_layout.py`` (track frame: x along the room axis a, y along b, origin at the room
point ``--center-ab``), but the centre line is a polygon whose corners are rounded with their own radius: unequal
straights, angled sides, different corner radii, and a kink (two shallow opposite turns) all come from the vertex list.
The vertices go counter-clockwise; a right-hand (concave) vertex is allowed (the kink) as long as its radius leaves the
outer duct room. The car starts (s = 0) in the middle of the straight part of the first side (vertex 0 -> vertex 1), heading along it.

Checks (refuses the layout): every arc radius > lane/2 + D + 0.1 on its inner side; the lane between the duct surfaces is
``--lane`` everywhere (offset curves, no non-local approach closer than the lane: the two ducts and each duct with itself);
the outer duct >= ``--min-clear`` from the hall's walls/objects/stage (0.02-0.6 m slice).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from make_oval_layout import HALLS, hall_slice, offset, thin  # noqa: E402

from unicorn_sim.worlds.duct.layout import LAYOUT_DIR, load_layout  # noqa: E402


def rounded_polygon(V: np.ndarray, R: np.ndarray, step: float = 0.02):
    """Closed CCW centre line (N, 2) of the polygon V (K, 2) with corner radii R (K,), starting mid side 0->1.
    Returns (points, arcs) with arcs = [(vertex index, signed turn [rad], radius, tangent length)]."""
    K = len(V)
    d = [(V[(i + 1) % K] - V[i]) / np.linalg.norm(V[(i + 1) % K] - V[i]) for i in range(K)]   # side i: V[i] -> V[i+1]
    side_len = [float(np.linalg.norm(V[(i + 1) % K] - V[i])) for i in range(K)]
    arcs = []
    for i in range(K):
        din, dout = d[i - 1], d[i]
        turn = math.atan2(din[0] * dout[1] - din[1] * dout[0], float(din @ dout))
        arcs.append((i, turn, float(R[i]), float(R[i]) * math.tan(abs(turn) / 2)))
    for i in range(K):           # tangent lengths must fit on each side
        if arcs[i][3] + arcs[(i + 1) % K][3] > side_len[i] - 1e-6:
            raise SystemExit(f"side {i}->{(i + 1) % K} ({side_len[i]:.2f} m) too short for the corner radii")
    segs, sides = [], []

    def line(p, q):
        n = max(1, int(math.ceil(np.linalg.norm(q - p) / step)))
        return np.linspace(p, q, n, endpoint=False)

    def arc_pts(i):
        _, turn, r, t = arcs[i]
        din = d[i - 1]
        p0 = V[i] - din * t
        nrm = np.array([-din[1], din[0]]) * (1 if turn > 0 else -1)
        c = p0 + r * nrm
        a0 = math.atan2(p0[1] - c[1], p0[0] - c[0])
        n = max(2, int(math.ceil(r * abs(turn) / step)))
        a = a0 + np.linspace(0, turn, n, endpoint=False)
        return np.column_stack([c[0] + r * np.cos(a), c[1] + r * np.sin(a)])

    def add(pts, side):
        segs.append(pts)
        sides.append(np.full(len(pts), side))

    mid0 = 0.5 * ((V[0] + d[0] * arcs[0][3]) + (V[1] - d[0] * arcs[1][3]))     # middle of side 0's straight part
    add(line(mid0, V[1] - d[0] * arcs[1][3]), 0)
    for k in range(1, K + 1):
        i = k % K
        add(arc_pts(i), -1)
        j = (i + 1) % K
        p = V[i] + d[i] * arcs[i][3]
        if j == 1:
            add(line(p, mid0), 0)
            break
        add(line(p, V[j] - d[i] * arcs[j][3]), i)
    return np.concatenate(segs), arcs, np.concatenate(sides)


def lane_profile(c: np.ndarray, sides: np.ndarray, lane: float, side_lanes: dict, ramp_m: float = 1.5) -> np.ndarray:
    """Lane width per centre-line point: ``lane``, or ``side_lanes[i]`` on the straight part of side i, with cosine ramps
    of ``ramp_m`` at both ends of that straight (inside the straight)."""
    w = np.full(len(c), lane)
    s = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(c, axis=0).T))])
    for i, wi in side_lanes.items():
        idx = np.where(sides == i)[0]
        if len(idx) == 0:
            continue
        # side 0 wraps around the start: unroll its arc length
        ss = s[idx].copy()
        if i == 0:
            ss[ss < s[-1] / 2] += s[-1] + np.hypot(*(c[0] - c[-1]))
        a, b = ss.min(), ss.max()
        u = np.clip(np.minimum(ss - a, b - ss) / ramp_m, 0.0, 1.0)
        w[idx] = lane + (wi - lane) * 0.5 * (1 - np.cos(np.pi * u))
    return w


def _left(c: np.ndarray) -> np.ndarray:
    """Unit left normals of a closed curve."""
    t = np.roll(c, -1, 0) - np.roll(c, 1, 0)
    t /= np.linalg.norm(t, axis=1, keepdims=True)
    return np.column_stack([-t[:, 1], t[:, 0]])


def nonlocal_min_dist(a: np.ndarray, b: np.ndarray, same: bool, window_m: float = 3.0) -> float:
    """Smallest distance between points of a and b; for a curve with itself, points within window_m of arc length skipped."""
    from scipy.spatial import cKDTree

    t = cKDTree(b)
    if not same:
        return float(t.query(a)[0].min())
    s = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(a, axis=0).T))])
    L = s[-1]
    best = np.inf
    for i, js in enumerate(t.query_ball_point(a, r=2.5)):
        for j in js:
            ds = abs(s[i] - s[j])
            if min(ds, L - ds) > window_m:
                best = min(best, float(np.hypot(*(a[i] - a[j]))))
    return best


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", required=True)
    ap.add_argument("--hall", default="hall_v2", choices=list(HALLS))
    ap.add_argument("--center-ab", default="9.0,5.5", help="track frame origin in the room frame (a, b) [m]")
    ap.add_argument("--vertices", required=True, help="'x,y,r; x,y,r; ...' polygon corners (track frame, CCW) and radii [m]")
    ap.add_argument("--lane", type=float, default=1.8, help="free width between the duct surfaces [m]")
    ap.add_argument("--side-lanes", default="", help="'i:w,...' other lane widths on the straight of side i (vertex i -> i+1), "
                    "with 1.5 m cosine ramps inside that straight")
    ap.add_argument("--diameter", type=float, default=0.4)
    ap.add_argument("--min-clear", type=float, default=1.0, help="gate: outer duct surface to hall geometry [m]")
    ap.add_argument("--check-fig", default="")
    ap.add_argument("--out-dir", default=LAYOUT_DIR)
    a = ap.parse_args()
    L = json.load(open(HALLS[a.hall][0]))
    rf = L["room_frame"]
    e1, e2 = np.array(rf["e1"]), np.array(rf["e2"])
    a0, b0 = (float(v) for v in a.center_ab.split(","))
    vr = np.array([[float(x) for x in v.split(",")] for v in a.vertices.split(";") if v.strip()])
    V, R = vr[:, :2], vr[:, 2]
    D = a.diameter
    d_duct = 0.5 * a.lane + 0.5 * D
    c, arcs, sides = rounded_polygon(V, R)
    for i, turn, r, _ in arcs:
        if r - d_duct < 0.5 * D + 0.1:
            raise SystemExit(f"corner {i}: radius {r} too small for the duct on its inner side (offset {d_duct})")
    side_lanes = {int(k): float(v) for k, v in (kv.split(":") for kv in a.side_lanes.split(",") if kv.strip())}
    w = lane_profile(c, sides, a.lane, side_lanes)
    dd = (0.5 * w + 0.5 * D)[:, None]
    outer, inner = offset(c, 0.0) - dd * _left(c), offset(c, 0.0) + dd * _left(c)
    # the lane must be the lane everywhere: no duct closer to the other (or to itself, non-locally) than lane + D
    gaps = {"outer_inner": nonlocal_min_dist(outer, inner, False) - D,
            "outer_self": nonlocal_min_dist(outer, outer, True) - D,
            "inner_self": nonlocal_min_dist(inner, inner, True) - D}
    print("duct surface gaps [m] (>= lane):", json.dumps({k: round(v, 3) for k, v in gaps.items()}))
    if min(gaps.values()) < w.min() - 0.02:
        raise SystemExit(f"lane pinched: {gaps}")
    length = float(np.hypot(*np.diff(np.vstack([c, c[:1]]), axis=0).T).sum())
    track = {"units": "m", "duct": {"diameter": D, "hoop_spacing": 0.05},
             "arena": {"note": f"track frame: x along room a, y along room b of {a.hall}; origin = room (a, b) = ({a0}, {b0})"},
             "runs": [{"name": "outer", "closed": True, "points": thin(outer, 0.3)},
                      {"name": "inner", "closed": True, "points": thin(inner, 0.3)}],
             "centerline": thin(c, 0.1), "lane_width": a.lane,
             **({"lane_width_sides": {str(k): v for k, v in side_lanes.items()}} if side_lanes else {}),
             "generator": {"script": "scripts/duct/make_poly_layout.py", "vertices": vr.tolist(),
                           "turns_deg": [round(math.degrees(t), 2) for _, t, _, _ in arcs], "centerline_m": round(length, 3)}}
    os.makedirs(a.out_dir, exist_ok=True)
    tj = os.path.join(a.out_dir, f"{a.name}.track.json")
    with open(tj, "w") as f:
        json.dump(track, f, indent=1)
    xy = a0 * e1 + b0 * e2
    yaw = math.degrees(math.atan2(e1[1], e1[0]))
    yml = os.path.join(a.out_dir, f"{a.name}.yaml")
    with open(yml, "w") as f:
        f.write(f"# duct track {a.name}: rounded polygon (centre line {length:.1f} m, corners "
                f"{', '.join(f'{math.degrees(t):.0f} deg r {r:g}' for _, t, r, _ in arcs)}), lane {a.lane} m"
                f"{(' (side ' + ', '.join(f'{k}: {v:g} m' for k, v in side_lanes.items()) + ')') if side_lanes else ''}, ducts D {D} m\n"
                f"# made by scripts/duct/make_poly_layout.py {' '.join(sys.argv[1:])}\n"
                f"name: {a.name}\nhall: {a.hall}\ntrack: {os.path.basename(tj)}\n"
                f"transform: {{x: {xy[0]:.4f}, y: {xy[1]:.4f}, yaw_deg: {yaw:.4f}}}   # track frame -> hall floor frame F "
                f"(room a, b = {a0}, {b0})\n"
                f"start: {{s: 0.0, d: 0.0}}   # middle of the first side, heading along the centre line (counter-clockwise)\n")
    lay = load_layout(yml)
    print(json.dumps(lay.describe(), indent=1))
    pts, lab = hall_slice(HALLS[a.hall][1])
    from scipy.spatial import cKDTree

    tree = cKDTree(pts)
    clear = {}
    for r in lay.runs_hall():
        p = np.array(r["points"])
        dense = np.concatenate([np.linspace(p[i], p[i + 1], 10, endpoint=False) for i in range(len(p) - 1)])
        dd, j = tree.query(dense)
        k = int(np.argmin(dd))
        clear[r["name"]] = {"min_m": float(dd[k] - 0.5 * D), "nearest_part": str(lab[j[k]]), "at_F": dense[k].round(2).tolist()}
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
        ax.set_title(f"{a.name} in {a.hall}: min clearance " + ", ".join(f"{k} {v['min_m']:.2f} m ({v['nearest_part']})"
                                                                            for k, v in clear.items()), fontsize=8)
        ax.set_xlabel("x F [m]")
        ax.set_ylabel("y F [m]")
        fig.tight_layout()
        fig.savefig(a.check_fig, dpi=130)
    if not ok:
        raise SystemExit(f"clearance below {a.min_clear} m")


if __name__ == "__main__":
    main()
