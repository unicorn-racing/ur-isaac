"""Do the 2D lidar and the Mid-360 see the duct track, and does the SLAM map match the ducts? (replay_viz.py output)

    python -I scripts/fullstack/check_lidar_ducts.py <replay dir> <fullstack results> <out dir> [--run d_race3] [--track hall_oval_v1]

Geometry: a duct is a tube of radius r = 0.2 m around its axis (the layout's run polyline in F, axis at z = r). A point is
"on a duct" when its distance to the axis (3D, axis at z = r) is r +- 3 cm (the visual mesh: 20-gon, 8 mm bulge between
hoops). Uses the noiseless ray hits (before the scan model's floor returns, noise, dropout).

1. 2D lidar: per pose, the share of beams that hit a duct; the distance of those hits to the true surface.
2. Holes: a ray (2D or Mid-360) "leaks" when it crosses a duct axis below the tube top (crossing height < 2 r - 4 cm) and
   still ends behind it, not on that duct. Such a ray went through a gap in the duct mesh (a joint, the seam of a closed
   run, a missing triangle). Crossings are found by 2D segment intersection with every axis edge.
3. Mid-360: points on the ducts, on the floor (z < 3 cm), and the rest (hall); how many of the rest lie beyond a duct
   (the ray passed over a Ø0.4 m duct) and their heights.
4. SLAM map: occupied cells of the raw SLAM map (a_map/slam) moved into F with the trajectory fit (SLAM odom vs truth,
   d_race3, as analyze_fullstack.py): distance to the nearest duct axis (a scan of a duct at laser height lies ~r from the
   axis); coverage of the lane-facing duct surfaces; and a small ICP of the near-duct cells onto the duct surface lines,
   to see whether the map itself is offset from the trajectory fit.
Outputs: <out>/check.json, <out>/fig_check.png.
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
from ur_isaac.worlds.duct.layout import closed_polyline, load_layout, resample  # noqa: E402

R_D = 0.2
TOL = 0.03


def duct_axes(lay):
    out = []
    for r in lay.runs_hall():
        p = np.asarray(r["points"], float)
        if r.get("closed"):
            p = np.vstack([p, p[:1]])
        out.append((r.get("name", "run"), p))
    return out


def dense(axes, step=0.01):
    pts, lab = [], []
    for k, (_, p) in enumerate(axes):
        for i in range(len(p) - 1):
            n = max(2, int(math.ceil(np.hypot(*(p[i + 1] - p[i])) / step)))
            s = np.linspace(0, 1, n, endpoint=False)[:, None]
            pts.append(p[i] + s * (p[i + 1] - p[i]))
            lab.append(np.full(n, k))
    return np.concatenate(pts), np.concatenate(lab)


def axis_dist(tree, lab, xy):
    d, j = tree.query(xy)
    return d, lab[j]


def crossings(o, e, A, B):
    """2D segments o->e (N, 2) vs edges A->B (M, 2): for each crossing (ray i, edge j, ray param s in (0, 1))."""
    out_i, out_j, out_s = [], [], []
    r = e - o
    q = B - A
    for c0 in range(0, len(o), 4096):
        oo, rr = o[c0:c0 + 4096, None, :], r[c0:c0 + 4096, None, :]
        den = rr[..., 0] * q[None, :, 1] - rr[..., 1] * q[None, :, 0]
        w = A[None] - oo
        with np.errstate(divide="ignore", invalid="ignore"):
            s = (w[..., 0] * q[None, :, 1] - w[..., 1] * q[None, :, 0]) / den
            u = (w[..., 0] * rr[..., 1] - w[..., 1] * rr[..., 0]) / den
        ok = (np.abs(den) > 1e-12) & (s > 0) & (s < 1) & (u >= 0) & (u <= 1)
        ii, jj = np.nonzero(ok)
        out_i.append(ii + c0)
        out_j.append(jj)
        out_s.append(s[ii, jj])
    return np.concatenate(out_i), np.concatenate(out_j), np.concatenate(out_s)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("replay")
    ap.add_argument("results")
    ap.add_argument("out")
    ap.add_argument("--run", default="d_race3")
    ap.add_argument("--track", default="hall_oval_v1")
    ap.add_argument("--mid-every", type=int, default=2, help="use every N-th Mid-360 frame for the leak test")
    a = ap.parse_args()
    from scipy.spatial import cKDTree

    os.makedirs(a.out, exist_ok=True)
    lay = load_layout(a.track)
    axes = duct_axes(lay)
    dpts, dlab = dense(axes)
    tree = cKDTree(dpts)
    A = np.concatenate([p[:-1] for _, p in axes])
    B = np.concatenate([p[1:] for _, p in axes])
    elab = np.concatenate([np.full(len(p) - 1, k) for k, (_, p) in enumerate(axes)])
    seams = np.array([p[0] for _, p in axes])
    Z = np.load(os.path.join(a.replay, "replay.npz"))
    hits, origin, pose, scan = Z["hits"], Z["origin"], Z["pose"], Z["scan"]
    n = len(pose)
    res: dict = {"replay": os.path.abspath(a.replay), "poses": int(n), "tube_radius_m": R_D, "on_duct_tol_m": TOL}

    # ---- 1. 2D lidar
    H = hits.reshape(-1, 3).astype(np.float64)
    O = np.repeat(origin.astype(np.float64), hits.shape[1], axis=0)
    fin = np.isfinite(H).all(1)
    rng = np.full(len(H), np.inf)
    rng[fin] = np.linalg.norm(H[fin] - O[fin], axis=1)
    valid = fin & (rng >= 0.06) & (rng <= 30.0)
    dh = np.full(len(H), np.inf)
    rid = np.full(len(H), -1)
    dh[fin], rid[fin] = axis_dist(tree, dlab, H[fin, :2])
    d3 = np.hypot(dh, H[:, 2] - R_D)
    on = valid & (np.abs(d3 - R_D) < TOL)
    floor = valid & ~on & (H[:, 2] < 0.01)
    per_pose = on.reshape(n, -1).sum(1) / np.maximum(valid.reshape(n, -1).sum(1), 1)
    pub = np.isfinite(scan)
    res["scan2d"] = {
        "beams_per_pose": int(hits.shape[1]), "laser_height_m_median": float(np.median(origin[:, 2])),
        "valid_hit_frac": float(valid.mean()),
        "on_duct_frac_of_valid": float(on.sum() / valid.sum()),
        "on_duct_frac_per_pose": {"min": float(per_pose.min()), "median": float(np.median(per_pose)), "max": float(per_pose.max())},
        "floor_frac_of_valid": float(floor.sum() / valid.sum()),
        "other_frac_of_valid": float((valid & ~on & ~floor).sum() / valid.sum()),
        "hit_minus_surface_cm": {"median_abs": float(np.median(np.abs(d3[on] - R_D)) * 100),
                                 "p95_abs": float(np.percentile(np.abs(d3[on] - R_D), 95) * 100)},
        "published_scan_returns_frac": float(pub.mean()),
        "on_duct_by_run_frac_of_valid": {axes[k][0]: float((on & (rid == k)).sum() / valid.sum()) for k in range(len(axes))},
    }
    # leaks: rays crossing a duct axis below the tube top, not ending on a duct
    ii, jj, ss = crossings(O[valid, :2], H[valid, :2], A, B)
    Hv, Ov, onv = H[valid], O[valid], on[valid]
    zc = Ov[ii, 2] + ss * (Hv[ii, 2] - Ov[ii, 2])
    low = zc < 2 * R_D - 0.04
    # a ray that ends on the duct it crosses (hit on the far upper half) is not a leak; ending on any duct within 0.35 m
    leak = low & ~(onv[ii] & (np.linalg.norm(Hv[ii, :2] - (Ov[ii, :2] + ss[:, None] * (Hv[ii, :2] - Ov[ii, :2])), axis=1) < 0.35))
    lk_pts = Hv[ii[leak]]
    cross_xy = Ov[ii[leak], :2] + ss[leak, None] * (Hv[ii[leak], :2] - Ov[ii[leak], :2])
    res["scan2d"]["axis_crossings_below_top"] = int(low.sum())
    res["scan2d"]["leaks"] = int(len(np.unique(ii[leak])))
    if len(cross_xy):
        res["scan2d"]["leak_crossings_F"] = np.round(cross_xy[:20], 3).tolist()
        res["scan2d"]["leak_min_dist_to_seam_m"] = float(np.min(np.linalg.norm(cross_xy[:, None] - seams[None], axis=2)))

    # ---- 3. Mid-360
    mp, ml, mo = Z["mid_pts"].astype(np.float64), Z["mid_len"], Z["mid_origin"].astype(np.float64)
    starts = np.concatenate([[0], np.cumsum(ml)[:-1]])
    mdh, mrid = axis_dist(tree, dlab, mp[:, :2])
    md3 = np.hypot(mdh, mp[:, 2] - R_D)
    mon = np.abs(md3 - R_D) < TOL
    mfloor = ~mon & (mp[:, 2] < 0.03)
    mrest = ~mon & ~mfloor
    # beyond a duct: outside the outer axis polygon or inside the inner one (the car is always in the lane)
    from matplotlib.path import Path

    polys = {nm: Path(p) for nm, p in axes}
    names = [nm for nm, _ in axes]
    area = {nm: 0.5 * abs(np.dot(p[:-1, 0], p[1:, 1]) - np.dot(p[1:, 0], p[:-1, 1])) for nm, p in axes}
    outer = max(area, key=area.get)
    inner = min(area, key=area.get)
    beyond = (~polys[outer].contains_points(mp[:, :2])) | polys[inner].contains_points(mp[:, :2])
    rest_b = mrest & beyond
    rest_lane = mrest & ~beyond
    per = [(mon[s:s + k].sum(), k) for s, k in zip(starts, ml)]
    res["mid360"] = {
        "frames": int(len(ml)), "points_per_frame_median": int(np.median(ml)),
        "sensor_height_m_median": float(np.median(mo[:, 2])),
        "on_duct_frac": float(mon.mean()), "on_duct_points_per_frame_median": int(np.median([p for p, _ in per])),
        "floor_frac": float(mfloor.mean()), "other_frac": float(mrest.mean()),
        "other_beyond_a_duct_frac": float(rest_b.mean()), "other_in_lane_frac": float(rest_lane.mean()),
        "beyond_duct_height_m": {"p5": float(np.percentile(mp[rest_b, 2], 5)), "median": float(np.median(mp[rest_b, 2])),
                                 "p95": float(np.percentile(mp[rest_b, 2], 95))} if rest_b.any() else None,
        "beyond_duct_below_0.3m_frac_of_beyond": float((mp[rest_b, 2] < 0.3).mean()) if rest_b.any() else None,
        "on_duct_height_m": {"p5": float(np.percentile(mp[mon, 2], 5)), "median": float(np.median(mp[mon, 2])),
                             "p95": float(np.percentile(mp[mon, 2], 95))},
        "on_duct_by_run_frac": {names[k]: float((mon & (mrid == k)).mean()) for k in range(len(names))},
    }
    # Mid-360 leak test on every mid_every-th frame: points not on a duct, not floor inside the lane
    nl = 0
    nchk = 0
    ncross = 0
    leak_xy = []
    for f in range(0, len(ml), a.mid_every):
        s, k = starts[f], ml[f]
        P = mp[s:s + k]
        sel = ~mon[s:s + k] & beyond[s:s + k]
        P = P[sel]
        nchk += len(P)
        o = np.repeat(mo[f][None], len(P), 0)
        ci, cj, cs = crossings(o[:, :2], P[:, :2], A, B)
        z = o[ci, 2] + cs * (P[ci, 2] - o[ci, 2])
        bad = z < 2 * R_D - 0.04
        ncross += len(ci)
        u = np.unique(ci[bad])
        nl += len(u)
        if bad.any():
            leak_xy.append(o[ci[bad], :2] + cs[bad, None] * (P[ci[bad], :2] - o[ci[bad], :2]))
    res["mid360"]["leak_test"] = {"frames": int(len(range(0, len(ml), a.mid_every))), "points_beyond_checked": int(nchk),
                                  "axis_crossings": int(ncross), "leaks": int(nl)}
    if leak_xy:
        L = np.concatenate(leak_xy)
        res["mid360"]["leak_test"]["leak_crossings_F_first"] = np.round(L[:20], 3).tolist()
        res["mid360"]["leak_test"]["leak_min_dist_to_seam_m"] = float(np.min(np.linalg.norm(L[:, None] - seams[None], axis=2)))

    # ---- 4. SLAM map vs ducts
    from analyze_fullstack import loc_error  # noqa: E402

    lo = loc_error(os.path.join(a.results, a.run, "odom_est_truth.csv"))
    phi = math.radians(lo["slam_frame_yaw_deg"])
    Rf = np.array([[math.cos(phi), -math.sin(phi)], [math.sin(phi), math.cos(phi)]])
    tf = np.array(lo["slam_frame_origin_F"])
    import yaml
    from PIL import Image

    my = yaml.safe_load(open(os.path.join(a.results, "a_map", "slam", "hall_oval_slam.yaml")))
    img = np.asarray(Image.open(os.path.join(a.results, "a_map", "slam", my["image"])))
    resl = float(my["resolution"])
    ox, oy = my["origin"][:2]
    rows, cols = np.nonzero(img < 50)           # occupied (trinary: 0 occupied, 254 free, 205 unknown)
    cs = np.c_[ox + (cols + 0.5) * resl, oy + (img.shape[0] - rows - 0.5) * resl]
    cf = cs @ Rf.T + tf
    cd, crid = axis_dist(tree, dlab, cf)
    near = cd < 0.5
    # lane-facing surface lines of each duct at laser height (axis offset by r towards the lane), 5 cm spacing
    cl = closed_polyline(lay.centerline_hall())
    ctree = cKDTree(cl)
    surf = []
    for k, (_, p) in enumerate(axes):
        q = np.array(resample(p, 0.05))[:, :2]
        t = np.gradient(q, axis=0)
        nrm = np.c_[-t[:, 1], t[:, 0]] / np.linalg.norm(t, axis=1, keepdims=True)
        c1, c2 = q + R_D * nrm, q - R_D * nrm
        d1, d2 = ctree.query(c1)[0], ctree.query(c2)[0]
        surf.append(np.where((d1 < d2)[:, None], c1, c2))
    surf_all = np.concatenate(surf)
    occ_tree = cKDTree(cf)
    cov = occ_tree.query(surf_all)[0]
    # ICP (2D rigid) of the near-duct occupied cells onto the lane-facing surface lines
    stree = cKDTree(surf_all)
    Pm = cf[near].copy()
    Rt, tt = np.eye(2), np.zeros(2)
    for _ in range(30):
        Q = Pm @ Rt.T + tt
        d, j = stree.query(Q)
        m = d < 0.3
        S = surf_all[j[m]]
        mu_p, mu_s = Q[m].mean(0), S.mean(0)
        U, _, Vt = np.linalg.svd((Q[m] - mu_p).T @ (S - mu_s))
        Ri = Vt.T @ U.T
        if np.linalg.det(Ri) < 0:
            Vt[1] *= -1
            Ri = Vt.T @ U.T
        Rt = Ri @ Rt
        tt = Ri @ (tt - mu_p) + mu_s
    d_after = stree.query(Pm @ Rt.T + tt)[0]
    d_before = stree.query(Pm)[0]
    piv = cf[near].mean(0)
    shift_at_track = (piv @ Rt.T + tt) - piv
    res["slam_map"] = {
        "map": os.path.join(a.results, "a_map", "slam", my["image"]), "occupied_cells": int(len(cf)),
        "frame_fit_from": f"{a.run}/odom_est_truth.csv (SLAM odom vs truth, SE2)", "slam_frame_yaw_deg": lo["slam_frame_yaw_deg"],
        "slam_frame_origin_F": lo["slam_frame_origin_F"],
        "occupied_within_0.5m_of_a_duct_axis_frac": float(near.mean()),
        "near_cells_dist_to_axis_m": {"p5": float(np.percentile(cd[near], 5)), "median": float(np.median(cd[near])),
                                      "p95": float(np.percentile(cd[near], 95))},
        "near_cells_dist_to_lane_surface_m": {"median": float(np.median(d_before)), "p95": float(np.percentile(d_before, 95))},
        "lane_surface_covered_within_0.10m_frac": float((cov < 0.10).mean()),
        "lane_surface_covered_within_0.10m_by_run": {axes[k][0]: float((occ_tree.query(surf[k])[0] < 0.10).mean()) for k in range(len(axes))},
        "lane_surface_gaps_over_0.5m": None,
        "icp_correction": {"dyaw_deg": float(math.degrees(math.atan2(Rt[1, 0], Rt[0, 0]))),
                           "shift_at_track_centre_m": float(np.linalg.norm(shift_at_track)),
                           "after_median_m": float(np.median(d_after)), "after_p95_m": float(np.percentile(d_after, 95))},
    }
    icp_tree = cKDTree(cf @ Rt.T + tt)
    cov_icp = icp_tree.query(surf_all)[0]
    res["slam_map"]["after_icp_lane_surface_covered"] = {
        "within_0.10m_frac": float((cov_icp < 0.10).mean()), "within_0.15m_frac": float((cov_icp < 0.15).mean()),
        "by_run_within_0.10m": {axes[k][0]: float((icp_tree.query(surf[k])[0] < 0.10).mean()) for k in range(len(axes))}}
    res["slam_map"]["lane_surface_covered_within_0.15m_frac"] = float((cov < 0.15).mean())
    # runs of uncovered lane surface (gaps in the map's duct walls), per run
    gaps = {}
    for k, sp in enumerate(surf):
        unc = occ_tree.query(sp)[0] >= 0.10
        g, cur = [], 0
        for u in np.r_[unc, unc[:1]]:          # closed runs
            if u:
                cur += 1
            else:
                if cur:
                    g.append(cur * 0.05)
                cur = 0
        gaps[axes[k][0]] = sorted([round(x, 2) for x in g], reverse=True)[:5]
    res["slam_map"]["lane_surface_gaps_over_0.5m"] = {k: [x for x in v if x > 0.5] for k, v in gaps.items()}
    res["slam_map"]["lane_surface_longest_gaps_m"] = gaps
    json.dump(res, open(os.path.join(a.out, "check.json"), "w"), indent=1)

    # ---- figure
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axs = plt.subplots(1, 3, figsize=(16, 6.2), gridspec_kw={"width_ratios": [1.5, 1, 1]})
    ax = axs[0]
    ax.plot(cf[:, 0], cf[:, 1], ",", color="k", alpha=0.6)
    ax.plot([], [], "s", color="k", ms=3, label="SLAM map occupied cells (moved into F by the trajectory fit)")
    for nm, p in axes:
        ax.plot(p[:, 0], p[:, 1], "-", color="goldenrod", lw=0.8)
    ax.plot(surf_all[:, 0], surf_all[:, 1], ".", ms=0.6, color="tab:orange")
    ax.plot([], [], "-", color="goldenrod", label="duct axis")
    ax.plot([], [], ".", color="tab:orange", label="lane-facing duct surface (axis +- 0.2 m)")
    unc = cov >= 0.10
    ax.plot(surf_all[unc, 0], surf_all[unc, 1], ".", ms=3, color="tab:red", label="lane-facing surface with no map cell within 10 cm")
    if len(cross_xy):
        ax.plot(cross_xy[:, 0], cross_xy[:, 1], "mx", ms=6, label="2D lidar leak")
    ax.plot(seams[:, 0], seams[:, 1], "b^", ms=6, label="seam of each closed duct run")
    ax.set_aspect("equal")
    ax.legend(fontsize=7, loc="upper left")
    m_ = res["slam_map"]
    ax.set_title(f"SLAM map vs ducts: cells near a duct: median {m_['near_cells_dist_to_lane_surface_m']['median'] * 100:.1f} cm "
                 f"from the surface,\nsurface covered {m_['lane_surface_covered_within_0.10m_frac'] * 100:.0f} %; "
                 f"ICP would move it {m_['icp_correction']['dyaw_deg']:.2f} deg / {m_['icp_correction']['shift_at_track_centre_m'] * 100:.1f} cm",
                 fontsize=8)
    ax.set_xlim(dpts[:, 0].min() - 1.5, dpts[:, 0].max() + 1.5)
    ax.set_ylim(dpts[:, 1].min() - 1.5, dpts[:, 1].max() + 1.5)
    ax.grid(alpha=0.3)
    ax = axs[1]
    ax.hist((d3[on] - R_D) * 100, bins=60, color="tab:red", alpha=0.8)
    ax.set_xlabel("2D lidar hit: distance to the true tube surface [cm]")
    s2 = res["scan2d"]
    ax.set_title(f"2D lidar ({n} poses, noiseless hits): {s2['on_duct_frac_of_valid'] * 100:.1f} % of beams on a duct "
                 f"(per pose {s2['on_duct_frac_per_pose']['min'] * 100:.0f}-{s2['on_duct_frac_per_pose']['max'] * 100:.0f} %),\n"
                 f"{s2['leaks']} beams through a duct (holes)", fontsize=8)
    ax = axs[2]
    m3 = res["mid360"]
    bins = np.linspace(0, 8, 81)
    ax.hist(mp[mon, 2], bins=bins, color="goldenrod", alpha=0.8, label=f"on a duct ({m3['on_duct_frac'] * 100:.1f} %)")
    ax.hist(mp[rest_b, 2], bins=bins, color="tab:blue", alpha=0.6, label=f"beyond a duct, not floor ({m3['other_beyond_a_duct_frac'] * 100:.1f} %)")
    ax.hist(mp[rest_lane, 2], bins=bins, color="tab:green", alpha=0.6, label=f"in the lane, not floor ({m3['other_in_lane_frac'] * 100:.1f} %)")
    ax.axvline(0.4, color="k", ls="--", lw=0.8)
    ax.set_yscale("log")
    ax.set_xlabel("Mid-360 point height z [m] (floor points z < 3 cm left out)")
    ax.legend(fontsize=7)
    ax.set_title(f"Mid-360 ({m3['frames']} frames, {m3['points_per_frame_median']} pts each, floor {m3['floor_frac'] * 100:.0f} %), "
                 f"{m3['leak_test']['leaks']} points through a duct", fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(a.out, "fig_check.png"), dpi=90)
    print(json.dumps(res, indent=1)[:6000])


if __name__ == "__main__":
    main()
