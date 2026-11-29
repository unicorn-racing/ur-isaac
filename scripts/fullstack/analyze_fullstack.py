"""Lap table, top-view figure and lap GIF of the full-stack runs (run_fullstack.sh race outputs).

    python -I scripts/fullstack/analyze_fullstack.py <results> --runs d_race d_race2 d_race3 --map-run a_map --layout hall_oval_v1

Laps from the truth trace (trace.csv, F): crossings of the layout's start line (centre-line index wraps), standing start
dropped from the lap list. Per lap: time, contacts (sim rising edges in that lap, from sim_summary.json), smallest
body-outline clearance to a duct surface (RacingSim footprint x -0.08..0.44 m, half width 0.15 m). Localization error:
odom_est_truth.csv (SLAM /car_state/odom vs /sim/truth/odom), SE2 fit of the SLAM frame onto F, then RMSE/p95/max.
Outputs in <results>: laps.md, laps.json, fig_topview.png, gif_lap.gif.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from unicorn_sim.worlds.duct.layout import load_layout  # noqa: E402

FOOT_X = np.array([-0.08, 0.44, 0.44, -0.08, 0.18, 0.18, 0.44, -0.08])
FOOT_Y = np.array([-0.15, -0.15, 0.15, 0.15, -0.15, 0.15, 0.0, 0.0])


def clearance(t: pd.DataFrame, tree) -> np.ndarray:
    c, s = np.cos(t.yaw.values)[:, None], np.sin(t.yaw.values)[:, None]
    px = t.x.values[:, None] + c * FOOT_X - s * FOOT_Y
    py = t.y.values[:, None] + s * FOOT_X + c * FOOT_Y
    return tree.query(np.column_stack([px.ravel(), py.ravel()]))[0].reshape(px.shape).min(1) - 0.2


def se2_fit(A, B):
    ma, mb = A.mean(0), B.mean(0)
    U, _, Vt = np.linalg.svd((A - ma).T @ (B - mb))
    R = Vt.T @ U.T
    if np.linalg.det(R) < 0:
        Vt[1] *= -1
        R = Vt.T @ U.T
    return R, mb - R @ ma


def loc_error(path):
    if not os.path.isfile(path):
        return None
    d = pd.read_csv(path)
    e, t = d[d.topic == "est"].sort_values("stamp"), d[d.topic == "truth"].sort_values("stamp")
    if len(e) < 10 or len(t) < 10:
        return None
    ti = np.clip(np.searchsorted(t.stamp.values, e.stamp.values), 0, len(t) - 1)
    T = t.iloc[ti]
    ok = np.abs(T.stamp.values - e.stamp.values) < 0.02
    A, B = e[["x", "y"]].values[ok], T[["x", "y"]].values[ok]
    R, tt = se2_fit(A, B)
    err = np.linalg.norm((R @ A.T).T + tt - B, axis=1)
    return {"n": int(len(err)), "rmse_m": float(np.sqrt((err ** 2).mean())), "p95_m": float(np.percentile(err, 95)),
            "max_m": float(err.max()), "slam_frame_yaw_deg": float(math.degrees(math.atan2(R[1, 0], R[0, 0]))),
            "slam_frame_origin_F": tt.round(3).tolist()}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("results")
    ap.add_argument("--runs", nargs="+", default=["d_race", "d_race2", "d_race3"])
    ap.add_argument("--map-run", default="a_map")
    ap.add_argument("--layout", default="hall_oval_v1")
    ap.add_argument("--gif-run", default="", help="run for the lap GIF (default: the last of --runs)")
    ap.add_argument("--gif-lap", type=int, default=2)
    ap.add_argument("--speed-scale", default="0.4", help="the races' speed scale, for the figure legend")
    ap.add_argument("--gif-speedup", type=float, default=2.2)
    a = ap.parse_args()
    from scipy.spatial import cKDTree

    lay = load_layout(a.layout)
    runs_F = lay.runs_hall()
    duct = np.concatenate([np.concatenate([np.linspace(p[i], p[i + 1], 20, endpoint=False) for i in range(len(p) - 1)])
                           for p in (np.asarray(r["points"]) for r in runs_F)])
    tree = cKDTree(duct)
    cl = lay.centerline_hall()
    ctree = cKDTree(cl)
    out = {"layout": lay.describe(), "runs": {}}
    rows = []
    traces = {}
    for run in [a.map_run] + a.runs:
        d = os.path.join(a.results, run)
        t = pd.read_csv(os.path.join(d, "trace.csv"))
        S = json.load(open(os.path.join(d, "sim_summary.json")))
        sc = json.load(open(os.path.join(d, "scenario.json"))) if os.path.isfile(os.path.join(d, "scenario.json")) else {}
        t["clear"] = clearance(t, tree)
        idx = ctree.query(np.column_stack([t.x, t.y]))[1]
        n = len(cl)
        fwd = np.flatnonzero((idx[:-1] > 0.8 * n) & (idx[1:] < 0.2 * n)) + 1
        bwd = np.flatnonzero((idx[:-1] < 0.2 * n) & (idx[1:] > 0.8 * n)) + 1   # driving the track the other way round
        wrap = fwd if len(fwd) >= len(bwd) else bwd
        moving = np.flatnonzero(t.vx.values > 0.2)
        t_move = float(t.t.values[moving[0]]) if len(moving) else 0.0
        cont = np.asarray(S.get("wall_contact_times", []), float)
        laps = []
        bounds = list(wrap)
        for i in range(len(bounds) - 1):
            seg = t.iloc[bounds[i]:bounds[i + 1]]
            t0, t1 = float(seg.t.iloc[0]), float(seg.t.iloc[-1])
            laps.append({"lap": i + 1, "t_start": round(t0, 2), "time_s": round(float(t.t.values[bounds[i + 1]] - t.t.values[bounds[i]]), 2),
                         "contacts": int(((cont >= t0) & (cont < t1)).sum()), "min_clear_m": round(float(seg.clear.min()), 3),
                         "v_mean": round(float(seg.vx.mean()), 2), "v_max": round(float(seg.vx.max()), 2)})
        first = t.iloc[:bounds[0]] if bounds else t
        info = {"rtf": round(S["rtf"], 4), "late_steps": S["late_steps"], "sim_s": round(S["sim_seconds"], 1),
                "distance_m": round(S["distance_m"], 1), "contacts_total": int(len(cont)), "contact_times": cont.tolist(),
                "t_first_move": round(t_move, 2), "first_partial_lap": {"t_end": round(float(first.t.iloc[-1]), 2),
                "contacts": int((cont < float(first.t.iloc[-1])).sum()), "min_clear_m": round(float(first.clear.min()), 3)},
                "laps": laps, "stack_lap_times_s": sc.get("lap_times_s"), "stack_mean_abs_d": sc.get("mean_abs_d"),
                "stack_max_abs_d": sc.get("max_abs_d"), "state_time_s": sc.get("state_time_s"),
                "localization": loc_error(os.path.join(d, "odom_est_truth.csv"))}
        # longest run of consecutive contact-free full laps
        best = cur = 0
        for lp in laps:
            cur = cur + 1 if lp["contacts"] == 0 else 0
            best = max(best, cur)
        info["max_consecutive_clean_laps"] = best
        out["runs"][run] = info
        traces[run] = t
    json.dump(out, open(os.path.join(a.results, "laps.json"), "w"), indent=1)
    L = ["# Laps (truth trace, F; contacts = sim rising edges of the body within 5 cm of a duct footprint)", "",
         "| run | RTF | late steps | first partial lap (standing start): contacts / min clear [m] | full laps: time [s] (contacts, min clear m) | max consecutive clean laps | SLAM loc. RMSE / p95 / max [m] |",
         "|---|---|---|---|---|---|---|"]
    for run, i in out["runs"].items():
        lp = "; ".join(f"{x['time_s']} ({x['contacts']}, {x['min_clear_m']})" for x in i["laps"]) or "-"
        lo = i["localization"]
        los = f"{lo['rmse_m']:.3f} / {lo['p95_m']:.3f} / {lo['max_m']:.3f}" if lo else "-"
        L.append(f"| {run} | {i['rtf']} | {i['late_steps']} | {i['first_partial_lap']['contacts']} / {i['first_partial_lap']['min_clear_m']} | {lp} | {i['max_consecutive_clean_laps']} | {los} |")
    L += ["", "Contact times (sim s): " + "; ".join(f"{r}: {i['contact_times']}" for r, i in out["runs"].items())]
    open(os.path.join(a.results, "laps.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))

    # ---- figure
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "duct"))
    from make_oval_layout import HALLS, hall_slice

    if lay.hall in HALLS:
        pts, lab = hall_slice(HALLS[lay.hall][1])
    else:                       # room worlds (room_i104): walls, pillars and furniture boxes from <assets>/<world>/*.json
        from unicorn_sim import paths as _p
        pts, lab = [], []
        d_ = os.path.join(_p.assets_root(), lay.hall)
        sp = json.load(open(os.path.join(d_, f"{lay.hall}_spec.json")))
        poly = np.vstack([sp["polygon"], sp["polygon"][:1]])
        for a_, b_ in zip(poly[:-1], poly[1:]):
            t_ = np.linspace(0, 1, max(2, int(np.hypot(*(b_ - a_)) / 0.02)))[:, None]
            pts.append(a_ + t_ * (b_ - a_)); lab += ["wall"] * len(t_)
        boxes = [("pilaster", pl["box"]) for pl in sp.get("pillars", [])]
        of = os.path.join(d_, f"{lay.hall}_objects.json")
        if os.path.isfile(of):
            for o in json.load(open(of))["objects"]:
                (cx_, cy_), (w_, h_) = o["center"], o["size"][:2]
                boxes.append(("object", [cx_ - w_ / 2, cx_ + w_ / 2, cy_ - h_ / 2, cy_ + h_ / 2]))
        for nm_, (x0_, x1_, y0_, y1_) in boxes:
            q = np.array([[x0_, y0_], [x1_, y0_], [x1_, y1_], [x0_, y1_], [x0_, y0_]])
            for a_, b_ in zip(q[:-1], q[1:]):
                t_ = np.linspace(0, 1, max(2, int(np.hypot(*(b_ - a_)) / 0.02)))[:, None]
                pts.append(a_ + t_ * (b_ - a_)); lab += [nm_] * len(t_)
        pts, lab = np.vstack(pts), np.array(lab)
    fig, axs = plt.subplots(1, 2, figsize=(13, 7.2), gridspec_kw={"width_ratios": [1.0, 1.25]})
    ax = axs[0]
    for nme, col in (("wall", "0.45"), ("curtain", "0.65"), ("object", "tab:green"), ("stage", "tab:purple"),
                     ("pilaster", "0.3"), ("door", "tab:brown")):
        m = lab == nme
        if m.any():
            ax.plot(pts[m, 0], pts[m, 1], ".", ms=0.5, color=col, label=nme)
    for r in runs_F:
        p = np.asarray(r["points"])
        ax.plot(p[:, 0], p[:, 1], "-", color="goldenrod", lw=2.5)
    ax.plot([], [], "-", color="goldenrod", lw=2.5, label=f"ducts (Ø{lay.diameter:.1f} m)")
    sx, sy, syaw = lay.start_pose()
    ax.arrow(sx, sy, 1.0 * math.cos(syaw), 1.0 * math.sin(syaw), width=0.15, color="r", zorder=5)
    ax.set_aspect("equal")
    ax.set_title(f"{lay.hall} + duct track {lay.name}", fontsize=9)
    ax.legend(fontsize=7, markerscale=10, loc="upper left")
    ax.set_xlabel("x F [m]")
    ax.set_ylabel("y F [m]")
    ax.grid(alpha=0.3)
    ax = axs[1]
    for r in runs_F:
        p = np.asarray(r["points"])
        ax.fill(p[:, 0], p[:, 1], fill=False, ec="goldenrod", lw=7, alpha=0.6)
    cols = {a.map_run: "0.5"}
    cmap = plt.get_cmap("tab10")
    for k, run in enumerate(a.runs):
        cols[run] = cmap(k)
    for run, t in traces.items():
        i = out["runs"][run]
        lbl = (f"{run}: mapping drive (map_drive, 1.2 m/s)" if run == a.map_run and run not in a.runs else
               f"{run}: stack x{a.speed_scale}, laps {', '.join(str(x['time_s']) for x in i['laps'])} s")
        ax.plot(t.x, t.y, "-", color=cols[run], lw=0.7, alpha=0.8, label=lbl)
        ct = np.asarray(i["contact_times"])
        if len(ct):
            j = np.searchsorted(t.t.values, ct).clip(0, len(t) - 1)
            ax.plot(t.x.values[j], t.y.values[j], "x", color=cols[run], ms=8, mew=2)
    ax.plot([], [], "kx", ms=8, mew=2, label="sim contact (body within 5 cm of a duct)")
    t0 = traces[a.runs[-1]].iloc[0]   # the race's own start (the layout's start may face the other way)
    ax.arrow(t0.x, t0.y, 0.8 * math.cos(t0.yaw), 0.8 * math.sin(t0.yaw), width=0.1, color="r", zorder=5)
    ax.set_aspect("equal")
    ax.legend(fontsize=7, loc="center")
    ax.set_title("driven paths (truth, F)", fontsize=9)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(a.results, "fig_topview.png"), dpi=110)

    # ---- GIF: one lap of the gif run, top view of the track, speeded up
    from PIL import Image

    a.gif_run = a.gif_run or a.runs[-1]
    t = traces[a.gif_run]
    lps = [x for x in out["runs"][a.gif_run]["laps"] if x["lap"] == a.gif_lap]
    if not lps:                                   # no full lap (e.g. the car stopped against a duct): table and figure only
        print(f"[analyze] {a.gif_run} has no full lap {a.gif_lap}: no GIF")
        return
    lp = lps[0]
    t0, t1 = lp["t_start"], lp["t_start"] + lp["time_s"]
    seg = t[(t.t >= t0) & (t.t <= t1)]
    fps = 10
    n = int(lp["time_s"] / a.gif_speedup * fps)
    frames = []
    fig, ax = plt.subplots(figsize=(6.4, 5.2), dpi=100)
    allx = np.concatenate([np.asarray(r["points"])[:, 0] for r in runs_F])
    ally = np.concatenate([np.asarray(r["points"])[:, 1] for r in runs_F])
    for k in range(n):
        tk = t0 + k * a.gif_speedup / fps
        ax.clear()
        for r in runs_F:
            p = np.asarray(r["points"])
            ax.fill(p[:, 0], p[:, 1], fill=False, ec="goldenrod", lw=6)
        past = seg[seg.t <= tk]
        ax.plot(past.x, past.y, "-", color="tab:blue", lw=1.2)
        r = seg.iloc[min(len(seg) - 1, len(past))]
        c, s_ = math.cos(r.yaw), math.sin(r.yaw)
        ox = np.array([-0.08, 0.44, 0.44, -0.08, -0.08]); oy = np.array([-0.15, -0.15, 0.15, 0.15, -0.15])
        ax.fill(r.x + c * ox - s_ * oy, r.y + s_ * ox + c * oy, color="tab:red")
        ax.set_xlim(allx.min() - 0.5, allx.max() + 0.5)
        ax.set_ylim(ally.min() - 0.5, ally.max() + 0.5)
        ax.set_aspect("equal")
        ax.set_xticks([]); ax.set_yticks([])
        ax.set_title(f"unicorn-rs on SLAM localization, x0.4: {a.gif_run} lap {a.gif_lap} ({lp['time_s']} s)\n"
                     f"t = {tk - t0:5.1f} s   v = {r.vx:.2f} m/s   ({a.gif_speedup:g}x)", fontsize=9)
        fig.canvas.draw()
        frames.append(Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3]).convert("P", palette=Image.ADAPTIVE, colors=32))
    frames[0].save(os.path.join(a.results, "gif_lap.gif"), save_all=True, append_images=frames[1:], duration=int(1000 / fps), loop=0)
    print("gif frames", len(frames), "size", os.path.getsize(os.path.join(a.results, "gif_lap.gif")))


if __name__ == "__main__":
    main()
