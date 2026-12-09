"""SLAM map (slam_node /slam/write_map: <stem>.pgm/.yaml/.pbstream) -> the stack's map folder (<name>.png/.yaml/.pbstream).

    python -I scripts/fullstack/make_stack_map.py <b_map>/<stem> <c_map>/<name> [--clean auto|none|component|layout]
        [--layout ur_isaac/worlds/duct/layouts/hall_oval_v1.yaml --start-F x,y,yaw]

Why: the global planner (unicorn-globalplan, saved-map mode) reads ``<map-dir>/<name>.png`` (hard-coded), and treats every
non-zero pixel as track (unknown 205 too), so the car's "map editor" step is needed: the lane only.

Clean-up levels (the one used is written to ``<name>/map_clean.json``):
  none       pgm -> png, values kept (0 occupied, 205 unknown, 254 free).
  component  255 on the free cells (254) of the 4-connected free region that holds the map origin (the mapping run's
             start pose), 0 elsewhere. Valid when that region is closed by occupied cells (the ducts form two closed
             boundaries at laser height): then it is exactly the lane as the lidar saw it.
  layout     as component, and also 0 outside the layout's outer duct and inside its inner duct (the true duct axes, moved
             into the SLAM frame with T(start)^-1): only if the region leaks (an open duct boundary in the SLAM map).
  auto       component if the region is closed (does not touch unknown cells or the image border), else layout.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import sys

import numpy as np
import yaml
from PIL import Image
from scipy import ndimage

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))


def read_map(stem: str):
    y = yaml.safe_load(open(stem + ".yaml"))
    img = np.array(Image.open(os.path.join(os.path.dirname(stem + ".yaml"), y["image"])))
    return y, img


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src", help="slam_node output stem (without extension)")
    ap.add_argument("dst", help="map folder; its basename is the map name")
    ap.add_argument("--clean", default="auto", choices=["auto", "none", "component", "layout"])
    ap.add_argument("--layout", default="")
    ap.add_argument("--max-hole", type=float, default=1.0, help="fill enclosed non-free patches smaller than this [m2]")
    ap.add_argument("--start-F", default="", help="x,y,yaw of the mapping start in the hall frame F (the SLAM map origin)")
    a = ap.parse_args()
    name = os.path.basename(a.dst.rstrip("/"))
    os.makedirs(a.dst, exist_ok=True)
    y, img = read_map(a.src)
    res = float(y["resolution"])
    ox, oy = float(y["origin"][0]), float(y["origin"][1])
    H, W = img.shape
    # pixel of the map origin (0, 0): column from the left, row from the top
    c0 = int(math.floor((0.0 - ox) / res))
    r0 = H - 1 - int(math.floor((0.0 - oy) / res))
    free = img >= 250
    lab, n = ndimage.label(free)
    comp = lab == lab[r0, c0] if lab[r0, c0] > 0 else np.zeros_like(free)
    unknown = (img > 100) & (img < 250)
    touches_unknown = bool((ndimage.binary_dilation(comp) & unknown).any())
    touches_border = bool(comp[0].any() or comp[-1].any() or comp[:, 0].any() or comp[:, -1].any())
    closed = bool(comp.any()) and not touches_unknown and not touches_border
    info = {"src": a.src, "dst": a.dst, "size_px": [W, H], "resolution": res, "origin": [ox, oy],
            "origin_pixel": [c0, r0], "origin_is_free": bool(lab[r0, c0] > 0), "free_components": int(n),
            "origin_component_cells": int(comp.sum()), "origin_component_area_m2": float(comp.sum() * res * res),
            "component_closed": closed, "touches_unknown": touches_unknown, "touches_border": touches_border}
    level = a.clean if a.clean != "auto" else ("component" if closed else "layout")
    if level == "none":
        out = img.copy()
    else:
        keep = comp.copy()
        if level == "layout":
            if not (a.layout and a.start_F):
                raise SystemExit("--clean layout needs --layout and --start-F")
            from matplotlib.path import Path as MPath

            from ur_isaac.worlds.duct.layout import load_layout

            lay = load_layout(a.layout)
            sx, sy, syaw = (float(v) for v in a.start_F.split(","))
            c, s = math.cos(-syaw), math.sin(-syaw)
            xs = ox + (np.arange(W) + 0.5) * res
            ys = oy + (H - 1 - np.arange(H) + 0.5) * res
            gx, gy = np.meshgrid(xs, ys)
            pts = np.column_stack([gx.ravel(), gy.ravel()])
            polys = {}
            for r in lay.runs_hall():
                p = np.asarray(r["points"]) - [sx, sy]
                polys[r["name"]] = MPath(np.column_stack([c * p[:, 0] - s * p[:, 1], s * p[:, 0] + c * p[:, 1]]))
            inside_outer = polys["outer"].contains_points(pts).reshape(H, W)
            inside_inner = polys["inner"].contains_points(pts).reshape(H, W)
            lane = inside_outer & ~inside_inner
            # the free cells inside the lane polygon, then the component holding the origin
            lab2, _ = ndimage.label(free & lane)
            keep = lab2 == lab2[r0, c0] if lab2[r0, c0] > 0 else free & lane
            info["layout_mask_cells_removed"] = int((comp & ~lane).sum())
        # the car's map editor also removes specks: fill holes (unseen or noise cells) smaller than --max-hole inside the lane
        holes = ndimage.binary_fill_holes(keep) & ~keep
        hl, nh = ndimage.label(holes)
        sizes = ndimage.sum(holes, hl, range(1, nh + 1)) * res * res
        small = np.isin(hl, 1 + np.flatnonzero(sizes < a.max_hole))
        keep = keep | small
        info["holes_filled"] = int((sizes < a.max_hole).sum())
        info["holes_kept_m2"] = [round(float(v), 2) for v in sizes[sizes >= a.max_hole]]
        out = np.where(keep, 255, 0).astype(np.uint8)
        info["kept_cells"] = int(keep.sum())
    info["clean"] = level
    Image.fromarray(out).save(os.path.join(a.dst, f"{name}.png"))
    y2 = dict(y)
    y2["image"] = f"{name}.png"
    with open(os.path.join(a.dst, f"{name}.yaml"), "w") as f:
        yaml.safe_dump(y2, f, sort_keys=False)
    if os.path.isfile(a.src + ".pbstream"):
        shutil.copy2(a.src + ".pbstream", os.path.join(a.dst, f"{name}.pbstream"))
        info["pbstream"] = True
    json.dump(info, open(os.path.join(a.dst, "map_clean.json"), "w"), indent=1)
    print(json.dumps(info, indent=1))


if __name__ == "__main__":
    main()
