"""The duct layout as a map in the SLAM frame of a mapping run that starts at the layout's start pose (fallback / reference).

    python -I scripts/fullstack/make_truth_map.py --layout hall_oval_v1 --out <dir>/<name> [--res 0.05]

Writes <dir>/<name>/<name>.png/.yaml in the stack's cleaned form (255 = the lane between the ducts, 0 elsewhere) and
<name>_raw.png (0 duct footprint, 254 lane, 205 elsewhere) in the frame T(start)^-1 (origin = the car's start pose, x
along its heading): what a perfect mapping run would give. Used to dry-run the raceline tool and to check the SLAM map.
"""
from __future__ import annotations

import argparse
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from ur_isaac.worlds.duct.geometry import rasterize, write_map  # noqa: E402
from ur_isaac.worlds.duct.layout import load_layout  # noqa: E402


def to_start_frame(lay, pts):
    sx, sy, syaw = lay.start_pose()
    c, s = math.cos(-syaw), math.sin(-syaw)
    p = np.asarray(pts) - [sx, sy]
    return np.column_stack([c * p[:, 0] - s * p[:, 1], s * p[:, 0] + c * p[:, 1]])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--layout", default="hall_oval_v1")
    ap.add_argument("--out", required=True)
    ap.add_argument("--res", type=float, default=0.05)
    a = ap.parse_args()
    lay = load_layout(a.layout)
    runs = [dict(r, points=to_start_frame(lay, r["points"]).tolist()) for r in lay.runs_hall()]
    occ, origin = rasterize(runs, lay.diameter, a.res, margin=2.0)
    H, W = occ.shape
    from matplotlib.path import Path as MPath

    xs = origin[0] + (np.arange(W) + 0.5) * a.res
    ys = origin[1] + (np.arange(H) + 0.5) * a.res
    gx, gy = np.meshgrid(xs, ys)
    pts = np.column_stack([gx.ravel(), gy.ravel()])
    named = {r["name"]: MPath(np.asarray(r["points"])) for r in runs}
    lane = (named["outer"].contains_points(pts) & ~named["inner"].contains_points(pts)).reshape(H, W) & ~occ
    name = os.path.basename(a.out.rstrip("/"))
    os.makedirs(a.out, exist_ok=True)
    write_map(os.path.join(a.out, name + "_raw"), occ, origin, a.res, unknown_outside=~lane & ~occ)
    from PIL import Image

    Image.fromarray(np.where(lane, 255, 0).astype(np.uint8)[::-1]).save(os.path.join(a.out, name + ".png"))
    with open(os.path.join(a.out, name + ".yaml"), "w") as f:
        f.write(f"image: {name}.png\nmode: trinary\nresolution: {a.res}\norigin: [{origin[0]:.4f}, {origin[1]:.4f}, 0.0]\n"
                f"negate: 0\noccupied_thresh: 0.65\nfree_thresh: 0.196\n")
    print(f"{a.out}: {W}x{H} px, lane {lane.sum() * a.res ** 2:.1f} m2, start frame = layout start {lay.start_pose()}")


if __name__ == "__main__":
    main()
