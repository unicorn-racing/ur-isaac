"""Pure-numpy geometry of a static duct track: tube mesh (visual + ray-cast), capsule chain (collision), occupancy map.

The duct is a fabric tube of diameter D lying on the floor (axis at z = D/2), stiffened by hoops every ``hoop_spacing``.
Static variant: nothing moves. The visual tube bulges slightly outwards between hoop stations (``bulge``), so it reads
as a flex duct; the hoops themselves are dark rings (``rib_mesh``). The capsule chain approximates the tube for PhysX
(static colliders, radius D/2, axis on the duct centreline at z = D/2).
"""
from __future__ import annotations

import math

import numpy as np

from .layout import closed_polyline, resample


def _stations(points, closed: bool, spacing: float) -> np.ndarray:
    pts = closed_polyline(points) if closed else np.asarray(points, dtype=np.float64)
    st = np.array(resample(pts, spacing))
    if closed:
        st = st[:-1]
    # smooth tangent: central difference of positions (wrap when closed)
    xy = st[:, :2]
    if closed:
        d = np.roll(xy, -1, 0) - np.roll(xy, 1, 0)
    else:
        d = np.gradient(xy, axis=0)
    h = np.arctan2(d[:, 1], d[:, 0])
    return np.column_stack([xy, h])


def tube_mesh(points, closed: bool, diameter: float = 0.4, spacing: float = 0.05, n_around: int = 20,
              bulge: float = 0.008, bulge_period: float = 0.1, uv_tile: float = 0.04):
    """Triangle mesh of the tube surface. Returns (vertices (N, 3), triangles (M, 3), uv per face-vertex (M*3, 2))."""
    st = _stations(points, closed, spacing)
    n = len(st)
    r0 = 0.5 * diameter
    s = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(st[:, :2], axis=0).T))])
    # radius: r0 at the hoops (every bulge_period), r0 + bulge midway
    phase = (s / bulge_period) % 1.0
    r = r0 + bulge * np.sin(np.pi * phase) ** 2
    ang = np.linspace(0.0, 2.0 * np.pi, n_around, endpoint=False)
    nx, ny = -np.sin(st[:, 2]), np.cos(st[:, 2])         # left normal in the plane
    ca, sa = np.cos(ang), np.sin(ang)
    # point = centre + r (cos a * left + sin a * up), centre z = r0
    vx = st[:, 0:1] + r[:, None] * ca[None, :] * nx[:, None]
    vy = st[:, 1:2] + r[:, None] * ca[None, :] * ny[:, None]
    vz = r0 + r[:, None] * sa[None, :]
    verts = np.stack([vx, vy, vz], -1).reshape(-1, 3)
    rings = n if closed else n - 1
    i = np.arange(rings)[:, None]
    j = np.arange(n_around)[None, :]
    a = i * n_around + j
    b = i * n_around + (j + 1) % n_around
    c = ((i + 1) % n) * n_around + (j + 1) % n_around
    d = ((i + 1) % n) * n_around + j
    tris = np.concatenate([np.stack([a, b, c], -1).reshape(-1, 3), np.stack([a, c, d], -1).reshape(-1, 3)])
    # face-varying uv in metres / uv_tile (u around, v along); the seam column gets its own u = n_around
    s_end = s[-1] + (np.hypot(*(st[0, :2] - st[-1, :2])) if closed else 0.0)
    circ = 2.0 * np.pi * r0
    sv = np.append(s, s_end)
    ii = np.broadcast_to(i, (rings, n_around))
    jj = np.broadcast_to(j, (rings, n_around))
    u0, u1 = jj * circ / n_around / uv_tile, (jj + 1) * circ / n_around / uv_tile
    v0, v1 = sv[ii] / uv_tile, sv[ii + 1] / uv_tile
    uv_abc = np.stack([np.stack([u0, v0], -1), np.stack([u1, v0], -1), np.stack([u1, v1], -1)], -2).reshape(-1, 3, 2)
    uv_acd = np.stack([np.stack([u0, v0], -1), np.stack([u1, v1], -1), np.stack([u0, v1], -1)], -2).reshape(-1, 3, 2)
    uv = np.concatenate([uv_abc, uv_acd]).reshape(-1, 2)
    return verts.astype(np.float32), tris.astype(np.int32), uv.astype(np.float32)


def rib_mesh(points, closed: bool, diameter: float = 0.4, period: float = 0.1, width: float = 0.006,
             proud: float = 0.004, n_around: int = 20):
    """Thin dark bands (the hoops) every ``period`` along the duct, ``proud`` outside the hoop radius."""
    st = _stations(points, closed, period)
    r = 0.5 * diameter + proud
    ang = np.linspace(0.0, 2.0 * np.pi, n_around, endpoint=False)
    ca, sa = np.cos(ang), np.sin(ang)
    verts, tris = [], []
    for k, (x, y, h) in enumerate(st):
        tx, ty, nx, ny = math.cos(h), math.sin(h), -math.sin(h), math.cos(h)
        for off in (-0.5 * width, 0.5 * width):
            verts.append(np.stack([x + off * tx + r * ca * nx, y + off * ty + r * ca * ny, 0.5 * diameter + r * sa], -1))
        base = 2 * k * n_around
        j = np.arange(n_around)
        a, b = base + j, base + (j + 1) % n_around
        c, d = b + n_around, a + n_around
        tris.append(np.concatenate([np.stack([a, b, c], -1), np.stack([a, c, d], -1)]))
    return np.concatenate(verts).astype(np.float32), np.concatenate(tris).astype(np.int32)


def capsule_chain(points, closed: bool, diameter: float = 0.4, seg_len: float = 0.3):
    """Capsules along the centreline: list of (cx, cy, cz, yaw, half_height, radius) with axis X rotated by yaw."""
    pts = closed_polyline(points) if closed else np.asarray(points, dtype=np.float64)
    st = np.array(resample(pts, seg_len))[:, :2]
    out = []
    r = 0.5 * diameter
    for p, q in zip(st[:-1], st[1:]):
        L = float(np.hypot(*(q - p)))
        if L < 1e-6:
            continue
        m = 0.5 * (p + q)
        out.append((float(m[0]), float(m[1]), r, math.atan2(q[1] - p[1], q[0] - p[0]), 0.5 * L, r))
    return out


def rasterize(runs: list[dict], diameter: float, resolution: float = 0.05, margin: float = 3.0, extent=None):
    """Occupancy of the duct footprints (cells whose centre is within D/2 of a duct axis).

    Returns (occupied (H, W) bool, row 0 at the bottom; origin (x0, y0))."""
    segs = []
    for r in runs:
        p = closed_polyline(r["points"]) if r.get("closed") else np.asarray(r["points"], dtype=np.float64)
        st = np.array(resample(p, 0.05))[:, :2]
        segs.append(np.stack([st[:-1], st[1:]], 1))
    segs = np.concatenate(segs)
    allp = segs.reshape(-1, 2)
    if extent is None:
        x0, y0 = allp.min(0) - margin
        x1, y1 = allp.max(0) + margin
    else:
        x0, x1, y0, y1 = extent
    W = int(math.ceil((x1 - x0) / resolution))
    H = int(math.ceil((y1 - y0) / resolution))
    xs = x0 + (np.arange(W) + 0.5) * resolution
    ys = y0 + (np.arange(H) + 0.5) * resolution
    from scipy.spatial import cKDTree

    tree = cKDTree(allp)          # stations every 5 cm: the footprint edge is within 0.3 mm of the true one
    gx, gy = np.meshgrid(xs, ys)
    dist, _ = tree.query(np.column_stack([gx.ravel(), gy.ravel()]), distance_upper_bound=diameter)
    occ = (dist <= 0.5 * diameter).reshape(H, W)
    return occ, (float(x0), float(y0))


def write_map(path_noext: str, occ: np.ndarray, origin, resolution: float, unknown_outside: np.ndarray | None = None) -> str:
    """map_server yaml + png (0 = occupied, 254 = free, 205 = unknown). Returns the yaml path."""
    from PIL import Image
    import os

    img = np.full(occ.shape, 254, np.uint8)
    if unknown_outside is not None:
        img[unknown_outside] = 205
    img[occ] = 0
    Image.fromarray(img[::-1]).save(path_noext + ".png")
    with open(path_noext + ".yaml", "w") as f:
        f.write(f"image: {os.path.basename(path_noext)}.png\nmode: trinary\nresolution: {resolution}\n"
                f"origin: [{origin[0]:.4f}, {origin[1]:.4f}, 0.0]\nnegate: 0\noccupied_thresh: 0.65\nfree_thresh: 0.196\n")
    return path_noext + ".yaml"
