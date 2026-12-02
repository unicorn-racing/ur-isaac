"""A terrain under a :class:`~unicorn_sim.worlds.track3d.geometry.Track3D` from a greyscale heightmap image, with the
ground under and beside the track carved to the track's surface.

The heightmap is scaled to ``size_m`` x ``size_m`` (centred on ``centre``) and ``height_m`` (image min -> 0, max ->
height_m), Gaussian-smoothed over ``smooth_m``. Where the terrain meets the track: under the track the ground is
``drop`` below the track surface, and over ``blend_m`` beside each edge it blends back to the land (smoothstep).
No heightmap ships with this code; any 8- or 16-bit greyscale image works.
"""
from __future__ import annotations

import numpy as np


class Heightfield:
    def __init__(self, image_path: str, size_m: float = 40.0, height_m: float = 1.5, centre=(0.0, 0.0),
                 smooth_m: float = 0.6, grid_m: float = 0.1):
        from PIL import Image
        from scipy.ndimage import gaussian_filter, zoom

        im = np.array(Image.open(image_path)).astype(float)
        if im.ndim == 3:
            im = im[..., 0]
        im = (im - im.min()) / max(np.ptp(im), 1e-9)
        n = int(round(size_m / grid_m)) + 1
        im = zoom(im, n / im.shape[0], order=1)[:n, :n]
        im = gaussian_filter(im, smooth_m / grid_m, mode="nearest")
        self.z = im * height_m                     # rows: y up the image -> +y (row 0 = max y)
        self.size, self.grid, self.n = size_m, grid_m, n
        self.x0, self.y0 = centre[0] - size_m / 2, centre[1] - size_m / 2

    def __call__(self, x, y):
        """Bilinear height at world (x, y) (arrays); outside the patch: the nearest edge value."""
        x, y = np.asarray(x, float), np.asarray(y, float)
        c = np.clip((x - self.x0) / self.grid, 0, self.n - 1.0001)
        r = np.clip((self.y0 + self.size - y) / self.grid, 0, self.n - 1.0001)
        c0, r0 = np.floor(c).astype(int), np.floor(r).astype(int)
        fc, fr = c - c0, r - r0
        z = self.z
        return ((1 - fr) * ((1 - fc) * z[r0, c0] + fc * z[r0, c0 + 1]) +
                fr * ((1 - fc) * z[r0 + 1, c0] + fc * z[r0 + 1, c0 + 1]))

    def carved_mesh(self, track, blend_m: float = 1.2, drop: float = 0.03, uv_tile_m: float = 2.0):
        """(vertices (V, 3), triangles (F, 3), uv (V, 2)) of the terrain with the track carved in."""
        from scipy.spatial import cKDTree

        ii, jj = np.meshgrid(np.arange(self.n), np.arange(self.n), indexing="ij")     # row, col
        X = self.x0 + jj * self.grid
        Y = self.y0 + self.size - ii * self.grid
        Z = self.z.copy()
        P = np.c_[X.ravel(), Y.ravel()]
        tree = cKDTree(track.xy)
        dist, idx = tree.query(P)
        o = ((P - track.xy[idx]) * track.nrm[idx]).sum(1)                              # signed lateral offset
        w2 = track.spec.width / 2
        oc = np.clip(o, -w2, w2)
        z_track = track.z_at(idx, oc) - drop
        a = np.clip((np.abs(o) - w2) / blend_m, 0.0, 1.0)
        a = a * a * (3 - 2 * a)                                                         # smoothstep
        near = dist < w2 + blend_m + 0.5
        zf = Z.ravel()
        zf[near] = (1 - a[near]) * z_track[near] + a[near] * zf[near]
        V = np.c_[P, zf]
        n = self.n
        q = (np.arange(n - 1)[:, None] * n + np.arange(n - 1)[None, :]).ravel()
        F = np.concatenate([np.c_[q, q + n, q + n + 1], np.c_[q, q + n + 1, q + 1]])
        uv = P / uv_tile_m
        return V, F.astype(np.int64), uv


__all__ = ["Heightfield"]
