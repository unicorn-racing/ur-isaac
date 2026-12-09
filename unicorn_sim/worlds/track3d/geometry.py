"""A closed 3D race track for 1/10 cars: a ribbon over a flat floor with smooth hills (rollers and long climbs) and
banked turns, after the RoboRacer "going 3D" teaser (roboracer.ai/3d: width 1.8 m, rollers up to 0.45 m, banking up
to ~29 deg; the teaser's values are drawn for show, the defaults here are gentler so a car can lap it slowly).

Pure numpy. The track is defined by

* a closed centre line in the floor plane: a periodic spline through control points, resampled every ``ds`` m;
* the height of the centre line above the floor, ``h(s)``: Gaussian rollers and raised-cosine hills placed by arc
  length;
* the bank angle ``phi(s)``: follows the (smoothed) curvature, the outside of each turn lifted, the inside edge kept
  at the height ``h(s)`` (as in the teaser: the inside stays on the floor);
* the width.

Surface height ``z(s, o)`` at arc length ``s`` and lateral offset ``o`` (left of the centre line positive):
``base + h(s) + tan|phi| * (w/2 + sign(phi) * o)``, ``phi > 0`` = a left turn (centre of the turn on the left),
which lifts the right (outside) edge. The mesh is the top surface plus vertical skirts down to the floor.
"""
from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field

import numpy as np

# A loop about 22 m x 13 m (75 m long): a long main straight, a banked hairpin, a back section with an S, a sweeping
# banked turn. Control points of the periodic spline, in metres, counter-clockwise.
DEFAULT_POINTS = [(0.0, 0.0), (8.0, 0.0), (14.0, 0.3), (18.5, 2.0), (20.0, 5.5), (18.0, 9.0), (14.0, 9.5),
                  (11.0, 7.5), (8.0, 6.5), (5.0, 8.5), (2.0, 11.5), (-2.5, 11.0), (-4.5, 7.0), (-4.0, 2.5)]


@dataclass
class Track3DSpec:
    points: list = field(default_factory=lambda: list(DEFAULT_POINTS))
    width: float = 1.8
    ds: float = 0.05
    base: float = 0.02
    """Height of the flat track above the floor [m] (a thin mat: keeps the surface off the floor plane)."""
    # rollers: (s centre as a fraction of the length, height [m], half width sigma [m])
    rollers: list = field(default_factory=lambda: [(0.075, 0.18, 0.8), (0.105, 0.22, 0.8), (0.135, 0.18, 0.8)])
    # hills: (s centre fraction, height [m], length [m]) raised cosine, smooth climb and descent
    hills: list = field(default_factory=lambda: [(0.52, 0.60, 9.0), (0.80, 0.35, 6.0)])
    bank_max_deg: float = 18.0
    """Bank at the tightest curvature [deg]."""
    bank_kappa_full: float = 0.25
    """Curvature scale [1/m] of the bank: bank = bank_max * tanh(kappa / bank_kappa_full) (76 % of bank_max at a
    radius of 4 m)."""
    bank_smooth_m: float = 3.0
    """Length of the moving average on the curvature before it sets the bank [m] (easing in and out of turns)."""
    flat_start_m: float = 3.0
    """Length kept flat (no hill, no bank) on both sides of s = 0, where the car starts [m]."""


def _periodic_spline(points: np.ndarray, n: int) -> np.ndarray:
    """Closed Catmull-Rom (centripetal) curve through ``points``, ``n`` samples per segment."""
    P = np.asarray(points, float)
    m = len(P)
    out = []
    for i in range(m):
        p0, p1, p2, p3 = P[(i - 1) % m], P[i], P[(i + 1) % m], P[(i + 2) % m]

        def tj(ti, a, b):
            return ti + np.linalg.norm(b - a) ** 0.5

        t0 = 0.0
        t1 = tj(t0, p0, p1)
        t2 = tj(t1, p1, p2)
        t3 = tj(t2, p2, p3)
        for t in np.linspace(t1, t2, n, endpoint=False):
            a1 = (t1 - t) / (t1 - t0) * p0 + (t - t0) / (t1 - t0) * p1
            a2 = (t2 - t) / (t2 - t1) * p1 + (t - t1) / (t2 - t1) * p2
            a3 = (t3 - t) / (t3 - t2) * p2 + (t - t2) / (t3 - t2) * p3
            b1 = (t2 - t) / (t2 - t0) * a1 + (t - t0) / (t2 - t0) * a2
            b2 = (t3 - t) / (t3 - t1) * a2 + (t - t1) / (t3 - t1) * a3
            out.append((t2 - t) / (t2 - t1) * b1 + (t - t1) / (t2 - t1) * b2)
    return np.array(out)


def _resample_closed(xy: np.ndarray, step: float) -> np.ndarray:
    seg = np.linalg.norm(np.diff(np.vstack([xy, xy[:1]]), axis=0), axis=1)
    s = np.r_[0.0, np.cumsum(seg)]
    L = s[-1]
    n = int(round(L / step))
    t = np.linspace(0.0, L, n, endpoint=False)
    closed = np.vstack([xy, xy[:1]])
    return np.stack([np.interp(t, s, closed[:, 0]), np.interp(t, s, closed[:, 1])], 1)


def _circ_smooth(x: np.ndarray, n: int) -> np.ndarray:
    if n <= 1:
        return x
    k = np.ones(n) / n
    xx = np.r_[x[-n:], x, x[:n]]
    return np.convolve(xx, k, "same")[n:-n]


class Track3D:
    """The sampled track: centre line ``xy`` (N, 2), arc length ``s``, heading ``psi``, curvature ``kappa``, left
    normal ``nrm``, centre height ``h``, bank ``phi`` [rad] (> 0: left turn, right edge up)."""

    def __init__(self, spec: Track3DSpec | None = None, ground=None, ground_smooth_m: float = 4.0):
        """``ground``: optional ``fn(x, y) -> z`` (arrays) of a terrain under the track; the centre line then follows
        it, low-passed along the track over ``ground_smooth_m`` (so the road is smoother than the land), and the
        rollers and hills of the spec are added on top."""
        self.spec = spec = spec or Track3DSpec()
        xy = _resample_closed(_periodic_spline(np.array(spec.points), 60), spec.ds)
        # the resampling is piecewise linear: smooth (1 m window, twice) so the curvature, and with it the bank, is
        # smooth, then resample evenly again
        w = max(1, int(round(1.0 / spec.ds)))
        for _ in range(2):
            xy = np.stack([_circ_smooth(xy[:, 0], w), _circ_smooth(xy[:, 1], w)], 1)
        xy = _resample_closed(xy, spec.ds)
        self.xy = xy
        n = len(xy)
        self.ds = spec.ds
        self.length = n * spec.ds
        self.s = np.arange(n) * spec.ds
        d = (np.roll(xy, -1, 0) - np.roll(xy, 1, 0)) / (2 * spec.ds)
        dd = (np.roll(xy, -1, 0) - 2 * xy + np.roll(xy, 1, 0)) / spec.ds ** 2
        sp = np.linalg.norm(d, axis=1)
        self.psi = np.arctan2(d[:, 1], d[:, 0])
        self.kappa = (d[:, 0] * dd[:, 1] - d[:, 1] * dd[:, 0]) / sp ** 3
        self.nrm = np.stack([-d[:, 1], d[:, 0]], 1) / sp[:, None]
        L = self.length
        # distance from the start along the loop (either direction), for the flat start zone
        ds0 = np.minimum(self.s, L - self.s)
        ramp = np.clip((ds0 - spec.flat_start_m) / 2.0, 0.0, 1.0)
        ramp = 0.5 - 0.5 * np.cos(np.pi * ramp)
        h = np.zeros(n)
        for c, a, sig in spec.rollers:
            dc = (self.s - c * L + L / 2) % L - L / 2
            h += a * np.exp(-0.5 * (dc / sig) ** 2)
        for c, a, length in spec.hills:
            dc = (self.s - c * L + L / 2) % L - L / 2
            h += np.where(np.abs(dc) < length / 2, a * 0.5 * (1 + np.cos(2 * np.pi * dc / length)), 0.0)
        self.h = h * ramp
        self.h_ground = np.zeros(n)
        if ground is not None:
            g = np.asarray(ground(xy[:, 0], xy[:, 1]), float)
            k = max(1, int(round(ground_smooth_m / spec.ds)))
            for _ in range(3):
                g = _circ_smooth(g, k)
            self.h_ground = g
            self.h = self.h + g
        ks = _circ_smooth(self.kappa, max(1, int(round(spec.bank_smooth_m / spec.ds))))
        # soft saturation (no corner at bank_max), smoothed again so the lifted edge rises and falls gently
        phi = np.radians(spec.bank_max_deg) * np.tanh(ks / spec.bank_kappa_full)
        self.phi = _circ_smooth(phi, max(1, int(round(spec.bank_smooth_m / spec.ds)))) * ramp

    # --- surface
    def z_at(self, i, o) -> np.ndarray:
        """Surface height at sample(s) ``i`` and lateral offset(s) ``o`` (left positive) [m]."""
        i = np.asarray(i) % len(self.xy)
        phi = self.phi[i]
        w2 = self.spec.width / 2
        # |tan phi| and sign(phi) softened over 0.01 (0.6 deg) so the surface has no crease where the bank changes side
        t = np.tan(phi)
        return self.spec.base + self.h[i] + np.sqrt(t * t + 1e-4) * w2 - t * o

    def centre_xyz(self) -> np.ndarray:
        return np.c_[self.xy, self.z_at(np.arange(len(self.xy)), 0.0)]

    def nearest(self, x: float, y: float) -> int:
        return int(np.argmin((self.xy[:, 0] - x) ** 2 + (self.xy[:, 1] - y) ** 2))

    def grade_deg(self) -> np.ndarray:
        """Longitudinal slope of the centre line [deg]."""
        zc = self.z_at(np.arange(len(self.xy)), 0.0)
        return np.degrees(np.arctan((np.roll(zc, -1) - np.roll(zc, 1)) / (2 * self.ds)))

    def mesh(self, n_across: int = 9, every: int = 2) -> tuple[np.ndarray, np.ndarray]:
        """Top surface (``n_across`` samples across, every ``every``-th centre-line sample) and both side skirts down
        to z = 0, as (vertices (V, 3), triangle indices (F, 3)), counter-clockwise seen from outside."""
        idx = np.arange(0, len(self.xy), every)
        m = len(idx)
        o = np.linspace(-self.spec.width / 2, self.spec.width / 2, n_across)        # right edge first
        V = []
        for i in idx:
            p = self.xy[i] + o[:, None] * self.nrm[i]
            V.append(np.c_[p, self.z_at(np.full(n_across, i), o)])
        V = np.array(V)                                      # (m, n_across, 3)
        top = V.reshape(-1, 3)
        F = []
        for a in range(m):
            b = (a + 1) % m
            for j in range(n_across - 1):
                p00, p01 = a * n_across + j, a * n_across + j + 1
                p10, p11 = b * n_across + j, b * n_across + j + 1
                F += [(p00, p10, p11), (p00, p11, p01)]
        verts = [top]
        base = len(top)
        # skirts: each edge's top vertices and the same points on the floor
        for j, outward in ((0, -1), (n_across - 1, 1)):
            edge = V[:, j]
            floor = edge.copy()
            floor[:, 2] = 0.0
            e0 = base
            verts += [floor]
            base += m
            for a in range(m):
                b = (a + 1) % m
                ta, tb = a * n_across + j, b * n_across + j
                fa, fb = e0 + a, e0 + b
                if outward > 0:      # left edge: outward = +normal
                    F += [(ta, fa, fb), (ta, fb, tb)]
                else:
                    F += [(ta, tb, fb), (ta, fb, fa)]
        return np.vstack(verts), np.array(F, dtype=np.int64)

    def summary(self) -> dict:
        g = self.grade_deg()
        return {"length_m": round(self.length, 2), "width_m": self.spec.width,
                "min_radius_m": round(float(1.0 / np.max(np.abs(self.kappa))), 2),
                "max_height_m": round(float(self.h.max() + self.spec.base), 3),
                "min_height_m": round(float(self.h.min() + self.spec.base), 3),
                "max_grade_deg": round(float(np.abs(g).max()), 1),
                "max_bank_deg": round(float(np.degrees(np.abs(self.phi)).max()), 1),
                "extent_xy_m": [round(float(v), 2) for v in (*self.xy.min(0), *self.xy.max(0))]}

    def save(self, path: str) -> None:
        """The centre line with height and bank (for planners and evaluation): json."""
        zc = self.z_at(np.arange(len(self.xy)), 0.0)
        json.dump({"spec": asdict(self.spec), "summary": self.summary(), "ds": self.ds,
                   "x": self.xy[:, 0].round(4).tolist(), "y": self.xy[:, 1].round(4).tolist(),
                   "z": zc.round(4).tolist(), "bank_rad": self.phi.round(5).tolist(),
                   "kappa": self.kappa.round(5).tolist()}, open(path, "w"))


__all__ = ["Track3D", "Track3DSpec", "DEFAULT_POINTS"]
