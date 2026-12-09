"""Racing track built from a 2D occupancy map (the F1TENTH / ROS map_server format).

The racing stack describes a track with ``<name>.yaml`` + ``<name>.png``: the same pair that
``f1tenth_gym`` loads. This module turns that pair into a 3D wall mesh so the Isaac simulation can
run on exactly the map the stack plans and localizes on.

Pure numpy except :func:`spawn_map_track` and :func:`spawn_ground_tiles`, which need a USD stage (Kit or
kit-less), and the ``smooth`` wall shape, which also uses scipy and contourpy (both come with the Isaac
environment).

Conventions (ROS map_server):
    * ``origin`` is the pose (x, y, yaw) of the lower-left pixel in the map frame.
    * Image row 0 is the top row; the grid used here has row 0 at the bottom (``y`` up).
    * A pixel is occupied when ``(255 - value) / 255 > occupied_thresh`` (``negate: 0``).
      Unknown cells (the grey outside of a Cartographer map) are free here, as in ``f1tenth_gym``.
"""
from __future__ import annotations

import os
from dataclasses import dataclass

import numpy as np


@dataclass
class OccupancyMap:
    """A 2D occupancy map in the map frame."""

    yaml_path: str
    image_path: str
    resolution: float
    """Cell size [m]."""
    origin: tuple[float, float, float]
    """Pose (x [m], y [m], yaw [rad]) of the lower-left pixel in the map frame."""
    occupied_thresh: float
    free_thresh: float
    negate: bool
    image: np.ndarray
    """Raw grey image, uint8, shape (H, W), row 0 at the top."""

    @property
    def height(self) -> int:
        return int(self.image.shape[0])

    @property
    def width(self) -> int:
        return int(self.image.shape[1])

    def occupancy_probability(self) -> np.ndarray:
        """Occupancy probability in [0, 1], shape (H, W), row 0 at the BOTTOM (y up)."""
        img = self.image.astype(np.float32) / 255.0
        p = img if self.negate else 1.0 - img
        return p[::-1, :]

    def occupied(self) -> np.ndarray:
        """Boolean grid of occupied cells, shape (H, W), row 0 at the bottom."""
        return self.occupancy_probability() > self.occupied_thresh

    def occupancy_grid_data(self) -> np.ndarray:
        """``nav_msgs/OccupancyGrid.data``: int8, row-major from the origin cell.

        100 occupied, 0 free, -1 unknown (trinary mode of map_server).
        """
        p = self.occupancy_probability()
        out = np.full(p.shape, -1, dtype=np.int8)
        out[p > self.occupied_thresh] = 100
        out[p < self.free_thresh] = 0
        return out.reshape(-1)

    def cell_to_world(self, ix: np.ndarray, iy: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Map-frame coordinates of the lower-left corner of cell (ix, iy)."""
        return _to_world(ix * self.resolution, iy * self.resolution, self.origin)


def _to_world(lx, ly, origin):
    ox, oy, oyaw = origin
    if oyaw == 0.0:
        return lx + ox, ly + oy
    c, s = np.cos(oyaw), np.sin(oyaw)
    return ox + c * lx - s * ly, oy + s * lx + c * ly


def load_map(yaml_path: str) -> OccupancyMap:
    """Load a map_server yaml and its image."""
    import yaml
    from PIL import Image

    with open(yaml_path) as f:
        meta = yaml.safe_load(f)
    image_path = meta["image"]
    if not os.path.isabs(image_path):
        image_path = os.path.join(os.path.dirname(os.path.abspath(yaml_path)), image_path)
    img = np.asarray(Image.open(image_path).convert("L"), dtype=np.uint8)
    origin = meta.get("origin", [0.0, 0.0, 0.0])
    return OccupancyMap(
        yaml_path=os.path.abspath(yaml_path),
        image_path=image_path,
        resolution=float(meta["resolution"]),
        origin=(float(origin[0]), float(origin[1]), float(origin[2]) if len(origin) > 2 else 0.0),
        occupied_thresh=float(meta.get("occupied_thresh", 0.65)),
        free_thresh=float(meta.get("free_thresh", 0.196)),
        negate=bool(int(meta.get("negate", 0))),
        image=img,
    )


def _runs(mask_1d: np.ndarray) -> list[tuple[int, int]]:
    """Half-open [start, end) index runs of True values in a 1D boolean array."""
    if not mask_1d.any():
        return []
    d = np.diff(np.concatenate(([0], mask_1d.view(np.int8), [0])))
    starts = np.flatnonzero(d == 1)
    ends = np.flatnonzero(d == -1)
    return list(zip(starts.tolist(), ends.tolist()))


def wall_band(occupied: np.ndarray, cells: int) -> np.ndarray:
    """Keep only the occupied cells within ``cells`` (8-connected) of a free cell.

    Racing maps mark everything outside the track as occupied; the band turns that slab into a
    wall of finite thickness, which is what the car and the sensors can actually reach.
    """
    if cells <= 0:
        return occupied
    near_free = ~occupied
    for _ in range(cells):
        p = np.pad(near_free, 1, constant_values=False)
        near_free = (
            p[1:-1, 1:-1] | p[:-2, 1:-1] | p[2:, 1:-1] | p[1:-1, :-2] | p[1:-1, 2:]
            | p[:-2, :-2] | p[:-2, 2:] | p[2:, :-2] | p[2:, 2:]
        )
    return occupied & near_free


WALL_SHAPES = ("pixel", "smooth")
"""``pixel``: the occupied cells extruded (walls are 5 cm staircases wherever a map line is not
axis-aligned). ``smooth``: walls along a smoothed sub-pixel contour of the free space."""

# Smoothing of the free-space boundary for ``shape="smooth"`` (see :func:`smooth_contours`).
SMOOTH_DS = 0.01
"""Arc-length step of the contour while it is smoothed [m]."""
SMOOTH_MESH_DS = 0.025
"""Vertex spacing of the smooth wall mesh along the wall [m] (chord error < 0.4 mm at 0.2 m radius)."""
SMOOTH_SIGMA_FIRST = 0.25
"""Window (Gaussian sigma, arc length) of the first pass, which only serves the curvature estimate [m]."""
SMOOTH_ALPHA = 0.3
"""Window of the second pass as a fraction of the local radius of curvature."""
SMOOTH_SIGMA_MIN = 0.06
"""Smallest window [m] (just over one cell: removes the cell corners on the tightest bends)."""
SMOOTH_SIGMA_MAX = 1.0
"""Largest window [m], reached on straights. A map line at a shallow angle to the grid becomes a
staircase with one-cell steps every 1-2 m on map ``f``; a window this long flattens them."""
SMOOTH_SIGMA_SLOPE = 0.3
"""How fast the window may grow with the distance from a tighter bend [m per m], so that the window
of a point on a straight never reaches into the bend that follows."""


def _resample_closed(xy: np.ndarray, ds: float) -> tuple[np.ndarray, float]:
    """Uniform arc-length samples of a closed polyline (first point not repeated) and their spacing."""
    if len(xy) > 1 and np.allclose(xy[0], xy[-1]):
        xy = xy[:-1]
    loop = np.vstack([xy, xy[:1]])
    s = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(loop, axis=0).T))])
    n = max(3, int(np.ceil(s[-1] / ds)))
    si = np.linspace(0.0, s[-1], n, endpoint=False)
    return np.stack([np.interp(si, s, loop[:, 0]), np.interp(si, s, loop[:, 1])], axis=-1), s[-1] / n


def _loess_closed(xy: np.ndarray, ds: float, sigma) -> np.ndarray:
    """Local quadratic regression of a closed, uniformly sampled polyline over arc length.

    Each point is replaced by the value at its own position of x(s), y(s) fitted as quadratics with
    Gaussian weights of width ``sigma`` (per point or one value). Unlike a plain Gaussian average it
    does not pull a bend inwards (exact for parabolas), so the window can be long on straights.
    """
    n = len(xy)
    sig = np.broadcast_to(np.asarray(sigma, dtype=np.float64), (n,))
    out = np.empty_like(xy)
    for i in range(n):
        k = min(int(np.ceil(3.0 * sig[i] / ds)), (n - 1) // 2)
        u = np.arange(-k, k + 1) * ds
        w = np.exp(-0.5 * (u / sig[i]) ** 2)
        a = np.stack([np.ones_like(u), u, u * u], axis=-1)
        aw = a * w[:, None]
        coef = np.linalg.solve(aw.T @ a, aw.T @ xy[np.arange(i - k, i + k + 1) % n])
        out[i] = coef[0]
    return out


def _curvature_closed(xy: np.ndarray, ds: float) -> np.ndarray:
    d1 = (np.roll(xy, -1, axis=0) - np.roll(xy, 1, axis=0)) / (2.0 * ds)
    d2 = (np.roll(xy, -1, axis=0) - 2.0 * xy + np.roll(xy, 1, axis=0)) / ds ** 2
    return (d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]) / np.maximum(np.hypot(d1[:, 0], d1[:, 1]) ** 3, 1e-12)


def _slope_limited(sig0: np.ndarray, ds: float, slope: float) -> np.ndarray:
    """``min_j sig0[j] + slope * |s_i - s_j|`` along a closed curve."""
    s = sig0.copy()
    n, step = len(s), slope * ds
    for _ in range(2):  # twice around, so the wrap-around is settled
        for i in range(1, 2 * n):
            k = i % n
            s[k] = min(s[k], s[k - 1] + step)
        for i in range(2 * n - 2, -1, -1):
            k = i % n
            s[k] = min(s[k], s[(k + 1) % n] + step)
    return s


def boundary_contours(occ_map: OccupancyMap) -> list[np.ndarray]:
    """Closed boundaries between free and occupied cells, map frame, free space on the right.

    The 0.5 iso-lines (marching squares) of the occupied/free grid: they run along the cell edges
    and cut each cell corner diagonally. The image border counts as occupied, so every line closes.
    """
    import contourpy
    from scipy.ndimage import gaussian_filter1d

    g = occ_map.occupied()
    res = occ_map.resolution
    z = np.pad(g.astype(np.float64), 2, constant_values=1.0)
    lines = contourpy.contour_generator(z=z, line_type="Separate").lines(0.5)
    out = []
    for ln in lines:
        xy = (np.asarray(ln, dtype=np.float64) - 2.0 + 0.5) * res      # cell-centred grid -> local metres
        if len(xy) > 1 and np.allclose(xy[0], xy[-1]):
            xy = xy[:-1]
        if len(xy) < 3:
            continue
        # free space on the right: the left normal must point into occupied cells
        p, d = _resample_closed(xy, 0.5 * res)
        t = gaussian_filter1d(np.roll(p, -1, axis=0) - np.roll(p, 1, axis=0), 2.0, axis=0, mode="wrap")
        left = np.stack([-t[:, 1], t[:, 0]], axis=-1) / np.maximum(np.hypot(t[:, 0], t[:, 1]), 1e-12)[:, None]
        q = p + 0.5 * res * left
        ix = np.clip(np.floor(q[:, 0] / res).astype(int), 0, g.shape[1] - 1)
        iy = np.clip(np.floor(q[:, 1] / res).astype(int), 0, g.shape[0] - 1)
        if g[iy, ix].mean() < 0.5:
            xy = xy[::-1]
        wx, wy = _to_world(xy[:, 0], xy[:, 1], occ_map.origin)
        out.append(np.stack([wx, wy], axis=-1))
    return out


def smooth_contours(occ_map: OccupancyMap, ds: float = SMOOTH_MESH_DS) -> list[np.ndarray]:
    """The free-space boundaries of :func:`boundary_contours`, smoothed, in the map frame.

    Two passes of :func:`_loess_closed` along each boundary: a first one with a fixed window gives
    the radius of curvature R; the second uses a window of ``SMOOTH_ALPHA * R`` between
    ``SMOOTH_SIGMA_MIN`` and ``SMOOTH_SIGMA_MAX``, growing at most ``SMOOTH_SIGMA_SLOPE`` per metre
    away from tighter bends. Straights come out straight (the one-cell steps of a shallow map line
    are gone), bends keep their radius. Boundaries shorter than 0.5 m (specks) are only resampled.
    Returns closed polylines (first point not repeated) sampled every ``ds``, free space on the right.
    """
    from scipy.ndimage import gaussian_filter1d

    out = []
    for xy in boundary_contours(occ_map):
        p, d = _resample_closed(xy, SMOOTH_DS)
        if len(p) * d >= 0.5:
            first = _loess_closed(p, d, SMOOTH_SIGMA_FIRST)
            kappa = np.abs(_curvature_closed(gaussian_filter1d(first, 0.1 / d, axis=0, mode="wrap"), d))
            sig = np.clip(SMOOTH_ALPHA / np.maximum(kappa, 1e-9), SMOOTH_SIGMA_MIN, SMOOTH_SIGMA_MAX)
            p = _loess_closed(p, d, _slope_limited(sig, d, SMOOTH_SIGMA_SLOPE))
        out.append(_resample_closed(p, ds)[0])
    return out


def _smooth_wall_mesh(
    occ_map: OccupancyMap, height: float, z0: float, with_top: bool, thickness: float | None
) -> tuple[np.ndarray, np.ndarray]:
    """Walls along :func:`smooth_contours`: a vertical face towards the free space, a back face
    ``thickness`` behind it (less where the occupied region is thinner: at most 0.45 of its depth
    along the normal, so a back face never comes out on the other side) and a top between them.
    ``thickness=None``: 0.15 m.
    """
    g = occ_map.occupied()
    res = occ_map.resolution
    ox, oy, oyaw = occ_map.origin
    t_max = 0.15 if thickness is None else float(thickness)
    z1 = z0 + height
    verts, faces = [], []
    base = 0
    for c in smooth_contours(occ_map):
        n = len(c)
        tan = np.roll(c, -1, axis=0) - np.roll(c, 1, axis=0)
        tan /= np.maximum(np.hypot(tan[:, 0], tan[:, 1]), 1e-12)[:, None]
        left = np.stack([-tan[:, 1], tan[:, 0]], axis=-1)              # into the occupied side
        # depth of the occupied region along the normal, from the map (local frame)
        steps = np.arange(-0.05, t_max / 0.45 + 0.02, 0.01)
        q = c[:, None, :] + steps[None, :, None] * left[:, None, :]     # (n, S, 2) map frame
        lx, ly = q[..., 0] - ox, q[..., 1] - oy
        if oyaw != 0.0:
            cs, sn = np.cos(-oyaw), np.sin(-oyaw)
            lx, ly = cs * lx - sn * ly, sn * lx + cs * ly
        ix = np.floor(lx / res).astype(int)
        iy = np.floor(ly / res).astype(int)
        inside = (ix >= 0) & (iy >= 0) & (ix < g.shape[1]) & (iy < g.shape[0])
        occ = np.ones_like(inside)                                         # outside the image: occupied
        occ[inside] = g[iy[inside], ix[inside]]
        entered = np.cumsum(occ, axis=1) > 0
        free_after = entered & ~occ
        depth = np.where(free_after.any(axis=1), steps[np.argmax(free_after, axis=1)], np.inf)
        t = np.minimum(t_max, 0.45 * depth)
        w = c + t[:, None] * left
        i = np.arange(n)
        j = (i + 1) % n
        f0, f1, b0, b1 = base + i, base + n + i, base + 2 * n + i, base + 3 * n + i
        g0, g1, c0, c1 = base + j, base + n + j, base + 2 * n + j, base + 3 * n + j
        tri = [np.stack([f0, g0, g1], -1), np.stack([f0, g1, f1], -1),        # front, normal to the free side
               np.stack([c0, b0, b1], -1), np.stack([c0, b1, c1], -1)]        # back
        if with_top:
            tri += [np.stack([f1, g1, c1], -1), np.stack([f1, c1, b1], -1)]   # top, +z
        verts += [np.column_stack([c, np.full(n, z0)]), np.column_stack([c, np.full(n, z1)]),
                  np.column_stack([w, np.full(n, z0)]), np.column_stack([w, np.full(n, z1)])]
        faces += tri
        base += 4 * n
    if not verts:
        return np.zeros((0, 3), dtype=np.float32), np.zeros((0, 3), dtype=np.int32)
    return np.concatenate(verts).astype(np.float32), np.concatenate(faces).astype(np.int32)


def wall_mesh(
    occ_map: OccupancyMap,
    height: float = 0.30,
    z0: float = 0.0,
    with_top: bool = True,
    thickness: float | None = 0.15,
    shape: str = "pixel",
) -> tuple[np.ndarray, np.ndarray]:
    """Extrude the occupied cells into a wall mesh.

    Faces between an occupied and a free cell become vertical quads, merged along straight runs;
    the tops are merged along rows. Triangles are wound counter-clockwise seen from outside.
    ``shape="smooth"`` builds the walls along the smoothed boundary of the free space instead
    (:func:`smooth_contours`, :func:`_smooth_wall_mesh`).

    Args:
        occ_map: The map.
        height: Wall height [m].
        z0: Height of the wall base [m].
        with_top: Also close the top of the walls (needed for cameras and 3D lidars).
        thickness: Wall thickness [m] measured from the free space; ``None`` keeps every occupied
            cell (a slab covering everything outside the track).
        shape: ``"pixel"`` (default) or ``"smooth"`` (:data:`WALL_SHAPES`).

    Returns:
        ``(vertices, faces)``: float32 (N, 3) in the map frame and int32 (M, 3).
    """
    if shape not in WALL_SHAPES:
        raise ValueError(f"wall shape must be one of {WALL_SHAPES}, got {shape!r}")
    if shape == "smooth":
        return _smooth_wall_mesh(occ_map, height, z0, with_top, thickness)
    g = occ_map.occupied()
    if thickness is not None:
        g = wall_band(g, max(1, int(round(thickness / occ_map.resolution))))
    h, w = g.shape
    res = occ_map.resolution
    z1 = z0 + height
    pad = np.zeros((h + 2, w + 2), dtype=bool)
    pad[1:-1, 1:-1] = g
    quads: list[tuple[tuple[float, float, float], ...]] = []

    south = g & ~pad[:-2, 1:-1]   # free cell below
    north = g & ~pad[2:, 1:-1]    # free cell above
    west = g & ~pad[1:-1, :-2]    # free cell on the left
    east = g & ~pad[1:-1, 2:]     # free cell on the right

    for j in range(h):
        y_s, y_n = j * res, (j + 1) * res
        for i0, i1 in _runs(south[j]):
            x0, x1 = i0 * res, i1 * res      # outward normal -y
            quads.append(((x0, y_s, z0), (x1, y_s, z0), (x1, y_s, z1), (x0, y_s, z1)))
        for i0, i1 in _runs(north[j]):
            x0, x1 = i0 * res, i1 * res      # outward normal +y
            quads.append(((x1, y_n, z0), (x0, y_n, z0), (x0, y_n, z1), (x1, y_n, z1)))
        if with_top:
            for i0, i1 in _runs(g[j]):
                x0, x1 = i0 * res, i1 * res  # outward normal +z
                quads.append(((x0, y_s, z1), (x1, y_s, z1), (x1, y_n, z1), (x0, y_n, z1)))
    for i in range(w):
        x_w, x_e = i * res, (i + 1) * res
        for j0, j1 in _runs(west[:, i]):
            y0, y1 = j0 * res, j1 * res      # outward normal -x
            quads.append(((x_w, y1, z0), (x_w, y0, z0), (x_w, y0, z1), (x_w, y1, z1)))
        for j0, j1 in _runs(east[:, i]):
            y0, y1 = j0 * res, j1 * res      # outward normal +x
            quads.append(((x_e, y0, z0), (x_e, y1, z0), (x_e, y1, z1), (x_e, y0, z1)))

    if not quads:
        return np.zeros((0, 3), dtype=np.float32), np.zeros((0, 3), dtype=np.int32)
    v = np.asarray(quads, dtype=np.float64).reshape(-1, 3)
    wx, wy = _to_world(v[:, 0], v[:, 1], occ_map.origin)
    vertices = np.stack([wx, wy, v[:, 2]], axis=-1).astype(np.float32)
    base = np.arange(len(quads), dtype=np.int32)[:, None] * 4
    faces = np.concatenate([base + np.array([0, 1, 2]), base + np.array([0, 2, 3])], axis=0).astype(np.int32)
    return vertices, faces


def spawn_map_track(
    prim_path: str,
    occ_map: OccupancyMap,
    height: float = 0.30,
    color: tuple[float, float, float] = (0.85, 0.65, 0.15),
    collision: bool = True,
    static_friction: float = 0.6,
    dynamic_friction: float = 0.5,
    shape: str = "pixel",
) -> tuple[np.ndarray, np.ndarray]:
    """Create the wall mesh as a static collider on the current USD stage.

    The prim at ``prim_path`` is an Xform holding one ``Mesh`` child named ``walls``; ray casters
    can use ``prim_path`` as a mesh target. ``shape``: see :func:`wall_mesh`.

    Returns:
        ``(vertices, faces)`` of the mesh, in the map frame.
    """
    from pxr import Gf, UsdGeom, UsdPhysics, UsdShade, Vt

    import isaaclab.sim as sim_utils

    vertices, faces = wall_mesh(occ_map, height=height, shape=shape)
    stage = sim_utils.get_current_stage()
    UsdGeom.Xform.Define(stage, prim_path)
    mesh = UsdGeom.Mesh.Define(stage, f"{prim_path}/walls")
    mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(vertices))
    mesh.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(faces), 3, dtype=np.int32)))
    mesh.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(faces.reshape(-1).astype(np.int32)))
    mesh.CreateSubdivisionSchemeAttr("none")
    mesh.CreateDoubleSidedAttr(True)
    mesh.CreateDisplayColorAttr([Gf.Vec3f(*color)])
    if len(vertices):
        mesh.CreateExtentAttr([Gf.Vec3f(*vertices.min(axis=0).tolist()), Gf.Vec3f(*vertices.max(axis=0).tolist())])
    if collision:
        prim = mesh.GetPrim()
        UsdPhysics.CollisionAPI.Apply(prim)
        UsdPhysics.MeshCollisionAPI.Apply(prim).CreateApproximationAttr("none")
        mat_path = f"{prim_path}/wall_material"
        material = UsdShade.Material.Define(stage, mat_path)
        phys_mat = UsdPhysics.MaterialAPI.Apply(material.GetPrim())
        phys_mat.CreateStaticFrictionAttr(static_friction)
        phys_mat.CreateDynamicFrictionAttr(dynamic_friction)
        phys_mat.CreateRestitutionAttr(0.0)
        UsdShade.MaterialBindingAPI.Apply(prim).Bind(
            material, UsdShade.Tokens.weakerThanDescendants, "physics"
        )
    return vertices, faces


def map_extent(occ_map: OccupancyMap) -> tuple[float, float, float, float]:
    """``(x_min, x_max, y_min, y_max)`` of the map image in the map frame [m]."""
    w, h = occ_map.width * occ_map.resolution, occ_map.height * occ_map.resolution
    x, y = _to_world(np.array([0.0, w, 0.0, w]), np.array([0.0, 0.0, h, h]), occ_map.origin)
    return float(np.min(x)), float(np.max(x)), float(np.min(y)), float(np.max(y))


GROUND_TILE = 10.0
"""Edge of the square tiles of :func:`ground_tiles` [m]."""


def ground_tiles(extent: tuple[float, float, float, float], tile: float = GROUND_TILE) -> tuple[np.ndarray, np.ndarray]:
    """Flat ground at z = 0 made of square tiles, covering ``extent`` = ``(x_min, x_max, y_min, y_max)``.

    The tile corners lie on a grid of multiples of ``tile`` (so the vertex coordinates are exact in
    float32), grown to whole tiles. Two triangles per tile, counter-clockwise seen from above.

    Returns:
        ``(vertices, faces)``: float32 (N, 3) and int32 (M, 3).
    """
    x0, x1, y0, y1 = extent
    i0, i1 = int(np.floor(x0 / tile)), int(np.ceil(x1 / tile))
    j0, j1 = int(np.floor(y0 / tile)), int(np.ceil(y1 / tile))
    i1, j1 = max(i1, i0 + 1), max(j1, j0 + 1)
    xs, ys = tile * np.arange(i0, i1 + 1, dtype=np.float64), tile * np.arange(j0, j1 + 1, dtype=np.float64)
    gx, gy = np.meshgrid(xs, ys, indexing="xy")
    vertices = np.stack([gx.ravel(), gy.ravel(), np.zeros(gx.size)], axis=-1).astype(np.float32)
    idx = np.arange(gx.size, dtype=np.int32).reshape(gx.shape)
    a, b, c, d = idx[:-1, :-1].ravel(), idx[:-1, 1:].ravel(), idx[1:, 1:].ravel(), idx[1:, :-1].ravel()
    faces = np.concatenate([np.stack([a, b, c], axis=-1), np.stack([a, c, d], axis=-1)]).astype(np.int32)
    return vertices, faces


def spawn_ground_tiles(prim_path: str, extent: tuple[float, float, float, float],
                       tile: float = GROUND_TILE) -> tuple[np.ndarray, np.ndarray]:
    """A ground for ray casters only: :func:`ground_tiles` as a ``Mesh`` named ``tiles`` under an Xform at
    ``prim_path``, invisible and without collision (the physics ground and what cameras see stay the
    scene's ground plane). Ray casters can use ``prim_path`` as a mesh target.

    Returns:
        ``(vertices, faces)`` of the mesh, in the world frame.
    """
    from pxr import Gf, UsdGeom, Vt

    import isaaclab.sim as sim_utils

    vertices, faces = ground_tiles(extent, tile)
    stage = sim_utils.get_current_stage()
    UsdGeom.Xform.Define(stage, prim_path)
    mesh = UsdGeom.Mesh.Define(stage, f"{prim_path}/tiles")
    mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(vertices))
    mesh.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(faces), 3, dtype=np.int32)))
    mesh.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(faces.reshape(-1).astype(np.int32)))
    mesh.CreateSubdivisionSchemeAttr("none")
    mesh.CreateExtentAttr([Gf.Vec3f(*vertices.min(axis=0).tolist()), Gf.Vec3f(*vertices.max(axis=0).tolist())])
    mesh.CreatePurposeAttr(UsdGeom.Tokens.guide)
    mesh.CreateVisibilityAttr(UsdGeom.Tokens.invisible)
    return vertices, faces


def free_point_near(occ_map: OccupancyMap, x: float, y: float, clearance: float = 0.25) -> bool:
    """True when no occupied cell lies within ``clearance`` of the map-frame point (x, y)."""
    ox, oy, oyaw = occ_map.origin
    c, s = np.cos(-oyaw), np.sin(-oyaw)
    lx = c * (x - ox) - s * (y - oy)
    ly = s * (x - ox) + c * (y - oy)
    g = occ_map.occupied()
    r = int(np.ceil(clearance / occ_map.resolution))
    ix, iy = int(lx / occ_map.resolution), int(ly / occ_map.resolution)
    if ix < 0 or iy < 0 or ix >= g.shape[1] or iy >= g.shape[0]:
        return False
    sub = g[max(0, iy - r): iy + r + 1, max(0, ix - r): ix + r + 1]
    return not bool(sub.any())


__all__ = ["OccupancyMap", "load_map", "wall_mesh", "spawn_map_track", "free_point_near", "WALL_SHAPES",
           "boundary_contours", "smooth_contours", "map_extent", "ground_tiles", "spawn_ground_tiles", "GROUND_TILE"]
