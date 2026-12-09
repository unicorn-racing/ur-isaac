"""Duct track layouts: ``track.json`` (duct_sim planner format) + a placement yaml (``layouts/<name>.yaml``).

``track.json`` is the format of the lab's duct planner (``duct_sim/tools/track_planner.html``)::

    {"units": "m", "duct": {"diameter": 0.4, "hoop_spacing": 0.05},
     "runs": [{"name": "outer", "points": [[x, y], ...], "closed": true}, {"name": "inner", ...}],
     "centerline": [[x, y], ...]}            # optional (ours): the lane's centre line, closed

A run (and the centre line) may instead give ``"control": [[x, y], ...]`` (few points, as the duct editor
``scripts/duct/duct_editor.py`` writes them): the duct then follows a centripetal Catmull-Rom spline through them
(:func:`spline`); ``"points"`` is ignored. ``duct.look``: ``"fabric"`` (yellow, default) or ``"alu"`` (aluminium foil).

A run is a duct CENTRELINE (the axis of the tube, lying on the floor), in the track's own frame. ``closed`` and
``centerline`` are our additions; the duct_sim loader ignores them.

The placement yaml puts that track into a hall::

    hall: hall_v2                     # world name of ros2_options.WORLDS
    track: hall_oval_v1.track.json    # relative to the yaml
    transform: {x: 7.9, y: 7.2, yaw_deg: -14.625}   # track frame -> hall floor frame F
    start: {s: 0.0, d: 0.0}           # car start on the centerline (arc length [m], lateral [m]); or {x, y, yaw_deg} in the track frame

:func:`resample` is copied from duct_sim (``duct_sim/layout.py``, the lab's flexible_duct_isaac repository,
commit 3936853, same lab), unchanged except for the closed-loop handling around it.
"""
from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass, field

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
LAYOUT_DIR = os.path.join(HERE, "layouts")


def resample(points, spacing):
    """Even stations every `spacing` metres along the polyline (from duct_sim/layout.py).

    Returns [(x, y, heading_deg), ...]. The heading is the local tangent, so a
    hoop placed there stands square to the path.
    """
    p = np.asarray(points, dtype=np.float64)
    if len(p) < 2:
        return [(float(p[0][0]), float(p[0][1]), 0.0)] if len(p) else []

    seg = np.diff(p, axis=0)
    seg_len = np.hypot(seg[:, 0], seg[:, 1])
    keep = seg_len > 1e-9
    if not keep.any():
        return [(float(p[0][0]), float(p[0][1]), 0.0)]
    p = np.vstack([p[0], p[1:][keep]])
    seg = np.diff(p, axis=0)
    seg_len = np.hypot(seg[:, 0], seg[:, 1])
    cum = np.concatenate([[0.0], np.cumsum(seg_len)])
    total = float(cum[-1])

    n = max(2, int(round(total / spacing)) + 1)
    want = np.linspace(0.0, total, n)

    out = []
    for w in want:
        i = int(np.searchsorted(cum, w, side="right") - 1)
        i = min(max(i, 0), len(seg) - 1)
        t = (w - cum[i]) / seg_len[i] if seg_len[i] > 1e-12 else 0.0
        x = p[i, 0] + seg[i, 0] * t
        y = p[i, 1] + seg[i, 1] * t
        heading = math.degrees(math.atan2(seg[i, 1], seg[i, 0]))
        out.append((float(x), float(y), float(heading)))
    return out


def closed_polyline(points) -> np.ndarray:
    """(N, 2) with the first point repeated at the end (if it is not already)."""
    p = np.asarray(points, dtype=np.float64)
    if np.hypot(*(p[-1] - p[0])) > 1e-9:
        p = np.vstack([p, p[:1]])
    return p


def spline(control, closed: bool, step: float = 0.05) -> list:
    """Centripetal Catmull-Rom through the control points, sampled about every ``step`` m (the same curve as the duct
    editor draws). Closed: the loop, without repeating the first point."""
    c = np.asarray(control, dtype=np.float64).reshape(-1, 2)
    n = len(c)
    if n < 3:
        return c.tolist()
    if closed:
        P = np.vstack([c[-1], c, c[0], c[1]])
        segs = n
    else:
        P = np.vstack([2 * c[0] - c[1], c, 2 * c[-1] - c[-2]])
        segs = n - 1
    out = []
    for i in range(segs):
        p0, p1, p2, p3 = P[i], P[i + 1], P[i + 2], P[i + 3]
        t0 = 0.0
        t1 = t0 + max(np.linalg.norm(p1 - p0), 1e-6) ** 0.5
        t2 = t1 + max(np.linalg.norm(p2 - p1), 1e-6) ** 0.5
        t3 = t2 + max(np.linalg.norm(p3 - p2), 1e-6) ** 0.5
        m = max(2, int(math.ceil(np.linalg.norm(p2 - p1) / step)))
        for k in range(m):
            t = t1 + (t2 - t1) * k / m
            a1 = (t1 - t) / (t1 - t0) * p0 + (t - t0) / (t1 - t0) * p1
            a2 = (t2 - t) / (t2 - t1) * p1 + (t - t1) / (t2 - t1) * p2
            a3 = (t3 - t) / (t3 - t2) * p2 + (t - t2) / (t3 - t2) * p3
            b1 = (t2 - t) / (t2 - t0) * a1 + (t - t0) / (t2 - t0) * a2
            b2 = (t3 - t) / (t3 - t1) * a2 + (t - t1) / (t3 - t1) * a3
            out.append(((t2 - t) / (t2 - t1) * b1 + (t - t1) / (t2 - t1) * b2).tolist())
    if not closed:
        out.append(c[-1].tolist())
    return out


def run_points(run: dict) -> list:
    """A run's duct axis: the spline through ``control`` if given, else ``points``."""
    return spline(run["control"], bool(run.get("closed"))) if "control" in run else run["points"]


def stations(run: dict, spacing: float) -> np.ndarray:
    """(N, 3) x, y, heading [rad] every ``spacing`` along a run (closed: the duplicate end station dropped)."""
    pts = closed_polyline(run_points(run)) if run.get("closed") else np.asarray(run_points(run), dtype=np.float64)
    st = np.array(resample(pts, spacing))
    if run.get("closed") and len(st) > 2:
        st = st[:-1]
    st[:, 2] = np.radians(st[:, 2])
    return st


@dataclass
class DuctLayout:
    name: str
    yaml_path: str
    hall: str
    track_path: str
    track: dict
    x: float
    y: float
    yaw: float
    start_spec: dict = field(default_factory=dict)

    # ---- frames
    @property
    def diameter(self) -> float:
        return float(self.track.get("duct", {}).get("diameter", 0.4))

    @property
    def hoop_spacing(self) -> float:
        return float(self.track.get("duct", {}).get("hoop_spacing", 0.05))

    def to_hall(self, pts) -> np.ndarray:
        """Track-frame xy (N, 2) -> hall floor frame F."""
        p = np.asarray(pts, dtype=np.float64).reshape(-1, 2)
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        return np.stack([self.x + c * p[:, 0] - s * p[:, 1], self.y + s * p[:, 0] + c * p[:, 1]], -1)

    def runs_hall(self) -> list[dict]:
        """The runs with their points in F (same dict layout as track.json)."""
        out = []
        for r in self.track["runs"]:
            out.append(dict(r, points=self.to_hall(run_points(r)).tolist()))
        return out

    def centerline_hall(self) -> np.ndarray | None:
        if "centerline_control" in self.track:
            return self.to_hall(spline(self.track["centerline_control"], True))
        c = self.track.get("centerline")
        return None if c is None else self.to_hall(c)

    def start_pose(self) -> tuple[float, float, float]:
        """Car start (x, y, yaw) in F: on the centerline at arc length s (heading along it), or an explicit pose."""
        sp = self.start_spec or {"s": 0.0}
        if "x" in sp:
            p = self.to_hall([[float(sp["x"]), float(sp["y"])]])[0]
            return float(p[0]), float(p[1]), math.radians(float(sp.get("yaw_deg", 0.0))) + self.yaw
        c = self.centerline_hall()
        if c is None:
            raise ValueError(f"{self.yaml_path}: start needs x, y (the track has no centerline)")
        st = np.array(resample(closed_polyline(c), 0.05))
        s = float(sp.get("s", 0.0)) % (0.05 * (len(st) - 1))
        i = int(round(s / 0.05))
        x, y, h = st[i]
        h = math.radians(h)
        d = float(sp.get("d", 0.0))
        return float(x - d * math.sin(h)), float(y + d * math.cos(h)), h

    def describe(self) -> dict:
        out = {"layout": self.name, "yaml": self.yaml_path, "track_json": self.track_path, "hall": self.hall,
               "transform": {"x": self.x, "y": self.y, "yaw_deg": math.degrees(self.yaw)},
               "duct_diameter": self.diameter, "start_F": list(self.start_pose())}
        for r in self.track["runs"]:
            p = closed_polyline(run_points(r)) if r.get("closed") else np.asarray(run_points(r))
            out[f"run_{r.get('name', 'run')}_length_m"] = float(np.hypot(*np.diff(p, axis=0).T).sum())
        return out


def find_layout(name_or_path: str) -> str:
    if os.path.isfile(name_or_path):
        return os.path.abspath(name_or_path)
    p = os.path.join(LAYOUT_DIR, name_or_path + ".yaml")
    if os.path.isfile(p):
        return p
    known = sorted(f[:-5] for f in os.listdir(LAYOUT_DIR) if f.endswith(".yaml"))
    raise FileNotFoundError(f"duct layout {name_or_path!r}: not a file and not in {LAYOUT_DIR} (known: {known})")


def load_layout(name_or_path: str) -> DuctLayout:
    import yaml

    path = find_layout(name_or_path)
    with open(path) as f:
        y = yaml.safe_load(f)
    tp = y["track"]
    if not os.path.isabs(tp):
        tp = os.path.join(os.path.dirname(path), tp)
    with open(tp) as f:
        track = json.load(f)
    if "runs" not in track:
        raise ValueError(f"{tp}: no 'runs' key -- is this a planner export?")
    t = y.get("transform", {}) or {}
    return DuctLayout(name=y.get("name", os.path.splitext(os.path.basename(path))[0]), yaml_path=path,
                      hall=y.get("hall", ""), track_path=os.path.abspath(tp), track=track,
                      x=float(t.get("x", 0.0)), y=float(t.get("y", 0.0)), yaw=math.radians(float(t.get("yaw_deg", 0.0))),
                      start_spec=y.get("start", {}) or {})
