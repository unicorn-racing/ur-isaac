"""``scripts/ros2_sim.py --autodrive SPEED [--record-dir DIR --record gif,bag]``: drive without a stack and record the run.

Off by default (then ``ros2_sim.py`` runs as before). Used by ``ur-isaac demo``.

``--autodrive SPEED``: a built-in pure-pursuit follower drives the car along the duct layout's centre line (``--track``)
with the sim's true pose, at SPEED m/s (ramped up over the first second). The ROS topics are still published, so a
viewer (RViz, Foxglove) or ``ros2 bag record`` in another process sees the run; incoming drive commands are ignored.

``--record-dir DIR``: keep the run in ``DIR/demo.npz`` (odometry at the odom rate, 2D scans at the scan rate, IMU at the
IMU rate, laps). After the simulator has exited, ``python -m ur_isaac.demo DIR gif,bag`` (``ur-isaac demo --record``
does it) draws ``topview.gif``/``topview.png`` (``ur_isaac.preview``), ``--record bag``
writes a ROS 2 bag ``DIR/bag/`` (sqlite3; ``/scan``, ``/car_state/odom``, ``/imu/data``, ``/tf``) with ``rosbags``
(no ROS installation needed).
"""
from __future__ import annotations

import json
import math
import os

import numpy as np


def add_args(g) -> None:
    g.add_argument("--autodrive", type=float, default=0.0,
                   help="drive the --track layout's centre line with a built-in pure-pursuit follower at this speed [m/s] "
                        "(no stack needed; drive topic ignored). 0 = off (default)")
    g.add_argument("--autodrive-lookahead", type=float, default=1.0, help="--autodrive: look-ahead distance [m]")
    g.add_argument("--record-dir", default="", help="keep the run (demo.npz) in this folder")


class AutoDrive:
    """Pure pursuit on a closed centre line (N, 2) in the map frame, with lap counting."""

    def __init__(self, centerline: np.ndarray, speed: float, lookahead: float = 1.0, wheelbase: float = 0.333,
                 max_steer: float = 0.4, a_lat: float = 2.0, k_ct: float = 1.0):
        self.c = np.asarray(centerline, float)
        seg = np.hypot(*np.diff(np.vstack([self.c, self.c[:1]]), axis=0).T)
        self.s = np.concatenate([[0.0], np.cumsum(seg)])[:-1]
        self.length = float(seg.sum())
        self.speed, self.ld, self.L, self.max_steer = speed, lookahead, wheelbase, max_steer
        self.a_lat = a_lat
        self.k_ct = k_ct
        # curvature of the centre line per point (3-point circle over +-0.5 m), for the speed cap in curves
        n = len(self.c)
        step = max(1, int(round(0.5 / max(self.length / n, 1e-3))))
        p0, p1, p2 = np.roll(self.c, step, 0), self.c, np.roll(self.c, -step, 0)
        a_, b_, c_ = (np.hypot(*(p1 - p0).T), np.hypot(*(p2 - p1).T), np.hypot(*(p2 - p0).T))
        cross = (p1 - p0)[:, 0] * (p2 - p0)[:, 1] - (p1 - p0)[:, 1] * (p2 - p0)[:, 0]
        self.kappa = np.abs(2.0 * cross / np.maximum(a_ * b_ * c_, 1e-9))
        self.i = None
        self.progress = 0.0           # driven arc length [m]
        self.lap_times: list[float] = []
        self._lap_t0 = 0.0

    def __call__(self, t: float, x: float, y: float, yaw: float) -> tuple[float, float]:
        n = len(self.c)
        if self.i is None:
            self.i = int(np.argmin(np.hypot(self.c[:, 0] - x, self.c[:, 1] - y)))
        else:   # search ahead of the last index only (the closest point can jump across the track)
            idx = (self.i + np.arange(-5, 60)) % n
            j = idx[int(np.argmin(np.hypot(self.c[idx, 0] - x, self.c[idx, 1] - y)))]
            ds = (self.s[j] - self.s[self.i]) % self.length
            if ds > self.length / 2:
                ds -= self.length
            self.progress += ds
            if self.progress >= self.length * (len(self.lap_times) + 1):
                self.lap_times.append(round(t - self._lap_t0, 3))
                self._lap_t0 = t
            self.i = j
        target_s = (self.s[self.i] + self.ld) % self.length
        k = int(np.searchsorted(self.s, target_s)) % n
        dx, dy = self.c[k, 0] - x, self.c[k, 1] - y
        alpha = math.atan2(dy, dx) - yaw
        ld = max(math.hypot(dx, dy), 0.3)
        steer = math.atan2(2.0 * self.L * math.sin(alpha), ld)
        # cross-track term (Stanley-like): pulls the car back onto the centre line when the car's own steering map
        # (--command-map car: less steering than commanded, a zero offset) lets pure pursuit drift outwards
        i = self.i
        tx, ty = self.c[(i + 1) % n] - self.c[i - 1]
        e = ((x - self.c[i, 0]) * -ty + (y - self.c[i, 1]) * tx) / max(math.hypot(tx, ty), 1e-9)  # >0: left of the line
        steer -= math.atan2(self.k_ct * e, 1.0 + self.speed)
        steer = max(-self.max_steer, min(self.max_steer, steer))
        # speed cap from the largest curvature within 1.5 look-ahead distances: v <= sqrt(a_lat / kappa)
        j = (self.i + np.arange(0, max(2, int(1.5 * self.ld / max(self.length / n, 1e-3))))) % n
        v_cap = math.sqrt(self.a_lat / max(float(self.kappa[j].max()), 1e-6))
        v = min(self.speed, v_cap) * min(1.0, t / 1.0)
        return v, steer


class Recorder:
    def __init__(self, out_dir: str, meta: dict):
        self.dir = out_dir
        os.makedirs(out_dir, exist_ok=True)
        self.meta = meta
        self.odom, self.imu, self.scan_t, self.scan_r = [], [], [], []

    def on_odom(self, t, x, y, yaw, vx, vy, wz):
        self.odom.append((t, x, y, yaw, vx, vy, wz))

    def on_imu(self, t, gyro, acc):
        self.imu.append((t, *gyro, *acc))

    def on_scan(self, t, ranges):
        self.scan_t.append(t)
        self.scan_r.append(np.asarray(ranges, np.float32))

    def save(self) -> str:
        p = os.path.join(self.dir, "demo.npz")
        np.savez_compressed(p, odom=np.asarray(self.odom, np.float64).reshape(-1, 7),
                            imu=np.asarray(self.imu, np.float64).reshape(-1, 7),
                            scan_t=np.asarray(self.scan_t, np.float64),
                            scan_ranges=np.asarray(self.scan_r, np.float32).reshape(len(self.scan_r), -1),
                            meta=json.dumps(self.meta))
        return p


def write_bag(run_dir: str) -> dict:
    """demo.npz -> ROS 2 bag (sqlite3) with /scan, /car_state/odom, /imu/data, /tf (map -> base_link)."""
    from rosbags.rosbag2 import Writer
    from rosbags.typesys import Stores, get_typestore

    ts = get_typestore(Stores.ROS2_JAZZY)
    T = ts.types
    z = np.load(os.path.join(run_dir, "demo.npz"))
    meta = json.loads(str(z["meta"]))
    t0 = int(meta.get("t0_ns", 0)) or 1_700_000_000 * 10**9
    out = os.path.join(run_dir, "bag")
    if os.path.exists(out):
        import shutil

        shutil.rmtree(out)

    def stamp(t):
        ns = t0 + int(round(t * 1e9))
        return T["builtin_interfaces/msg/Time"](sec=ns // 10**9, nanosec=ns % 10**9), ns

    def header(t, frame):
        st, ns = stamp(t)
        return T["std_msgs/msg/Header"](stamp=st, frame_id=frame), ns

    Q = T["geometry_msgs/msg/Quaternion"]
    V3 = T["geometry_msgs/msg/Vector3"]
    n = {"scan": 0, "odom": 0, "imu": 0}
    with Writer(out, version=8) as w:
        c_scan = w.add_connection("/scan", "sensor_msgs/msg/LaserScan", typestore=ts)
        c_odom = w.add_connection("/car_state/odom", "nav_msgs/msg/Odometry", typestore=ts)
        c_imu = w.add_connection("/imu/data", "sensor_msgs/msg/Imu", typestore=ts)
        c_tf = w.add_connection("/tf", "tf2_msgs/msg/TFMessage", typestore=ts)
        for t, r in zip(z["scan_t"], z["scan_ranges"]):
            h, ns = header(t, "laser")
            m = T["sensor_msgs/msg/LaserScan"](header=h, angle_min=meta["angle_min"],
                                               angle_max=meta["angle_min"] + meta["angle_inc"] * (len(r) - 1),
                                               angle_increment=meta["angle_inc"], time_increment=0.0,
                                               scan_time=meta["scan_period"], range_min=meta["range_min"],
                                               range_max=meta["range_max"], ranges=np.asarray(r, np.float32),
                                               intensities=np.zeros(0, np.float32))
            w.write(c_scan, ns, ts.serialize_cdr(m, "sensor_msgs/msg/LaserScan"))
            n["scan"] += 1
        cov36 = np.zeros(36)
        for t, x, y, yaw, vx, vy, wz in z["odom"]:
            h, ns = header(t, "map")
            q = Q(x=0.0, y=0.0, z=math.sin(yaw / 2), w=math.cos(yaw / 2))
            P = T["geometry_msgs/msg/Pose"](position=T["geometry_msgs/msg/Point"](x=x, y=y, z=0.0), orientation=q)
            tw = T["geometry_msgs/msg/Twist"](linear=V3(x=vx, y=vy, z=0.0), angular=V3(x=0.0, y=0.0, z=wz))
            m = T["nav_msgs/msg/Odometry"](header=h, child_frame_id="base_link",
                                           pose=T["geometry_msgs/msg/PoseWithCovariance"](pose=P, covariance=cov36),
                                           twist=T["geometry_msgs/msg/TwistWithCovariance"](twist=tw, covariance=cov36))
            w.write(c_odom, ns, ts.serialize_cdr(m, "nav_msgs/msg/Odometry"))
            tf = T["geometry_msgs/msg/TransformStamped"](header=h, child_frame_id="base_link",
                                                         transform=T["geometry_msgs/msg/Transform"](
                                                             translation=V3(x=x, y=y, z=0.0), rotation=q))
            w.write(c_tf, ns, ts.serialize_cdr(T["tf2_msgs/msg/TFMessage"](transforms=[tf]), "tf2_msgs/msg/TFMessage"))
            n["odom"] += 1
        cov9 = np.zeros(9)
        for t, gx, gy, gz, ax, ay, az in z["imu"]:
            h, ns = header(t, "imu")
            m = T["sensor_msgs/msg/Imu"](header=h, orientation=Q(x=0.0, y=0.0, z=0.0, w=1.0),
                                         orientation_covariance=np.array([-1.0] + [0.0] * 8),
                                         angular_velocity=V3(x=gx, y=gy, z=gz), angular_velocity_covariance=cov9,
                                         linear_acceleration=V3(x=ax, y=ay, z=az), linear_acceleration_covariance=cov9)
            w.write(c_imu, ns, ts.serialize_cdr(m, "sensor_msgs/msg/Imu"))
            n["imu"] += 1
    return {"bag": out, "messages": n}


class Demo:
    """What ros2_sim.py calls (all methods are no-ops when the options are off)."""

    def __init__(self, args, rs, start, scan_geometry, scan_limits, scan_period, laser_xy):
        self.args = args
        self.drive = None
        self.rec = None
        if args.autodrive > 0.0:
            lay = getattr(args, "_duct_layout", None)
            if lay is None or lay.centerline_hall() is None:
                raise SystemExit("--autodrive needs --track <layout> with a 'centerline' in its track json")
            self.drive = AutoDrive(lay.centerline_hall(), args.autodrive, args.autodrive_lookahead)
        if args.record_dir:
            import time

            lay = getattr(args, "_duct_layout", None)
            angle_min, angle_inc, _ = scan_geometry
            self.rec = Recorder(args.record_dir, {
                "layout": lay.yaml_path if lay else "", "layout_name": lay.name if lay else "",
                "angle_min": float(angle_min), "angle_inc": float(angle_inc), "range_min": float(scan_limits[0]),
                "range_max": float(scan_limits[1]), "scan_period": float(scan_period), "laser_xy": list(laser_xy),
                "start": list(start), "t0_ns": time.time_ns(), "autodrive": args.autodrive})

    def command(self, rs, speed, steer, fresh):
        if self.drive is None:
            return speed, steer, fresh
        x, y, yaw = (float(t[0]) for t in rs.pose())
        v, d = self.drive(rs.time, x, y, yaw)
        return v, d, True

    def on_odom(self, *a):
        if self.rec:
            self.rec.on_odom(*a)

    def on_imu(self, t, gyro, acc):
        if self.rec:
            self.rec.on_imu(t, list(gyro), list(acc))

    def on_scan(self, t, ranges):
        if self.rec:
            self.rec.on_scan(t, ranges)

    def finish(self, summary: dict) -> None:
        if self.drive is not None:
            summary["autodrive"] = {"speed": self.args.autodrive, "laps": len(self.drive.lap_times),
                                    "lap_times_s": self.drive.lap_times, "progress_m": round(self.drive.progress, 2)}
            print(f"[demo] laps {len(self.drive.lap_times)}: {self.drive.lap_times}", flush=True)
        if self.rec is None:
            return
        if self.drive is not None:
            self.rec.meta["lap_times"] = self.drive.lap_times
        p = self.rec.save()
        summary["record"] = {"npz": p}
        # gif / bag are made after the simulator exits (ur-isaac demo, or python -m ur_isaac.demo <dir> gif,bag)
        print(f"[demo] recorded: {p}", flush=True)


def post(run_dir: str, kinds: str = "gif") -> dict:
    """After the run: GIF/PNG top view and/or ROS 2 bag from DIR/demo.npz."""
    out: dict = {}
    for k in filter(None, kinds.split(",")):
        if k == "gif":
            from ur_isaac.preview import run_gif

            out.update(run_gif(run_dir))
        elif k == "bag":
            out.update(write_bag(run_dir))
        else:
            raise SystemExit(f"--record: unknown kind {k!r} (gif, bag)")
    return out


if __name__ == "__main__":
    import sys

    print(json.dumps(post(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "gif"), indent=1))
