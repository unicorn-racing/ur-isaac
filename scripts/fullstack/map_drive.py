"""Drive the sim car around a duct layout's centre line for the SLAM mapping run (stands in for the human driver).

Pure pursuit on the layout's centre line (in the hall frame F) with the sim's true pose; publishes
ackermann_msgs/AckermannDriveStamped at 50 Hz. After --laps laps it stops, optionally calls the SLAM node's
``/slam/write_map`` (std_srvs/Trigger) and exits. Needs only rclpy, ackermann_msgs, nav_msgs, std_srvs, yaml, numpy
(the unicorn-rust:jazzy image has them): the layout maths is repeated here so the script runs without Isaac.

    python3 scripts/fullstack/map_drive.py --layout ur_isaac/worlds/duct/layouts/hall_oval_v1.yaml --speed 1.2 --laps 3 --write-map

Teleop note: the map comes from scans + wheel odometry + IMU only; the true pose here only replaces the person with the joystick.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time

import numpy as np
import yaml


def load_centerline(layout_yaml: str) -> np.ndarray:
    with open(layout_yaml) as f:
        y = yaml.safe_load(f)
    tp = y["track"] if os.path.isabs(y["track"]) else os.path.join(os.path.dirname(layout_yaml), y["track"])
    with open(tp) as f:
        c = np.asarray(json.load(f)["centerline"], dtype=float)
    t = y.get("transform", {}) or {}
    yaw = math.radians(float(t.get("yaw_deg", 0.0)))
    cy, sy = math.cos(yaw), math.sin(yaw)
    p = np.column_stack([t.get("x", 0.0) + cy * c[:, 0] - sy * c[:, 1], t.get("y", 0.0) + sy * c[:, 0] + cy * c[:, 1]])
    if np.hypot(*(p[-1] - p[0])) < 1e-6:
        p = p[:-1]
    return p


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--layout", required=True)
    ap.add_argument("--speed", type=float, default=1.2)
    ap.add_argument("--laps", type=float, default=3.0)
    ap.add_argument("--lookahead", type=float, default=1.0)
    ap.add_argument("--wheelbase", type=float, default=0.333)
    ap.add_argument("--max-steer", type=float, default=0.4)
    ap.add_argument("--odom-topic", default="/car_state/odom")
    ap.add_argument("--drive-topic", default="/vesc/ackermann_cmd")
    ap.add_argument("--write-map", action="store_true", help="call /slam/write_map after the laps")
    ap.add_argument("--settle", type=float, default=2.0, help="stand still this long before driving [s] (SLAM init)")
    ap.add_argument("--log", default="", help="json log of laps and the write_map answer")
    a = ap.parse_args()

    import rclpy
    from ackermann_msgs.msg import AckermannDriveStamped
    from nav_msgs.msg import Odometry
    from std_srvs.srv import Trigger

    path = load_centerline(a.layout)
    seg = np.hypot(*np.diff(np.vstack([path, path[:1]]), axis=0).T)
    s_of = np.concatenate([[0.0], np.cumsum(seg)[:-1]])
    L = float(seg.sum())
    rclpy.init()
    node = rclpy.create_node("map_drive")
    pub = node.create_publisher(AckermannDriveStamped, a.drive_topic, 10)
    state = {"pose": None}

    def on_odom(m):
        q = m.pose.pose.orientation
        yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
        state["pose"] = (m.pose.pose.position.x, m.pose.pose.position.y, yaw)

    node.create_subscription(Odometry, a.odom_topic, on_odom, 10)

    def send(v, d):
        msg = AckermannDriveStamped()
        msg.header.stamp = node.get_clock().now().to_msg()
        msg.drive.speed = float(v)
        msg.drive.steering_angle = float(d)
        pub.publish(msg)

    t0 = time.time()
    while state["pose"] is None and time.time() - t0 < 60:
        rclpy.spin_once(node, timeout_sec=0.1)
    if state["pose"] is None:
        raise SystemExit("map_drive: no odometry on " + a.odom_topic)
    print(f"[map_drive] centre line {L:.2f} m, start pose {state['pose']}", flush=True)
    t_settle = time.time() + a.settle
    while time.time() < t_settle:
        send(0.0, 0.0)
        rclpy.spin_once(node, timeout_sec=0.02)
    travelled, last_s, laps, lap_t = 0.0, None, [], time.time()
    period = 0.02
    nxt = time.time()
    while rclpy.ok():
        rclpy.spin_once(node, timeout_sec=0.0)
        x, y, yaw = state["pose"]
        i = int(np.argmin(np.hypot(path[:, 0] - x, path[:, 1] - y)))
        s = s_of[i]
        if last_s is not None:
            ds = s - last_s
            if ds < -L / 2:
                ds += L
            elif ds > L / 2:
                ds -= L
            travelled += ds
            if travelled >= (len(laps) + 1) * L:
                laps.append(round(time.time() - lap_t, 2))
                lap_t = time.time()
                print(f"[map_drive] lap {len(laps)}: {laps[-1]} s", flush=True)
        last_s = s
        if travelled >= a.laps * L:
            break
        # look-ahead point
        j = i
        while True:
            j = (j + 1) % len(path)
            if math.hypot(path[j, 0] - x, path[j, 1] - y) >= a.lookahead or j == i:
                break
        dx, dy = path[j, 0] - x, path[j, 1] - y
        ly = -math.sin(yaw) * dx + math.cos(yaw) * dy
        ld2 = dx * dx + dy * dy
        steer = math.atan2(2.0 * a.wheelbase * ly, ld2)
        send(a.speed, max(-a.max_steer, min(a.max_steer, steer)))
        nxt += period
        time.sleep(max(0.0, nxt - time.time()))
    for _ in range(100):
        send(0.0, 0.0)
        time.sleep(0.02)
    out = {"laps_s": laps, "centerline_m": L, "speed": a.speed}
    if a.write_map:
        cli = node.create_client(Trigger, "/slam/write_map")
        if cli.wait_for_service(timeout_sec=20.0):
            fut = cli.call_async(Trigger.Request())
            rclpy.spin_until_future_complete(node, fut, timeout_sec=300.0)
            r = fut.result()
            out["write_map"] = {"success": bool(r.success), "message": r.message} if r else {"success": False, "message": "timeout"}
        else:
            out["write_map"] = {"success": False, "message": "/slam/write_map not available"}
        print(f"[map_drive] write_map: {out['write_map']}", flush=True)
    if a.log:
        with open(a.log, "w") as f:
            json.dump(out, f, indent=1)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
