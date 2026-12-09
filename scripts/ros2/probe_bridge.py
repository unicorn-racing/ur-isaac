"""Check the ROS 2 bridge without a simulator: publish every message type with synthetic data.

    python scripts/ros2/probe_bridge.py --seconds 10 --domain 77

Then, from a ROS 2 Jazzy environment on the same host (CycloneDDS, same ROS_DOMAIN_ID):
    ros2 topic hz /scan ; ros2 topic echo --once /car_state/odom
"""
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
import importlib.util

_spec = importlib.util.spec_from_file_location(
    "ur_isaac_ros2", os.path.join(os.path.dirname(__file__), "..", "..", "ur_isaac", "ros2.py")
)
ros2 = importlib.util.module_from_spec(_spec)
sys.modules["ur_isaac_ros2"] = ros2
_spec.loader.exec_module(ros2)

parser = argparse.ArgumentParser()
parser.add_argument("--seconds", type=float, default=10.0)
parser.add_argument("--domain", type=int, default=None)
parser.add_argument("--rmw", default="rmw_cyclonedds_cpp")
args = parser.parse_args()
runtime = ros2.ensure_ros_environment(rmw=args.rmw, domain_id=args.domain)

import numpy as np  # noqa: E402

bridge = ros2.RacingRosBridge(ros2.RosBridgeCfg(static_transforms={
    "laser": ((0.27, 0.0, 0.127), (0.0, 0.0, 0.0, 1.0)),
    "livox_frame": ((0.30, 0.0, 0.225), (0.0, 0.0, 0.0, 1.0)),
}))
print(f"[probe] ROS runtime: {runtime}  rmw={os.environ.get('RMW_IMPLEMENTATION')} domain={os.environ.get('ROS_DOMAIN_ID')}", flush=True)
rng = np.random.default_rng(0)
t0 = time.monotonic()
k = 0
spent = {"scan": 0.0, "points": 0.0, "image": 0.0}
while time.monotonic() - t0 < args.seconds:
    t = k * 0.005
    bridge.spin()
    st = bridge.stamp(t)
    bridge.publish_imu(st, (0.0, 0.0, 0.1), (0.0, 0.0, 9.81))
    if k % 4 == 0:
        bridge.publish_odom(st, 1.0 + 0.01 * k, 2.0, 0.3, 3.0, 0.1, 0.2)
        bridge.publish_wheel_odom(st, 0.01 * k, 0.0, 0.0, 3.0, 0.2)
    if k % 5 == 0:
        a = time.perf_counter()
        bridge.publish_scan(st, 1.0 + rng.random(1081), -2.356194, 0.004363323, 0.06, 20.0, 0.025)
        spent["scan"] += time.perf_counter() - a
    if k % 20 == 0:
        a = time.perf_counter()
        n = 24000
        bridge.publish_points(st, time.time(), rng.random((n, 3)).astype(np.float32), np.linspace(0, 0.1, n))
        spent["points"] += time.perf_counter() - a
    if k % 8 == 0:
        a = time.perf_counter()
        bridge.publish_image(st, rng.integers(0, 255, (480, 640, 3), dtype=np.uint8))
        bridge.publish_camera_info(st, 640, 480, 500.0, 500.0, 320.0, 240.0)
        spent["image"] += time.perf_counter() - a
    k += 1
    time.sleep(max(0.0, t0 + k * 0.005 - time.monotonic()))
print("[probe] published:", bridge.published, "commands received:", bridge.cmd_count, "last cmd:", bridge.command())
for key, s in spent.items():
    print(f"[probe] mean publish time {key}: {1e3 * s / max(1, bridge.published.get(key, 1)):.2f} ms")
bridge.shutdown()
