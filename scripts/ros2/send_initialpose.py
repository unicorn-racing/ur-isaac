"""Publish one pose on ``/initialpose`` with the ROS 2 runtime bundled with Isaac Sim (no host ROS).

    python scripts/ros2/send_initialpose.py --pose 1.76,-3.70,-0.06 --domain 87

``scripts/ros2_sim.py`` moves the car there and starts a new episode (with ``--steer-zero-std-deg``
a new steering zero offset is drawn). Use the same ``--domain`` and DDS as the simulator; with the
racing stack's launch files the simulator listens on ``--topic /sim/initialpose``.
"""
import argparse
import importlib.util
import math
import os
import sys
import time

_spec = importlib.util.spec_from_file_location(
    "ur_isaac_ros2", os.path.join(os.path.dirname(__file__), "..", "..", "ur_isaac", "ros2.py")
)
ros2 = importlib.util.module_from_spec(_spec)
sys.modules["ur_isaac_ros2"] = ros2
_spec.loader.exec_module(ros2)

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--pose", required=True, help="x,y,yaw of base_link in the map frame [m, m, rad]")
parser.add_argument("--topic", default="/initialpose")
parser.add_argument("--domain", type=int, default=None, help="ROS_DOMAIN_ID (default: from the environment)")
parser.add_argument("--rmw", default="rmw_cyclonedds_cpp")
parser.add_argument("--wait", type=float, default=5.0, help="how long to wait for a subscriber [s]")
args = parser.parse_args()
ros2.ensure_ros_environment(rmw=args.rmw, domain_id=args.domain)

import rclpy  # noqa: E402
from geometry_msgs.msg import PoseWithCovarianceStamped  # noqa: E402

x, y, yaw = (float(v) for v in args.pose.split(","))
rclpy.init()
node = rclpy.create_node("send_initialpose")
pub = node.create_publisher(PoseWithCovarianceStamped, args.topic, 10)
deadline = time.monotonic() + args.wait
while pub.get_subscription_count() == 0 and time.monotonic() < deadline:
    rclpy.spin_once(node, timeout_sec=0.05)
subscribers = pub.get_subscription_count()
msg = PoseWithCovarianceStamped()
msg.header.frame_id = "map"
msg.header.stamp = node.get_clock().now().to_msg()
msg.pose.pose.position.x, msg.pose.pose.position.y = x, y
msg.pose.pose.orientation.z, msg.pose.pose.orientation.w = math.sin(0.5 * yaw), math.cos(0.5 * yaw)
pub.publish(msg)
end = time.monotonic() + 0.5                      # let DDS deliver before the node goes away
while time.monotonic() < end:
    rclpy.spin_once(node, timeout_sec=0.05)
print(f"[send_initialpose] ({x:.2f},{y:.2f},{yaw:.2f}) on {args.topic} domain={os.environ.get('ROS_DOMAIN_ID', '0')}, "
      f"subscribers: {subscribers}", flush=True)
node.destroy_node()
rclpy.shutdown()
sys.exit(0 if subscribers > 0 else 1)
