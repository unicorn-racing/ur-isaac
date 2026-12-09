"""ROS 2 bridge for the racing simulation, driven from Python.

Isaac Sim 6.x ships a complete ROS 2 Jazzy runtime (``rclpy``, CycloneDDS and Fast DDS, the common
message packages and ``ackermann_msgs``) built for Python 3.12. This module uses it directly: the
simulation process creates an ``rclpy`` node and publishes the sensor data itself, so the host needs
no ROS installation and no OmniGraph. The racing stack runs elsewhere (for example in its Docker
image with ``--network host``) and sees ordinary topics.

Two steps:

1. Call :func:`ensure_ros_environment` at the very top of the script, before anything else is
   imported. The dynamic loader reads ``LD_LIBRARY_PATH`` only at process start, so when the ROS
   libraries are not on it yet the function sets the environment and re-executes the script.
2. Create a :class:`RacingRosBridge` and call its ``publish_*`` methods from the simulation loop.

The topic set mirrors the stack's ``gym_bridge`` (``/scan``, ``/car_state/odom``, ``/vesc/odom``,
``/tf``, ``/map``; subscribes to the Ackermann drive topic and ``/initialpose``) and adds the
sensors of the real car (``/livox/lidar``, ``/livox/imu``, ``/imu/data``, camera image).
"""
from __future__ import annotations

import array
import glob
import importlib.util
import math
import os
import sys
import time
from dataclasses import dataclass, field

import numpy as np

_BOOTSTRAP_FLAG = "UNICORN_SIM_ROS_BOOTSTRAPPED"


# ---------------------------------------------------------------------------------------------
# Environment
# ---------------------------------------------------------------------------------------------
def find_bundled_ros(distro: str = "jazzy") -> str | None:
    """Directory of the ROS 2 runtime bundled with the installed Isaac Sim, or None."""
    spec = importlib.util.find_spec("isaacsim")
    if spec is None or not spec.submodule_search_locations:
        return None
    root = list(spec.submodule_search_locations)[0]
    for pattern in (f"exts/isaacsim.ros2.core/{distro}", f"exts/isaacsim.ros2.*/{distro}"):
        for cand in sorted(glob.glob(os.path.join(root, pattern))):
            if os.path.isdir(os.path.join(cand, "lib")) and os.path.isdir(os.path.join(cand, "rclpy")):
                return cand
    return None


def ensure_ros_environment(
    rmw: str = "rmw_cyclonedds_cpp", domain_id: int | None = None, distro: str = "jazzy"
) -> str:
    """Make ``import rclpy`` work, re-executing the script once if needed.

    A sourced system ROS 2 is used as it is. Otherwise the runtime bundled with Isaac Sim is put on
    ``LD_LIBRARY_PATH`` / ``PYTHONPATH`` and the script restarts itself with the same arguments.

    Args:
        rmw: DDS implementation; must match the other processes (the stack uses CycloneDDS).
        domain_id: ``ROS_DOMAIN_ID`` to set; ``None`` keeps the environment's value.
        distro: Bundled distribution to use.

    Returns:
        ``"system"`` or the path of the bundled runtime in use.
    """
    if domain_id is not None:
        os.environ["ROS_DOMAIN_ID"] = str(domain_id)
    os.environ.setdefault("RMW_IMPLEMENTATION", rmw)
    if os.environ.get("AMENT_PREFIX_PATH"):
        return "system"
    ros = find_bundled_ros(distro)
    if ros is None:
        raise RuntimeError(
            "No ROS 2 runtime found: Isaac Sim's bundled ROS 2 is missing and no system ROS 2 is sourced."
        )
    lib, pyp = os.path.join(ros, "lib"), os.path.join(ros, "rclpy")
    ld = os.environ.get("LD_LIBRARY_PATH", "")
    if lib not in ld.split(":"):
        if os.environ.get(_BOOTSTRAP_FLAG):
            raise RuntimeError(f"LD_LIBRARY_PATH still lacks {lib} after the restart.")
        env = dict(os.environ)
        env["LD_LIBRARY_PATH"] = f"{lib}:{ld}" if ld else lib
        env["PYTHONPATH"] = f"{pyp}:{env['PYTHONPATH']}" if env.get("PYTHONPATH") else pyp
        env["ROS_DISTRO"] = distro
        env[_BOOTSTRAP_FLAG] = "1"
        sys.stdout.flush()
        sys.stderr.flush()
        os.execve(sys.executable, [sys.executable] + sys.argv, env)
    if pyp not in sys.path:
        sys.path.insert(0, pyp)
    os.environ.setdefault("ROS_DISTRO", distro)
    return ros


# ---------------------------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------------------------
def quat_xyzw_from_yaw(yaw: float) -> tuple[float, float, float, float]:
    return (0.0, 0.0, math.sin(0.5 * yaw), math.cos(0.5 * yaw))


def yaw_from_quat_xyzw(x: float, y: float, z: float, w: float) -> float:
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def _f32_array(values: np.ndarray) -> array.array:
    out = array.array("f")
    out.frombytes(np.ascontiguousarray(values, dtype=np.float32).tobytes())
    return out


def _u8_array(buf: bytes | np.ndarray) -> array.array:
    out = array.array("B")
    out.frombytes(buf if isinstance(buf, (bytes, bytearray)) else np.ascontiguousarray(buf).tobytes())
    return out


# Layout of livox_ros_driver2's PointCloud2 (PointXYZRTLT): x y z intensity tag line timestamp.
LIVOX_POINT_DTYPE = np.dtype(
    {
        "names": ["x", "y", "z", "intensity", "tag", "line", "timestamp"],
        "formats": ["<f4", "<f4", "<f4", "<f4", "u1", "u1", "<f8"],
        "offsets": [0, 4, 8, 12, 16, 17, 18],
        "itemsize": 26,
    }
)


@dataclass
class RosBridgeCfg:
    """Topics, frames and rates of :class:`RacingRosBridge`."""

    node_name: str = "isaac_bridge"
    # --- inputs
    drive_topic: str = "/vesc/ackermann_cmd"
    initialpose_topic: str = "/initialpose"
    drive_timeout_s: float = 0.25
    """A command older than this is replaced by zero speed (the car coasts to a stop)."""
    # --- outputs shared with gym_bridge
    scan_topic: str = "/scan"
    odom_topic: str = "/car_state/odom"
    wheel_odom_topic: str = "/vesc/odom"
    map_topic: str = "/map"
    publish_map_base_tf: bool = True
    """Publish ``map -> base_link`` from the true pose, as ``gym_bridge`` does. Turn this off
    when a localization node owns that transform."""
    # --- sensors of the real car
    points_topic: str = "/livox/lidar"
    livox_imu_topic: str = "/livox/imu"
    imu_topic: str = "/imu/data"
    image_topic: str = "/camera/image_raw"
    camera_info_topic: str = "/camera/camera_info"
    depth_topic: str = "/camera/depth/image_raw"
    events_topic: str = "/pitwall/events"
    """Text events, as ``gym_bridge`` sends them (``ego: WALL collision``)."""
    # --- frames
    map_frame: str = "map"
    odom_frame: str = "odom"
    base_frame: str = "base_link"
    laser_frame: str = "laser"
    livox_frame: str = "livox_frame"
    imu_frame: str = "imu"
    camera_frame: str = "camera"
    camera_optical_frame: str = "camera_optical"
    # --- time
    use_sim_time: bool = False
    """False: stamps are wall-clock time (the simulation must then run in real time, as the
    stack's own simulator does; which wall-clock instant is the caller's choice, see
    :meth:`RacingRosBridge.stamp` and :meth:`RacingRosBridge.stamp_ns`). True: stamp with
    simulation time and publish ``/clock``."""
    static_transforms: dict[str, tuple[tuple[float, float, float], tuple[float, float, float, float]]] = field(
        default_factory=dict
    )
    """``child_frame -> ((x, y, z), (qx, qy, qz, qw))`` relative to ``base_frame``, sent on ``/tf_static``."""


class RacingRosBridge:
    """An ``rclpy`` node that carries the simulation's inputs and outputs."""

    def __init__(self, cfg: RosBridgeCfg):
        import rclpy
        from ackermann_msgs.msg import AckermannDriveStamped
        from geometry_msgs.msg import PoseWithCovarianceStamped
        from nav_msgs.msg import OccupancyGrid, Odometry
        from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
        from rosgraph_msgs.msg import Clock
        from sensor_msgs.msg import CameraInfo, Image, Imu, LaserScan, PointCloud2
        from tf2_msgs.msg import TFMessage

        self.cfg = cfg
        self._rclpy = rclpy
        if not rclpy.ok():
            rclpy.init(args=None)
        self.node = rclpy.create_node(cfg.node_name)
        self._msg = {
            "scan": LaserScan, "odom": Odometry, "grid": OccupancyGrid, "tf": TFMessage, "clock": Clock,
            "points": PointCloud2, "imu": Imu, "image": Image, "info": CameraInfo,
        }
        latched = QoSProfile(
            depth=1, history=HistoryPolicy.KEEP_LAST,
            reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.TRANSIENT_LOCAL,
        )
        best_effort = QoSProfile(
            depth=5, history=HistoryPolicy.KEEP_LAST,
            reliability=ReliabilityPolicy.BEST_EFFORT, durability=DurabilityPolicy.VOLATILE,
        )
        n = self.node
        self._pub_scan = n.create_publisher(LaserScan, cfg.scan_topic, 10)
        self._pub_odom = n.create_publisher(Odometry, cfg.odom_topic, 10)
        self._pub_wheel_odom = n.create_publisher(Odometry, cfg.wheel_odom_topic, 10)
        self._pub_map = n.create_publisher(OccupancyGrid, cfg.map_topic, latched)
        self._pub_tf = n.create_publisher(TFMessage, "/tf", 100)
        self._pub_tf_static = n.create_publisher(TFMessage, "/tf_static", latched)
        self._pub_clock = n.create_publisher(Clock, "/clock", 10) if cfg.use_sim_time else None
        self._pub_points = n.create_publisher(PointCloud2, cfg.points_topic, 5)
        self._pub_livox_imu = n.create_publisher(Imu, cfg.livox_imu_topic, 50)
        self._pub_imu = n.create_publisher(Imu, cfg.imu_topic, 50)
        self._pub_image = n.create_publisher(Image, cfg.image_topic, 5)
        self._pub_depth = n.create_publisher(Image, cfg.depth_topic, 5)
        self._pub_info = n.create_publisher(CameraInfo, cfg.camera_info_topic, 5)
        from std_msgs.msg import String

        self._String = String
        self._pub_events = n.create_publisher(String, cfg.events_topic, 50)

        self._cmd_speed = 0.0
        self._cmd_steer = 0.0
        self._cmd_wall_time = -1.0e9
        self.cmd_count = 0
        self._events = 0
        self._pending_reset: tuple[float, float, float] | None = None
        n.create_subscription(AckermannDriveStamped, cfg.drive_topic, self._on_drive, 10)
        # RViz publishes /initialpose reliably; a best-effort subscription accepts both kinds.
        n.create_subscription(PoseWithCovarianceStamped, cfg.initialpose_topic, self._on_initialpose, best_effort)
        self.published: dict[str, int] = {}
        # Reused message objects: building an Odometry or Imu from scratch costs more than sending it.
        self._imu_msgs = {False: Imu(), True: Imu()}
        for livox, m in self._imu_msgs.items():
            m.header.frame_id = cfg.livox_frame if livox else cfg.imu_frame
            m.orientation_covariance[0] = -1.0  # no orientation estimate
        self._odom_msgs = {}
        for key, frame in (("true", cfg.map_frame), ("wheel", cfg.odom_frame)):
            m = Odometry()
            m.header.frame_id = frame
            m.child_frame_id = cfg.base_frame
            self._odom_msgs[key] = m
        from geometry_msgs.msg import TransformStamped

        self._map_base_tf = TransformStamped()
        self._map_base_tf.header.frame_id = cfg.map_frame
        self._map_base_tf.child_frame_id = cfg.base_frame
        self._map_base_tf_msg = TFMessage()
        self._map_base_tf_msg.transforms = [self._map_base_tf]
        self._executor = None
        self._spin_thread = None
        if cfg.static_transforms:
            self.publish_static_transforms(cfg.static_transforms)

    def start_spinning(self) -> None:
        """Handle incoming messages on a background thread.

        ``rclpy.spin_once`` costs close to a millisecond per call, which is too much inside a
        200 Hz simulation loop. The callbacks only store a few numbers, so a thread is safe.
        """
        import threading

        from rclpy.executors import SingleThreadedExecutor

        if self._spin_thread is not None:
            return
        self._executor = SingleThreadedExecutor()
        self._executor.add_node(self.node)
        self._spin_thread = threading.Thread(target=self._spin_forever, name="ros2-spin", daemon=True)
        self._spin_thread.start()

    def _spin_forever(self) -> None:
        try:
            self._executor.spin()
        except Exception:
            pass

    # ------------------------------------------------------------------ inputs
    def _on_drive(self, msg) -> None:
        self._cmd_speed = float(msg.drive.speed)
        self._cmd_steer = float(msg.drive.steering_angle)
        self._cmd_wall_time = time.monotonic()
        self.cmd_count += 1
        self._events += 1

    def _on_initialpose(self, msg) -> None:
        p, q = msg.pose.pose.position, msg.pose.pose.orientation
        self._pending_reset = (float(p.x), float(p.y), yaw_from_quat_xyzw(q.x, q.y, q.z, q.w))
        self._events += 1

    def spin(self, max_callbacks: int = 32) -> None:
        """Run the callbacks that are ready, without blocking (no-op once :meth:`start_spinning` ran)."""
        if self._spin_thread is not None:
            return
        for _ in range(max_callbacks):
            before = self._events
            self._rclpy.spin_once(self.node, timeout_sec=0.0)
            if self._events == before:
                break

    def command(self) -> tuple[float, float, bool]:
        """Latest ``(speed [m/s], steering angle [rad], fresh)``; stale commands give zero speed."""
        fresh = (time.monotonic() - self._cmd_wall_time) <= self.cfg.drive_timeout_s
        if not fresh:
            return 0.0, self._cmd_steer, False
        return self._cmd_speed, self._cmd_steer, True

    def take_reset(self) -> tuple[float, float, float] | None:
        """Pose requested on ``/initialpose`` since the last call, or None."""
        out, self._pending_reset = self._pending_reset, None
        return out

    # ------------------------------------------------------------------ time
    def stamp(self, sim_time: float):
        """ROS time for a message produced at simulation time ``sim_time``: the simulation time
        itself with ``use_sim_time``, else the wall clock at the moment of the call."""
        from builtin_interfaces.msg import Time

        if self.cfg.use_sim_time:
            sec = int(math.floor(sim_time))
            return Time(sec=sec, nanosec=min(int(round((sim_time - sec) * 1e9)), 999_999_999))
        return self.node.get_clock().now().to_msg()

    @staticmethod
    def stamp_ns(ns: int):
        """ROS time of an instant given in integer nanoseconds (for example a wall-clock anchor plus
        the simulation time of a step, so that stamp intervals are exact multiples of the step)."""
        from builtin_interfaces.msg import Time

        sec, nsec = divmod(int(ns), 1_000_000_000)
        return Time(sec=sec, nanosec=nsec)

    def publish_clock(self, sim_time: float) -> None:
        if self._pub_clock is None:
            return
        msg = self._msg["clock"]()
        msg.clock = self.stamp(sim_time)
        self._pub_clock.publish(msg)

    def _count(self, key: str) -> None:
        self.published[key] = self.published.get(key, 0) + 1

    # ------------------------------------------------------------------ outputs
    def publish_scan(
        self, stamp, ranges: np.ndarray, angle_min: float, angle_increment: float,
        range_min: float, range_max: float, scan_time: float, time_increment: float = 0.0,
    ) -> None:
        """``sensor_msgs/LaserScan``. ROS convention: ``stamp`` is the time of the first beam (``ranges[0]``) and beam
        i is measured ``i * time_increment`` after it (0 = all at once, as the simulator did before 2026-11-16)."""
        msg = self._msg["scan"]()
        msg.header.stamp = stamp
        msg.header.frame_id = self.cfg.laser_frame
        msg.angle_min = float(angle_min)
        msg.angle_max = float(angle_min + angle_increment * (len(ranges) - 1))
        msg.angle_increment = float(angle_increment)
        msg.time_increment = float(time_increment)
        msg.scan_time = float(scan_time)
        msg.range_min = float(range_min)
        msg.range_max = float(range_max)
        msg.ranges = _f32_array(ranges)
        self._pub_scan.publish(msg)
        self._count("scan")

    def _odom_msg(self, stamp, frame: str, x, y, yaw, vx, vy, yaw_rate, z: float = 0.0):
        msg = self._msg["odom"]()
        msg.header.stamp = stamp
        msg.header.frame_id = frame
        msg.child_frame_id = self.cfg.base_frame
        msg.pose.pose.position.x = float(x)
        msg.pose.pose.position.y = float(y)
        msg.pose.pose.position.z = float(z)
        qx, qy, qz, qw = quat_xyzw_from_yaw(float(yaw))
        o = msg.pose.pose.orientation
        o.x, o.y, o.z, o.w = qx, qy, qz, qw
        msg.twist.twist.linear.x = float(vx)
        msg.twist.twist.linear.y = float(vy)
        msg.twist.twist.angular.z = float(yaw_rate)
        return msg

    def _fill_odom(self, key: str, stamp, x, y, yaw, vx, vy, yaw_rate):
        msg = self._odom_msgs[key]
        msg.header.stamp = stamp
        p = msg.pose.pose
        p.position.x = float(x)
        p.position.y = float(y)
        p.orientation.z = math.sin(0.5 * yaw)
        p.orientation.w = math.cos(0.5 * yaw)
        t = msg.twist.twist
        t.linear.x = float(vx)
        t.linear.y = float(vy)
        t.angular.z = float(yaw_rate)
        return msg

    def publish_odom(self, stamp, x, y, yaw, vx, vy, yaw_rate) -> None:
        """True pose in the map frame with the body-frame twist (``gym_bridge`` convention)."""
        self._pub_odom.publish(self._fill_odom("true", stamp, x, y, yaw, vx, vy, yaw_rate))
        self._count("odom")
        if self.cfg.publish_map_base_tf:
            t = self._map_base_tf
            t.header.stamp = stamp
            t.transform.translation.x = float(x)
            t.transform.translation.y = float(y)
            t.transform.rotation.z = math.sin(0.5 * yaw)
            t.transform.rotation.w = math.cos(0.5 * yaw)
            self._pub_tf.publish(self._map_base_tf_msg)

    def publish_wheel_odom(self, stamp, x, y, yaw, vx, yaw_rate) -> None:
        """Dead-reckoned wheel odometry (what ``vesc_to_odom`` gives on the car)."""
        self._pub_wheel_odom.publish(self._fill_odom("wheel", stamp, x, y, yaw, vx, 0.0, yaw_rate))
        self._count("wheel_odom")

    def _transform(self, stamp, parent: str, child: str, xyz, quat_xyzw):
        from geometry_msgs.msg import TransformStamped

        t = TransformStamped()
        t.header.stamp = stamp
        t.header.frame_id = parent
        t.child_frame_id = child
        t.transform.translation.x, t.transform.translation.y, t.transform.translation.z = (float(v) for v in xyz)
        r = t.transform.rotation
        r.x, r.y, r.z, r.w = (float(v) for v in quat_xyzw)
        return t

    def publish_tf(self, stamp, parent: str, child: str, xyz, quat_xyzw) -> None:
        msg = self._msg["tf"]()
        msg.transforms = [self._transform(stamp, parent, child, xyz, quat_xyzw)]
        self._pub_tf.publish(msg)

    def publish_static_transforms(self, transforms: dict) -> None:
        stamp = self.node.get_clock().now().to_msg()
        msg = self._msg["tf"]()
        msg.transforms = [
            self._transform(stamp, self.cfg.base_frame, child, xyz, quat) for child, (xyz, quat) in transforms.items()
        ]
        self._pub_tf_static.publish(msg)

    def publish_map(self, stamp, data: np.ndarray, width: int, height: int, resolution: float, origin) -> None:
        msg = self._msg["grid"]()
        msg.header.stamp = stamp
        msg.header.frame_id = self.cfg.map_frame
        msg.info.resolution = float(resolution)
        msg.info.width = int(width)
        msg.info.height = int(height)
        msg.info.origin.position.x = float(origin[0])
        msg.info.origin.position.y = float(origin[1])
        qx, qy, qz, qw = quat_xyzw_from_yaw(float(origin[2]))
        o = msg.info.origin.orientation
        o.x, o.y, o.z, o.w = qx, qy, qz, qw
        buf = array.array("b")
        buf.frombytes(np.ascontiguousarray(data, dtype=np.int8).tobytes())
        msg.data = buf
        self._pub_map.publish(msg)
        self._count("map")

    def publish_points(
        self, stamp, stamp_seconds: float, xyz: np.ndarray, point_times: np.ndarray | None = None,
        intensity: np.ndarray | None = None,
    ) -> None:
        """Point cloud in the lidar frame with the layout of ``livox_ros_driver2``.

        Args:
            stamp: Header stamp (start of the scan, as the Livox driver does).
            stamp_seconds: The same instant in seconds; per-point ``timestamp`` is absolute, in ns.
            xyz: Points in the lidar frame, shape (N, 3).
            point_times: Offset of each point from the scan start [s], shape (N,).
            intensity: Reflectivity, shape (N,).
        """
        from sensor_msgs.msg import PointField

        n = int(xyz.shape[0])
        cloud = np.zeros(n, dtype=LIVOX_POINT_DTYPE)
        cloud["x"], cloud["y"], cloud["z"] = xyz[:, 0], xyz[:, 1], xyz[:, 2]
        cloud["intensity"] = 100.0 if intensity is None else intensity
        cloud["timestamp"] = stamp_seconds * 1e9 + (0.0 if point_times is None else point_times * 1e9)
        msg = self._msg["points"]()
        msg.header.stamp = stamp
        msg.header.frame_id = self.cfg.livox_frame
        msg.height = 1
        msg.width = n
        msg.fields = [
            PointField(name="x", offset=0, datatype=PointField.FLOAT32, count=1),
            PointField(name="y", offset=4, datatype=PointField.FLOAT32, count=1),
            PointField(name="z", offset=8, datatype=PointField.FLOAT32, count=1),
            PointField(name="intensity", offset=12, datatype=PointField.FLOAT32, count=1),
            PointField(name="tag", offset=16, datatype=PointField.UINT8, count=1),
            PointField(name="line", offset=17, datatype=PointField.UINT8, count=1),
            PointField(name="timestamp", offset=18, datatype=PointField.FLOAT64, count=1),
        ]
        msg.is_bigendian = False
        msg.point_step = LIVOX_POINT_DTYPE.itemsize
        msg.row_step = msg.point_step * n
        msg.is_dense = True
        msg.data = _u8_array(cloud.tobytes())
        self._pub_points.publish(msg)
        self._count("points")

    def publish_imu(self, stamp, gyro, accel, livox: bool = False, accel_in_g: bool = False) -> None:
        """Angular velocity [rad/s] and specific force [m/s^2] in the IMU frame.

        ``livox=True`` publishes on the Livox IMU topic; the real Livox IMU reports acceleration in
        g, which ``accel_in_g`` reproduces.
        """
        msg = self._imu_msgs[livox]
        msg.header.stamp = stamp
        w = msg.angular_velocity
        w.x, w.y, w.z = float(gyro[0]), float(gyro[1]), float(gyro[2])
        scale = 1.0 / 9.80665 if accel_in_g else 1.0
        a = msg.linear_acceleration
        a.x, a.y, a.z = float(accel[0]) * scale, float(accel[1]) * scale, float(accel[2]) * scale
        (self._pub_livox_imu if livox else self._pub_imu).publish(msg)
        self._count("livox_imu" if livox else "imu")

    def publish_image(self, stamp, rgb: np.ndarray) -> None:
        """RGB image, uint8, shape (H, W, 3)."""
        msg = self._msg["image"]()
        msg.header.stamp = stamp
        msg.header.frame_id = self.cfg.camera_optical_frame
        msg.height, msg.width = int(rgb.shape[0]), int(rgb.shape[1])
        msg.encoding = "rgb8"
        msg.is_bigendian = 0
        msg.step = msg.width * 3
        msg.data = _u8_array(rgb)
        self._pub_image.publish(msg)
        self._count("image")

    def publish_depth(self, stamp, depth_m: np.ndarray) -> None:
        """Depth image in metres, float32, shape (H, W) (encoding ``32FC1``)."""
        msg = self._msg["image"]()
        msg.header.stamp = stamp
        msg.header.frame_id = self.cfg.camera_optical_frame
        msg.height, msg.width = int(depth_m.shape[0]), int(depth_m.shape[1])
        msg.encoding = "32FC1"
        msg.is_bigendian = 0
        msg.step = msg.width * 4
        msg.data = _u8_array(np.ascontiguousarray(depth_m, dtype=np.float32))
        self._pub_depth.publish(msg)
        self._count("depth")

    def publish_camera_info(self, stamp, width: int, height: int, fx: float, fy: float, cx: float, cy: float) -> None:
        msg = self._msg["info"]()
        msg.header.stamp = stamp
        msg.header.frame_id = self.cfg.camera_optical_frame
        msg.width, msg.height = int(width), int(height)
        msg.distortion_model = "plumb_bob"
        msg.d = [0.0, 0.0, 0.0, 0.0, 0.0]
        msg.k = [fx, 0.0, cx, 0.0, fy, cy, 0.0, 0.0, 1.0]
        msg.r = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]
        msg.p = [fx, 0.0, cx, 0.0, 0.0, fy, cy, 0.0, 0.0, 0.0, 1.0, 0.0]
        self._pub_info.publish(msg)

    def publish_event(self, text: str) -> None:
        self._pub_events.publish(self._String(data=text))
        self._count("events")

    def shutdown(self) -> None:
        try:
            if self._executor is not None:
                self._executor.shutdown(timeout_sec=0.5)
            self.node.destroy_node()
            if self._rclpy.ok():
                self._rclpy.shutdown()
        except Exception:
            pass


__all__ = [
    "find_bundled_ros", "ensure_ros_environment", "RosBridgeCfg", "RacingRosBridge",
    "quat_xyzw_from_yaw", "yaw_from_quat_xyzw", "LIVOX_POINT_DTYPE",
]
