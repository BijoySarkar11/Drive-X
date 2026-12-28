"""CARLA 0.9.16 ROS 2 Jazzy interface node.

Spawns the ego vehicle and virtual sensors in CARLA, steps the simulator in
synchronous mode, converts all data from CARLA's left-handed coordinate frame to
standard ROS 2 (REP-103 / REP-105) messages and TF2 frames, and applies
Ackermann steering/throttle/brake commands.
"""

import math
import queue
import random
from typing import Dict, List, Optional

import carla
import rclpy
from ackermann_msgs.msg import AckermannDriveStamped
from builtin_interfaces.msg import Time
from cv_bridge import CvBridge
from derived_object_msgs.msg import Object, ObjectArray
from geometry_msgs.msg import TransformStamped
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rosgraph_msgs.msg import Clock
from sensor_msgs.msg import CameraInfo, Image, Imu, NavSatFix, NavSatStatus, PointCloud2
from std_msgs.msg import Header
from tf2_ros import StaticTransformBroadcaster, TransformBroadcaster

from carla_interface.transforms import (
    build_camera_info,
    carla_lidar_to_pointcloud2,
    carla_location_to_ros,
    carla_radar_detections_to_base_link,
    carla_rotation_to_ros_rpy,
    decode_carla_depth_meters,
    decode_carla_rgb,
    euler_to_quaternion,
    make_static_transform,
    numpy_xyzi_to_pointcloud2,
    quat_multiply,
    world_to_body_velocity,
)


def _sim_time_to_msg(elapsed_seconds: float) -> Time:
    sec = int(elapsed_seconds)
    nanosec = int((elapsed_seconds - sec) * 1e9)
    t = Time()
    t.sec = max(0, sec)
    t.nanosec = max(0, min(999_999_999, nanosec))
    return t


def _latest_from_queue(q: queue.Queue):
    item = None
    while True:
        try:
            item = q.get_nowait()
        except queue.Empty:
            break
    return item


class CarlaBridgeNode(Node):
    """Synchronous CARLA 0.9.16 bridge publishing standard ROS 2 sensor streams."""

    def __init__(self) -> None:
        super().__init__("carla_bridge_node")
        self._declare_parameters()
        self._bridge = CvBridge()
        self._actors: List[carla.Actor] = []
        self._ego: Optional[carla.Vehicle] = None
        self._world: Optional[carla.World] = None
        self._client: Optional[carla.Client] = None
        self._tm = None
        self._original_settings: Optional[carla.WorldSettings] = None
        self._latest_cmd: Optional[AckermannDriveStamped] = None
        self._driver_pairs: List[Tuple[carla.Actor, carla.Actor]] = []
        self._driver_scan_tick = 0

        self._queues: Dict[str, queue.Queue] = {
            "rgb": queue.Queue(maxsize=2),
            "rear_rgb": queue.Queue(maxsize=2),
            "depth": queue.Queue(maxsize=2),
            "lidar": queue.Queue(maxsize=2),
            "rear_radar": queue.Queue(maxsize=2),
            "left_radar": queue.Queue(maxsize=2),
            "right_radar": queue.Queue(maxsize=2),
            "gnss": queue.Queue(maxsize=2),
            "imu": queue.Queue(maxsize=2),
        }

        self._init_publishers_and_subscribers()
        self._connect_and_spawn()
        self._publish_static_tf()

        dt = float(self.get_parameter("fixed_delta_seconds").value)
        self._timer = self.create_timer(dt, self._on_tick)
        self.get_logger().info(
            f"carla_bridge_node ready at {1.0 / dt:.1f} Hz (town={self.get_parameter('town').value})."
        )

    def _declare_parameters(self) -> None:
        defaults = {
            "host": "localhost",
            "port": 2000,
            "timeout_s": 15.0,
            "town": "Town01",
            "fixed_delta_seconds": 0.05,
            "vehicle_blueprint": "vehicle.tesla.model3",
            "role_name": "ego_vehicle",
            "spawn_point_index": 0,
            "max_steer_angle_rad": 1.22173,
            "follow_spectator": True,
            "control_topic": "/vehicle/control",
            "publish_eval_ground_truth": True,
            "enable_traffic_manager": True,
            "tm_port": 8000,
            "rgb_camera.width": 640,
            "rgb_camera.height": 480,
            "rgb_camera.fov_deg": 90.0,
            "rgb_camera.x": 1.6,
            "rgb_camera.y": 0.0,
            "rgb_camera.z": 1.45,
            "rgb_camera.pitch_deg": -5.0,
            "depth_camera.width": 640,
            "depth_camera.height": 480,
            "depth_camera.fov_deg": 90.0,
            "depth_camera.x": 1.6,
            "depth_camera.y": 0.0,
            "depth_camera.z": 1.45,
            "depth_camera.pitch_deg": -5.0,
            "lidar.channels": 64,
            "lidar.points_per_second": 320000,
            "lidar.rotation_frequency": 20.0,
            "lidar.range_m": 80.0,
            "lidar.upper_fov_deg": 10.0,
            "lidar.lower_fov_deg": -32.0,
            "lidar.x": 0.0,
            "lidar.y": 0.0,
            "lidar.z": 2.1,
            "rear_camera.width": 480,
            "rear_camera.height": 360,
            "rear_camera.fov_deg": 105.0,
            "rear_camera.x": -2.1,
            "rear_camera.y": 0.0,
            "rear_camera.z": 1.45,
            "rear_camera.pitch_deg": -5.0,
            "rear_camera.yaw_deg": 180.0,
            "rear_radar.x": -2.2,
            "rear_radar.y": 0.0,
            "rear_radar.z": 0.75,
            "rear_radar.yaw_deg": 180.0,
            "rear_radar.horizontal_fov_deg": 110.0,
            "rear_radar.vertical_fov_deg": 25.0,
            "rear_radar.range_m": 35.0,
            "rear_radar.points_per_second": 4000,
            "left_radar.x": 0.0,
            "left_radar.y": -0.95,
            "left_radar.z": 0.75,
            "left_radar.yaw_deg": -90.0,
            "left_radar.horizontal_fov_deg": 110.0,
            "left_radar.vertical_fov_deg": 25.0,
            "left_radar.range_m": 25.0,
            "left_radar.points_per_second": 3500,
            "right_radar.x": 0.0,
            "right_radar.y": 0.95,
            "right_radar.z": 0.75,
            "right_radar.yaw_deg": 90.0,
            "right_radar.horizontal_fov_deg": 110.0,
            "right_radar.vertical_fov_deg": 25.0,
            "right_radar.range_m": 25.0,
            "right_radar.points_per_second": 3500,
            "gnss.x": 0.0,
            "gnss.y": 0.0,
            "gnss.z": 2.0,
            "imu.x": 0.0,
            "imu.y": 0.0,
            "imu.z": 1.0,
        }
        for key, val in defaults.items():
            self.declare_parameter(key, val)

    def _init_publishers_and_subscribers(self) -> None:
        self._clock_pub = self.create_publisher(Clock, "/clock", 10)
        self._rgb_pub = self.create_publisher(Image, "/camera/rgb/image", 10)
        self._rgb_info_pub = self.create_publisher(CameraInfo, "/camera/rgb/camera_info", 10)
        self._rear_rgb_pub = self.create_publisher(Image, "/camera/rear/image", 10)
        self._rear_rgb_info_pub = self.create_publisher(CameraInfo, "/camera/rear/camera_info", 10)
        self._depth_pub = self.create_publisher(Image, "/camera/depth/image", 10)
        self._depth_info_pub = self.create_publisher(CameraInfo, "/camera/depth/camera_info", 10)
        self._lidar_pub = self.create_publisher(PointCloud2, "/lidar/points", 10)
        self._radar_pub = self.create_publisher(PointCloud2, "/radar/surround_points", 10)
        self._imu_pub = self.create_publisher(Imu, "/imu/data", 20)
        self._gnss_pub = self.create_publisher(NavSatFix, "/gnss/fix", 10)
        self._odom_pub = self.create_publisher(Odometry, "/vehicle/odometry", 20)
        self._eval_gt_pub = self.create_publisher(ObjectArray, "/eval/ground_truth_actors", 10)

        self._tf_broadcaster = TransformBroadcaster(self)
        self._static_tf_broadcaster = StaticTransformBroadcaster(self)

        control_topic = str(self.get_parameter("control_topic").value)
        self.create_subscription(AckermannDriveStamped, control_topic, self._on_control, 10)

    def _on_control(self, msg: AckermannDriveStamped) -> None:
        self._latest_cmd = msg

    def _push_queue(self, name: str, data) -> None:
        q = self._queues[name]
        if q.full():
            try:
                q.get_nowait()
            except queue.Empty:
                pass
        q.put_nowait(data)

    def _connect_and_spawn(self) -> None:
        host = str(self.get_parameter("host").value)
        port = int(self.get_parameter("port").value)
        timeout_s = float(self.get_parameter("timeout_s").value)
        town = str(self.get_parameter("town").value)
        dt = float(self.get_parameter("fixed_delta_seconds").value)

        client = carla.Client(host, port)
        client.set_timeout(timeout_s)
        self._client = client
        world = client.get_world()
        current_map = world.get_map().name.split("/")[-1]
        if current_map != town:
            self.get_logger().info(f"Loading CARLA map {town} (current={current_map})...")
            world = client.load_world(town)

        self._world = world
        self._original_settings = world.get_settings()

        # Remove leftover ego vehicles from previous crashed runs if any exist.
        role_name = str(self.get_parameter("role_name").value)
        for actor in world.get_actors().filter("vehicle.*"):
            if actor.attributes.get("role_name") == role_name:
                self.get_logger().warn(f"Destroying stale ego vehicle id={actor.id}.")
                actor.destroy()

        settings = world.get_settings()
        settings.synchronous_mode = True
        settings.fixed_delta_seconds = dt
        world.apply_settings(settings)

        if bool(self.get_parameter("enable_traffic_manager").value):
            tm_port = int(self.get_parameter("tm_port").value)
            self._tm = client.get_trafficmanager(tm_port)
            self._tm.set_synchronous_mode(True)
            self._tm.set_global_distance_to_leading_vehicle(3.0)
            self._tm.global_percentage_speed_difference(20.0)

        bp_lib = world.get_blueprint_library()
        requested_bp = str(self.get_parameter("vehicle_blueprint").value)
        candidates = bp_lib.filter(requested_bp)
        if not candidates:
            self.get_logger().warn(f"Blueprint {requested_bp} not found; falling back to vehicle.*")
            candidates = bp_lib.filter("vehicle.*")
        ego_bp = candidates[0]
        ego_bp.set_attribute("role_name", role_name)
        if ego_bp.has_attribute("color"):
            ego_bp.set_attribute("color", random.choice(ego_bp.get_attribute("color").recommended_values))

        spawn_points = world.get_map().get_spawn_points()
        if not spawn_points:
            raise RuntimeError("CARLA map has no spawn points.")
        idx = int(self.get_parameter("spawn_point_index").value) % len(spawn_points)
        self._ego = world.try_spawn_actor(ego_bp, spawn_points[idx])
        if self._ego is None:
            for sp in spawn_points:
                self._ego = world.try_spawn_actor(ego_bp, sp)
                if self._ego is not None:
                    break
        if self._ego is None:
            raise RuntimeError("Failed to spawn ego vehicle at any spawn point.")
        self._actors.append(self._ego)
        self.get_logger().info(f"Spawned ego '{self._ego.type_id}' (id={self._ego.id}).")

        self._spawn_sensors(bp_lib, world)
        world.tick()

    def _spawn_sensors(self, bp_lib: carla.BlueprintLibrary, world: carla.World) -> None:
        # 1. RGB camera
        rgb_bp = bp_lib.find("sensor.camera.rgb")
        rgb_bp.set_attribute("image_size_x", str(self.get_parameter("rgb_camera.width").value))
        rgb_bp.set_attribute("image_size_y", str(self.get_parameter("rgb_camera.height").value))
        rgb_bp.set_attribute("fov", str(self.get_parameter("rgb_camera.fov_deg").value))
        rgb_tf = carla.Transform(
            carla.Location(
                x=float(self.get_parameter("rgb_camera.x").value),
                y=float(self.get_parameter("rgb_camera.y").value),
                z=float(self.get_parameter("rgb_camera.z").value),
            ),
            carla.Rotation(pitch=float(self.get_parameter("rgb_camera.pitch_deg").value)),
        )
        rgb_cam = world.spawn_actor(rgb_bp, rgb_tf, attach_to=self._ego)
        rgb_cam.listen(lambda data: self._push_queue("rgb", data))
        self._actors.append(rgb_cam)

        # 2. Depth camera (colocated with RGB)
        depth_bp = bp_lib.find("sensor.camera.depth")
        depth_bp.set_attribute("image_size_x", str(self.get_parameter("depth_camera.width").value))
        depth_bp.set_attribute("image_size_y", str(self.get_parameter("depth_camera.height").value))
        depth_bp.set_attribute("fov", str(self.get_parameter("depth_camera.fov_deg").value))
        depth_tf = carla.Transform(
            carla.Location(
                x=float(self.get_parameter("depth_camera.x").value),
                y=float(self.get_parameter("depth_camera.y").value),
                z=float(self.get_parameter("depth_camera.z").value),
            ),
            carla.Rotation(pitch=float(self.get_parameter("depth_camera.pitch_deg").value)),
        )
        depth_cam = world.spawn_actor(depth_bp, depth_tf, attach_to=self._ego)
        depth_cam.listen(lambda data: self._push_queue("depth", data))
        self._actors.append(depth_cam)

        # 3. Ray-cast LiDAR
        lidar_bp = bp_lib.find("sensor.lidar.ray_cast")
        lidar_bp.set_attribute("channels", str(self.get_parameter("lidar.channels").value))
        lidar_bp.set_attribute("points_per_second", str(self.get_parameter("lidar.points_per_second").value))
        lidar_bp.set_attribute("rotation_frequency", str(self.get_parameter("lidar.rotation_frequency").value))
        lidar_bp.set_attribute("range", str(self.get_parameter("lidar.range_m").value))
        lidar_bp.set_attribute("upper_fov", str(self.get_parameter("lidar.upper_fov_deg").value))
        lidar_bp.set_attribute("lower_fov", str(self.get_parameter("lidar.lower_fov_deg").value))
        lidar_tf = carla.Transform(
            carla.Location(
                x=float(self.get_parameter("lidar.x").value),
                y=float(self.get_parameter("lidar.y").value),
                z=float(self.get_parameter("lidar.z").value),
            )
        )
        lidar = world.spawn_actor(lidar_bp, lidar_tf, attach_to=self._ego)
        lidar.listen(lambda data: self._push_queue("lidar", data))
        self._actors.append(lidar)

        # 3b. Rear RGB camera (surround class verification for rear vehicles)
        rear_bp = bp_lib.find("sensor.camera.rgb")
        rear_bp.set_attribute("image_size_x", str(self.get_parameter("rear_camera.width").value))
        rear_bp.set_attribute("image_size_y", str(self.get_parameter("rear_camera.height").value))
        rear_bp.set_attribute("fov", str(self.get_parameter("rear_camera.fov_deg").value))
        rear_tf = carla.Transform(
            carla.Location(
                x=float(self.get_parameter("rear_camera.x").value),
                y=float(self.get_parameter("rear_camera.y").value),
                z=float(self.get_parameter("rear_camera.z").value),
            ),
            carla.Rotation(
                pitch=float(self.get_parameter("rear_camera.pitch_deg").value),
                yaw=float(self.get_parameter("rear_camera.yaw_deg").value),
            ),
        )
        rear_cam = world.spawn_actor(rear_bp, rear_tf, attach_to=self._ego)
        rear_cam.listen(lambda data: self._push_queue("rear_rgb", data))
        self._actors.append(rear_cam)

        # 3c. Surround side + rear radars (blind-spot & rear Doppler velocity, zero VRAM render cost)
        for rname in ("rear_radar", "left_radar", "right_radar"):
            rbp = bp_lib.find("sensor.other.radar")
            rbp.set_attribute("horizontal_fov", str(self.get_parameter(f"{rname}.horizontal_fov_deg").value))
            rbp.set_attribute("vertical_fov", str(self.get_parameter(f"{rname}.vertical_fov_deg").value))
            rbp.set_attribute("range", str(self.get_parameter(f"{rname}.range_m").value))
            rbp.set_attribute("points_per_second", str(self.get_parameter(f"{rname}.points_per_second").value))
            rtf = carla.Transform(
                carla.Location(
                    x=float(self.get_parameter(f"{rname}.x").value),
                    y=float(self.get_parameter(f"{rname}.y").value),
                    z=float(self.get_parameter(f"{rname}.z").value),
                ),
                carla.Rotation(yaw=float(self.get_parameter(f"{rname}.yaw_deg").value)),
            )
            radar = world.spawn_actor(rbp, rtf, attach_to=self._ego)
            radar.listen(lambda data, qn=rname: self._push_queue(qn, data))
            self._actors.append(radar)

        # 4. GNSS
        gnss_bp = bp_lib.find("sensor.other.gnss")
        gnss_tf = carla.Transform(
            carla.Location(
                x=float(self.get_parameter("gnss.x").value),
                y=float(self.get_parameter("gnss.y").value),
                z=float(self.get_parameter("gnss.z").value),
            )
        )
        gnss = world.spawn_actor(gnss_bp, gnss_tf, attach_to=self._ego)
        gnss.listen(lambda data: self._push_queue("gnss", data))
        self._actors.append(gnss)

        # 5. IMU
        imu_bp = bp_lib.find("sensor.other.imu")
        imu_tf = carla.Transform(
            carla.Location(
                x=float(self.get_parameter("imu.x").value),
                y=float(self.get_parameter("imu.y").value),
                z=float(self.get_parameter("imu.z").value),
            )
        )
        imu = world.spawn_actor(imu_bp, imu_tf, attach_to=self._ego)
        imu.listen(lambda data: self._push_queue("imu", data))
        self._actors.append(imu)

    def _publish_static_tf(self) -> None:
        stamp = self.get_clock().now().to_msg()
        # Optical frame rotation relative to base_link: Z forward, X right, Y down.
        q_opt = euler_to_quaternion(-math.pi / 2.0, 0.0, -math.pi / 2.0)

        def _cam_tf(prefix: str, child: str) -> TransformStamped:
            pitch_ros = -math.radians(float(self.get_parameter(f"{prefix}.pitch_deg").value))
            yaw_deg = float(self.get_parameter(f"{prefix}.yaw_deg").value) if self.has_parameter(f"{prefix}.yaw_deg") else 0.0
            yaw_ros = -math.radians(yaw_deg)
            q_mount = euler_to_quaternion(0.0, pitch_ros, yaw_ros)
            tf_msg = TransformStamped()
            tf_msg.header.stamp = stamp
            tf_msg.header.frame_id = "base_link"
            tf_msg.child_frame_id = child
            tf_msg.transform.translation.x = float(self.get_parameter(f"{prefix}.x").value)
            tf_msg.transform.translation.y = -float(self.get_parameter(f"{prefix}.y").value)
            tf_msg.transform.translation.z = float(self.get_parameter(f"{prefix}.z").value)
            tf_msg.transform.rotation = quat_multiply(q_mount, q_opt)
            return tf_msg

        transforms = [
            make_static_transform(stamp, "map", "odom", 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
            _cam_tf("rgb_camera", "camera_rgb_optical"),
            _cam_tf("rear_camera", "camera_rear_optical"),
            _cam_tf("depth_camera", "camera_depth_optical"),
            make_static_transform(
                stamp,
                "base_link",
                "lidar_link",
                float(self.get_parameter("lidar.x").value),
                -float(self.get_parameter("lidar.y").value),
                float(self.get_parameter("lidar.z").value),
                0.0,
                0.0,
                0.0,
            ),
            make_static_transform(
                stamp,
                "base_link",
                "gnss_link",
                float(self.get_parameter("gnss.x").value),
                -float(self.get_parameter("gnss.y").value),
                float(self.get_parameter("gnss.z").value),
                0.0,
                0.0,
                0.0,
            ),
            make_static_transform(
                stamp,
                "base_link",
                "imu_link",
                float(self.get_parameter("imu.x").value),
                -float(self.get_parameter("imu.y").value),
                float(self.get_parameter("imu.z").value),
                0.0,
                0.0,
                0.0,
            ),
        ]
        self._static_tf_broadcaster.sendTransform(transforms)

    def _apply_control(self) -> None:
        if self._ego is None:
            return
        ctrl = carla.VehicleControl()
        if self._latest_cmd is None:
            ctrl.brake = 1.0
            self._ego.apply_control(ctrl)
            return

        drive = self._latest_cmd.drive
        max_steer = max(1e-3, float(self.get_parameter("max_steer_angle_rad").value))
        # CARLA steer is positive-right; ROS Ackermann steering_angle is positive-left.
        ctrl.steer = max(-1.0, min(1.0, -float(drive.steering_angle) / max_steer))
        ctrl.reverse = float(drive.speed) < -0.05

        accel = float(drive.acceleration)
        if accel > 0.01:
            ctrl.throttle = max(0.0, min(1.0, accel / 3.0))
            ctrl.brake = 0.0
        elif accel < -0.01:
            ctrl.throttle = 0.0
            ctrl.brake = max(0.0, min(1.0, -accel / 6.0))
        elif abs(float(drive.speed)) < 0.05:
            ctrl.throttle = 0.0
            ctrl.brake = 0.5
        self._ego.apply_control(ctrl)

    def _sync_npc_drivers(self, dt: float) -> None:
        """Keep seated npc_driver walkers synced inside their cars on every 20Hz physics tick (zero lag)."""
        if self._world is None or self._client is None:
            return
        self._driver_scan_tick += 1
        if self._driver_scan_tick >= 20 or not self._driver_pairs:
            self._driver_scan_tick = 0
            actors = self._world.get_actors()
            veh_by_id = {v.id: v for v in actors.filter("vehicle.*") if v.is_alive}
            pairs = []
            for wk in actors.filter("walker.pedestrian.*"):
                if not wk.is_alive:
                    continue
                rn = str(wk.attributes.get("role_name", ""))
                if not rn.startswith("npc_driver:"):
                    continue
                try:
                    vid = int(rn.split(":", 1)[1])
                except (ValueError, IndexError):
                    continue
                veh = veh_by_id.get(vid)
                if veh is not None:
                    pairs.append((wk, veh))
            self._driver_pairs = pairs

        if not self._driver_pairs:
            return
        cmds = []
        for wk, veh in self._driver_pairs:
            if not wk.is_alive or not veh.is_alive:
                continue
            vtf = veh.get_transform()
            vvel = veh.get_velocity()
            fn, rn, un = vtf.get_forward_vector(), vtf.get_right_vector(), vtf.get_up_vector()
            # Predict 1 tick forward so ApplyTransform lands at the exact post-tick cabin seat
            pred_loc = carla.Location(
                x=vtf.location.x + vvel.x * dt + fn.x * 0.05 - rn.x * 0.35 + un.x * 0.14,
                y=vtf.location.y + vvel.y * dt + fn.y * 0.05 - rn.y * 0.35 + un.y * 0.14,
                z=vtf.location.z + vvel.z * dt + fn.z * 0.05 - rn.z * 0.35 + un.z * 0.14,
            )
            cmds.append(carla.command.ApplyTransform(wk.id, carla.Transform(pred_loc, vtf.rotation)))
        if cmds:
            try:
                self._client.apply_batch(cmds)
            except Exception:
                pass

    def _on_tick(self) -> None:
        if self._world is None or self._ego is None:
            return

        self._apply_control()
        dt = float(self.get_parameter("fixed_delta_seconds").value)
        self._sync_npc_drivers(dt)
        self._world.tick()
        snapshot = self._world.get_snapshot()
        stamp = _sim_time_to_msg(snapshot.timestamp.elapsed_seconds)

        clock_msg = Clock()
        clock_msg.clock = stamp
        self._clock_pub.publish(clock_msg)

        self._publish_odometry_and_tf(stamp)
        self._publish_sensors(stamp)

        if bool(self.get_parameter("follow_spectator").value):
            t = self._ego.get_transform()
            fwd = t.get_forward_vector()
            spec_tf = carla.Transform(
                t.location - fwd * 8.0 + carla.Location(z=4.2),
                carla.Rotation(pitch=-18.0, yaw=t.rotation.yaw),
            )
            self._world.get_spectator().set_transform(spec_tf)

        if bool(self.get_parameter("publish_eval_ground_truth").value):
            self._publish_ground_truth_actors(stamp)

    def _publish_odometry_and_tf(self, stamp: Time) -> None:
        tf_carla = self._ego.get_transform()
        vel_carla = self._ego.get_velocity()
        ang_carla = self._ego.get_angular_velocity()

        px, py, pz = carla_location_to_ros(tf_carla.location.x, tf_carla.location.y, tf_carla.location.z)
        roll, pitch, yaw = carla_rotation_to_ros_rpy(
            tf_carla.rotation.roll, tf_carla.rotation.pitch, tf_carla.rotation.yaw
        )
        q = euler_to_quaternion(roll, pitch, yaw)

        odom = Odometry()
        odom.header.stamp = stamp
        odom.header.frame_id = "odom"
        odom.child_frame_id = "base_link"
        odom.pose.pose.position.x = px
        odom.pose.pose.position.y = py
        odom.pose.pose.position.z = pz
        odom.pose.pose.orientation = q

        vx, vy, vz = carla_location_to_ros(vel_carla.x, vel_carla.y, vel_carla.z)
        odom.twist.twist.linear = world_to_body_velocity(vx, vy, vz, roll, pitch, yaw)
        odom.twist.twist.angular.x = math.radians(ang_carla.x)
        odom.twist.twist.angular.y = -math.radians(ang_carla.y)
        odom.twist.twist.angular.z = -math.radians(ang_carla.z)
        self._odom_pub.publish(odom)

        dyn_tf = TransformStamped()
        dyn_tf.header.stamp = stamp
        dyn_tf.header.frame_id = "odom"
        dyn_tf.child_frame_id = "base_link"
        dyn_tf.transform.translation.x = px
        dyn_tf.transform.translation.y = py
        dyn_tf.transform.translation.z = pz
        dyn_tf.transform.rotation = q
        self._tf_broadcaster.sendTransform(dyn_tf)

    def _publish_sensors(self, stamp: Time) -> None:
        rgb_data = _latest_from_queue(self._queues["rgb"])
        if rgb_data is not None:
            h = Header(stamp=stamp, frame_id="camera_rgb_optical")
            bgr = decode_carla_rgb(rgb_data.raw_data, rgb_data.width, rgb_data.height)
            img_msg = self._bridge.cv2_to_imgmsg(bgr, encoding="bgr8")
            img_msg.header = h
            self._rgb_pub.publish(img_msg)
            self._rgb_info_pub.publish(
                build_camera_info(h, rgb_data.width, rgb_data.height, float(rgb_data.fov))
            )

        depth_data = _latest_from_queue(self._queues["depth"])
        if depth_data is not None:
            h = Header(stamp=stamp, frame_id="camera_depth_optical")
            depth_m = decode_carla_depth_meters(depth_data.raw_data, depth_data.width, depth_data.height)
            depth_msg = self._bridge.cv2_to_imgmsg(depth_m, encoding="32FC1")
            depth_msg.header = h
            self._depth_pub.publish(depth_msg)
            self._depth_info_pub.publish(
                build_camera_info(h, depth_data.width, depth_data.height, float(depth_data.fov))
            )

        lidar_data = _latest_from_queue(self._queues["lidar"])
        if lidar_data is not None:
            h = Header(stamp=stamp, frame_id="lidar_link")
            self._lidar_pub.publish(carla_lidar_to_pointcloud2(lidar_data.raw_data, h))

        rear_rgb_data = _latest_from_queue(self._queues["rear_rgb"])
        if rear_rgb_data is not None:
            h = Header(stamp=stamp, frame_id="camera_rear_optical")
            bgr = decode_carla_rgb(rear_rgb_data.raw_data, rear_rgb_data.width, rear_rgb_data.height)
            img_msg = self._bridge.cv2_to_imgmsg(bgr, encoding="bgr8")
            img_msg.header = h
            self._rear_rgb_pub.publish(img_msg)
            self._rear_rgb_info_pub.publish(
                build_camera_info(h, rear_rgb_data.width, rear_rgb_data.height, float(rear_rgb_data.fov))
            )

        radar_arrays = []
        for rname in ("rear_radar", "left_radar", "right_radar"):
            rdata = _latest_from_queue(self._queues[rname])
            if rdata is not None and len(rdata) > 0:
                dets = [(float(d.velocity), float(d.azimuth), float(d.altitude), float(d.depth)) for d in rdata]
                radar_arrays.append(
                    carla_radar_detections_to_base_link(
                        dets,
                        mount_x=float(self.get_parameter(f"{rname}.x").value),
                        mount_y_carla=float(self.get_parameter(f"{rname}.y").value),
                        mount_z=float(self.get_parameter(f"{rname}.z").value),
                        mount_yaw_deg_carla=float(self.get_parameter(f"{rname}.yaw_deg").value),
                    )
                )
        if radar_arrays:
            import numpy as np
            radar_pts = np.vstack(radar_arrays)
            self._radar_pub.publish(
                numpy_xyzi_to_pointcloud2(radar_pts, Header(stamp=stamp, frame_id="base_link"), fourth_field="velocity")
            )

        gnss_data = _latest_from_queue(self._queues["gnss"])
        if gnss_data is not None:
            fix = NavSatFix()
            fix.header.stamp = stamp
            fix.header.frame_id = "gnss_link"
            fix.status.status = NavSatStatus.STATUS_FIX
            fix.status.service = NavSatStatus.SERVICE_GPS
            fix.latitude = float(gnss_data.latitude)
            fix.longitude = float(gnss_data.longitude)
            fix.altitude = float(gnss_data.altitude)
            self._gnss_pub.publish(fix)

        imu_data = _latest_from_queue(self._queues["imu"])
        if imu_data is not None:
            imu_msg = Imu()
            imu_msg.header.stamp = stamp
            imu_msg.header.frame_id = "imu_link"
            imu_msg.orientation_covariance[0] = -1.0  # Raw 6-axis accel/gyro per REP-145
            imu_msg.linear_acceleration.x = float(imu_data.accelerometer.x)
            imu_msg.linear_acceleration.y = -float(imu_data.accelerometer.y)
            imu_msg.linear_acceleration.z = float(imu_data.accelerometer.z)
            imu_msg.angular_velocity.x = float(imu_data.gyroscope.x)
            imu_msg.angular_velocity.y = -float(imu_data.gyroscope.y)
            imu_msg.angular_velocity.z = -float(imu_data.gyroscope.z)
            self._imu_pub.publish(imu_msg)

    def _publish_ground_truth_actors(self, stamp: Time) -> None:
        arr = ObjectArray()
        arr.header.stamp = stamp
        arr.header.frame_id = "odom"
        for actor in self._world.get_actors():
            if actor.id == self._ego.id:
                continue
            tid = actor.type_id
            if not (tid.startswith("vehicle.") or tid.startswith("walker.pedestrian.")):
                continue
            if tid.startswith("walker.pedestrian.") and str(actor.attributes.get("role_name", "")).startswith("npc_driver"):
                continue
            t = actor.get_transform()
            v = actor.get_velocity()
            bb = actor.bounding_box
            obj = Object()
            obj.id = int(actor.id)
            px, py, pz = carla_location_to_ros(t.location.x, t.location.y, t.location.z)
            r, p, y = carla_rotation_to_ros_rpy(t.rotation.roll, t.rotation.pitch, t.rotation.yaw)
            obj.pose.position.x = px
            obj.pose.position.y = py
            obj.pose.position.z = pz
            obj.pose.orientation = euler_to_quaternion(r, p, y)
            obj.twist.linear.x = float(v.x)
            obj.twist.linear.y = -float(v.y)
            obj.twist.linear.z = float(v.z)
            obj.shape.type = obj.shape.BOX
            obj.shape.dimensions = [
                float(bb.extent.x * 2.0),
                float(bb.extent.y * 2.0),
                float(bb.extent.z * 2.0),
            ]
            if tid.startswith("walker.pedestrian."):
                obj.classification = Object.CLASSIFICATION_PEDESTRIAN
            elif "bicycle" in tid or "motorcycle" in tid:
                obj.classification = Object.CLASSIFICATION_BIKE
            elif "truck" in tid:
                obj.classification = Object.CLASSIFICATION_TRUCK
            else:
                obj.classification = Object.CLASSIFICATION_CAR
            arr.objects.append(obj)
        self._eval_gt_pub.publish(arr)

    def cleanup(self) -> None:
        """Destroy all spawned CARLA actors and restore async simulator settings."""
        if self._client is not None:
            try:
                self._client.set_timeout(2.0)
            except Exception:
                pass
        if self._tm is not None:
            try:
                self._tm.set_synchronous_mode(False)
                self._tm.shut_down()
            except Exception:
                pass
            self._tm = None
        if self._world is not None and self._original_settings is not None:
            try:
                self._original_settings.synchronous_mode = False
                self._world.apply_settings(self._original_settings)
            except Exception as exc:
                self.get_logger().warn(f"Failed to restore world settings: {exc}")
        for actor in reversed(self._actors):
            try:
                if hasattr(actor, "stop"):
                    actor.stop()
                actor.destroy()
            except Exception:
                pass
        self._actors.clear()


def main(args=None) -> None:
    rclpy.init(args=args)
    node = None
    try:
        node = CarlaBridgeNode()
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if node is not None:
            node.cleanup()
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
