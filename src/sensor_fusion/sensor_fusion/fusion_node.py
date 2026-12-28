"""ROS 2 sensor fusion node combining tracked 2D objects, depth, LiDAR clusters, and realistic 3D RViz2 models."""

import math
from collections import deque
from typing import Deque, List, Optional, Tuple

import numpy as np
import rclpy
from autonomous_interfaces.msg import BehaviorState, SafetyStatus, TrackedObject, TrackedObjectArray
from cv_bridge import CvBridge
from geometry_msgs.msg import Point
from nav_msgs.msg import Odometry
from rclpy.node import Node
from sensor_msgs.msg import CameraInfo, Image, PointCloud2
from std_msgs.msg import ColorRGBA, Header
from vision_msgs.msg import Detection2DArray, Detection3DArray
from visualization_msgs.msg import Marker, MarkerArray

from sensor_fusion.fusion_engine import FusedObstacle, SensorFusionEngine


def _yaw_quat(yaw: float) -> Tuple[float, float, float, float]:
    half = 0.5 * yaw
    return (0.0, 0.0, math.sin(half), math.cos(half))


def _yaw_wheel_quat(yaw: float) -> Tuple[float, float, float, float]:
    """Quaternion rotating a Z-axis cylinder onto the lateral wheel axle at vehicle heading yaw."""
    half = 0.5 * yaw
    s_y, c_y = math.sin(half), math.cos(half)
    k = 0.7071067811865476
    return (c_y * k, s_y * k, s_y * k, c_y * k)


def _local_to_base(cx: float, cy: float, lx: float, ly: float, yaw: float) -> Tuple[float, float]:
    c, s = math.cos(yaw), math.sin(yaw)
    return (cx + c * lx - s * ly, cy + s * lx + c * ly)


def _box_wireframe_points(
    cx: float, cy: float, cz: float, sx: float, sy: float, sz: float, yaw: float
) -> List[Point]:
    hx, hy, hz = 0.5 * sx, 0.5 * sy, 0.5 * sz
    local_corners = [
        (-hx, -hy, -hz), (hx, -hy, -hz), (hx, hy, -hz), (-hx, hy, -hz),
        (-hx, -hy, hz), (hx, -hy, hz), (hx, hy, hz), (-hx, hy, hz),
    ]
    pts: List[Point] = []
    for lx, ly, lz in local_corners:
        wx, wy = _local_to_base(cx, cy, lx, ly, yaw)
        p = Point(x=wx, y=wy, z=cz + lz)
        pts.append(p)
    edges = [
        (0, 1), (1, 2), (2, 3), (3, 0),
        (4, 5), (5, 6), (6, 7), (7, 4),
        (0, 4), (1, 5), (2, 6), (3, 7),
    ]
    out: List[Point] = []
    for i, j in edges:
        out.append(pts[i])
        out.append(pts[j])
    return out


def format_ego_status_banner(
    ego_vx: float,
    behavior: Optional[BehaviorState],
    safety: Optional[SafetyStatus],
) -> Tuple[str, Tuple[float, float, float, float]]:
    """Return high-contrast RViz status text and RGBA color explaining stop/yield/overtake state."""
    is_stopped = abs(ego_vx) < 0.6
    if safety is not None and safety.emergency_brake_active:
        reason = str(safety.trigger_reason)
        if "pedestrian" in reason:
            return ("AEB STOP: PEDESTRIAN AHEAD", (1.0, 0.22, 0.22, 1.0))
        return ("AEB STOP: OBSTACLE AHEAD", (1.0, 0.22, 0.22, 1.0))

    if behavior is None:
        return ("INITIALIZING", (0.75, 0.85, 0.95, 1.0))

    st = int(behavior.state)
    reason = str(behavior.reason)
    if st == BehaviorState.STATE_STOPPING_FOR_RED_LIGHT:
        if "yellow" in reason:
            prefix = "STOPPED" if is_stopped else "STOPPING"
            return (f"{prefix}: YELLOW TRAFFIC LIGHT", (1.0, 0.85, 0.18, 1.0))
        prefix = "STOPPED" if is_stopped else "STOPPING"
        return (f"{prefix}: RED TRAFFIC LIGHT", (1.0, 0.20, 0.20, 1.0))
    if st == BehaviorState.STATE_PEDESTRIAN_YIELDING:
        prefix = "STOPPED" if is_stopped else "YIELDING"
        return (f"{prefix}: PEDESTRIAN CROSSING", (1.0, 0.45, 0.22, 1.0))
    if st == BehaviorState.STATE_APPROACHING_INTERSECTION and "stop_sign" in reason:
        prefix = "STOPPED" if is_stopped else "APPROACHING"
        return (f"{prefix}: STOP SIGN", (1.0, 0.38, 0.20, 1.0))
    if st == BehaviorState.STATE_VEHICLE_FOLLOWING:
        if is_stopped or "stopped_behind" in reason:
            return ("STOPPED: VEHICLE AHEAD", (1.0, 0.65, 0.18, 1.0))
        return ("FOLLOWING: VEHICLE AHEAD", (1.0, 0.82, 0.25, 1.0))
    if st in (BehaviorState.STATE_OBSTACLE_AVOIDANCE, BehaviorState.STATE_LANE_CHANGING):
        side = "LEFT" if int(behavior.lane_change_direction) < 0 else "RIGHT"
        return (f"OVERTAKING {side}", (0.20, 0.95, 1.0, 1.0))
    if st == BehaviorState.STATE_RECOVERY:
        return ("RECOVERING LANE", (0.95, 0.45, 1.0, 1.0))
    if st == BehaviorState.STATE_EMERGENCY_BRAKING:
        return ("EMERGENCY BRAKING", (1.0, 0.20, 0.20, 1.0))
    return ("CRUISING: CLEAR ROAD", (0.35, 1.0, 0.55, 1.0))


class SensorFusionNode(Node):
    def __init__(self) -> None:
        super().__init__("sensor_fusion_node")
        self.declare_parameter("cam_x", 1.6)
        self.declare_parameter("cam_y", 0.0)
        self.declare_parameter("cam_z", 1.45)
        self.declare_parameter("cam_pitch_deg", -5.0)
        self.declare_parameter("lidar_match_radius_m", 2.8)

        self._engine = SensorFusionEngine(
            cam_x=float(self.get_parameter("cam_x").value),
            cam_y=float(self.get_parameter("cam_y").value),
            cam_z=float(self.get_parameter("cam_z").value),
            cam_pitch_deg=float(self.get_parameter("cam_pitch_deg").value),
            lidar_match_radius_m=float(self.get_parameter("lidar_match_radius_m").value),
        )
        self._bridge = CvBridge()
        self._depth_img: Optional[np.ndarray] = None
        self._depth_buf: Deque[Tuple[float, np.ndarray]] = deque(maxlen=12)
        self._intrinsics: Optional[Tuple[float, float, float, float]] = None
        self._rear_intrinsics: Tuple[float, float] = (184.0, 240.0)  # fx, cx fallback for 480x360 @105deg
        self._rear_dets_buf: Deque[Tuple[float, List[Tuple[str, float, float]]]] = deque(maxlen=12)
        self._rear_dets: List[Tuple[str, float, float]] = []
        self._radar_buf: Deque[Tuple[float, np.ndarray]] = deque(maxlen=12)
        self._radar_pts: Optional[np.ndarray] = None
        self._lidar_boxes: List[Tuple[float, float, float, float, float, float]] = []
        self._lidar_buf: Deque[Tuple[float, List[Tuple[float, float, float, float, float, float]]]] = deque(maxlen=12)
        self._ego_vx: float = 0.0
        self._ego_wz: float = 0.0
        self._behavior_state: Optional[BehaviorState] = None
        self._safety_status: Optional[SafetyStatus] = None

        self.create_subscription(Image, "/camera/depth/image", self._on_depth, 5)
        self.create_subscription(CameraInfo, "/camera/rgb/camera_info", self._on_info, 5)
        self.create_subscription(CameraInfo, "/camera/rear/camera_info", self._on_rear_info, 5)
        self.create_subscription(Detection2DArray, "/perception/rear_detections", self._on_rear_dets, 5)
        self.create_subscription(PointCloud2, "/radar/surround_points", self._on_radar, 5)
        self.create_subscription(Detection3DArray, "/perception/lidar_obstacles", self._on_lidar, 5)
        self.create_subscription(Odometry, "/vehicle/odometry", self._on_odom, 20)
        self.create_subscription(BehaviorState, "/planning/behavior", self._on_behavior, 10)
        self.create_subscription(SafetyStatus, "/vehicle/safety_status", self._on_safety, 10)
        self.create_subscription(TrackedObjectArray, "/perception/tracked_objects", self._on_tracks, 10)

        self._pub = self.create_publisher(TrackedObjectArray, "/perception/object_states", 10)
        self._viz_pub = self.create_publisher(MarkerArray, "/perception/objects_viz", 10)
        self.get_logger().info("sensor_fusion_node ready.")

    def _on_depth(self, msg: Image) -> None:
        img = self._bridge.imgmsg_to_cv2(msg, desired_encoding="32FC1")
        t_s = float(msg.header.stamp.sec) + float(msg.header.stamp.nanosec) * 1e-9
        self._depth_img = img
        self._depth_buf.append((t_s, img))

    def _on_info(self, msg: CameraInfo) -> None:
        self._intrinsics = (float(msg.k[0]), float(msg.k[4]), float(msg.k[2]), float(msg.k[5]))

    def _on_rear_info(self, msg: CameraInfo) -> None:
        self._rear_intrinsics = (max(1.0, float(msg.k[0])), float(msg.k[2]))

    def _on_rear_dets(self, msg: Detection2DArray) -> None:
        fx, cx = self._rear_intrinsics
        parsed: List[Tuple[str, float, float]] = []
        for det in msg.detections:
            if not det.results:
                continue
            cls_name = str(det.results[0].hypothesis.class_id)
            conf = float(det.results[0].hypothesis.score)
            u = float(det.bbox.center.position.x)
            # Rear camera faces -X_base with optical +X pointing toward +Y_base
            bearing = math.atan2((u - cx) / fx, -1.0)
            parsed.append((cls_name, conf, bearing))
        t_s = float(msg.header.stamp.sec) + float(msg.header.stamp.nanosec) * 1e-9
        self._rear_dets = parsed
        self._rear_dets_buf.append((t_s, parsed))

    def _on_radar(self, msg: PointCloud2) -> None:
        t_s = float(msg.header.stamp.sec) + float(msg.header.stamp.nanosec) * 1e-9
        if msg.width == 0 or not msg.data:
            pts = np.empty((0, 4), dtype=np.float32)
        else:
            step = msg.point_step // 4
            pts = np.frombuffer(msg.data, dtype=np.float32).reshape((-1, step))[:, :4]
        self._radar_pts = pts
        self._radar_buf.append((t_s, pts))

    def _on_odom(self, msg: Odometry) -> None:
        self._ego_vx = float(msg.twist.twist.linear.x)
        self._ego_wz = float(msg.twist.twist.angular.z)

    def _on_behavior(self, msg: BehaviorState) -> None:
        self._behavior_state = msg

    def _on_safety(self, msg: SafetyStatus) -> None:
        self._safety_status = msg

    def _on_lidar(self, msg: Detection3DArray) -> None:
        boxes = []
        for d in msg.detections:
            boxes.append((
                float(d.bbox.center.position.x),
                float(d.bbox.center.position.y),
                float(d.bbox.center.position.z),
                float(d.bbox.size.x),
                float(d.bbox.size.y),
                float(d.bbox.size.z),
            ))
        t_s = float(msg.header.stamp.sec) + float(msg.header.stamp.nanosec) * 1e-9
        self._lidar_boxes = boxes
        self._lidar_buf.append((t_s, boxes))

    @staticmethod
    def _make_part(
        header: Header,
        ns: str,
        mid: int,
        mtype: int,
        x: float,
        y: float,
        z: float,
        sx: float,
        sy: float,
        sz: float,
        rgba: Tuple[float, float, float, float],
        quat: Tuple[float, float, float, float] = (0.0, 0.0, 0.0, 1.0),
    ) -> Marker:
        m = Marker()
        m.header = header
        m.ns = ns
        m.id = mid
        m.type = mtype
        m.action = Marker.ADD
        m.pose.position.x, m.pose.position.y, m.pose.position.z = x, y, z
        m.pose.orientation.x, m.pose.orientation.y, m.pose.orientation.z, m.pose.orientation.w = quat
        m.scale.x, m.scale.y, m.scale.z = sx, sy, sz
        m.color = ColorRGBA(r=rgba[0], g=rgba[1], b=rgba[2], a=rgba[3])
        return m

    def _append_car_model(
        self,
        header: Header,
        ns: str,
        mid_base: int,
        cx: float,
        cy: float,
        yaw: float,
        body_len: float,
        body_wid: float,
        body_rgba: Tuple[float, float, float, float],
        cabin_rgba: Tuple[float, float, float, float],
        markers: MarkerArray,
        kind: str = "car",
        show_driver: bool = False,
    ) -> int:
        """Render a realistic multi-part 3D vehicle (chassis, cabin/cargo, wheels, lights) at (cx, cy, yaw)."""
        mid = mid_base
        bq = _yaw_quat(yaw)
        wq = _yaw_wheel_quat(yaw)

        if kind in ("motorcycle", "bicycle"):
            markers.markers.append(
                self._make_part(header, ns, mid, Marker.CUBE, cx, cy, 0.58, 1.85, 0.48, 0.55, body_rgba, bq)
            )
            mid += 1
            for wx in (0.65, -0.65):
                px, py = _local_to_base(cx, cy, wx, 0.0, yaw)
                markers.markers.append(
                    self._make_part(header, ns, mid, Marker.CYLINDER, px, py, 0.32, 0.62, 0.62, 0.14, (0.12, 0.12, 0.14, 1.0), wq)
                )
                mid += 1
            return mid

        if kind == "bus":
            markers.markers.append(
                self._make_part(header, ns, mid, Marker.CUBE, cx, cy, 1.30, body_len, body_wid, 2.25, body_rgba, bq)
            )
            mid += 1
            markers.markers.append(
                self._make_part(header, ns, mid, Marker.CUBE, cx, cy, 1.78, body_len * 0.94, body_wid * 1.01, 0.68, cabin_rgba, bq)
            )
            mid += 1
            axle_x = 0.32 * body_len
            wheel_y = 0.48 * body_wid
        elif kind == "truck":
            cab_x, cab_y = _local_to_base(cx, cy, 0.30 * body_len, 0.0, yaw)
            bed_x, bed_y = _local_to_base(cx, cy, -0.18 * body_len, 0.0, yaw)
            markers.markers.append(
                self._make_part(header, ns, mid, Marker.CUBE, cab_x, cab_y, 1.05, 0.34 * body_len, body_wid * 0.96, 1.75, body_rgba, bq)
            )
            mid += 1
            markers.markers.append(
                self._make_part(header, ns, mid, Marker.CUBE, bed_x, bed_y, 1.32, 0.62 * body_len, body_wid, 2.15, cabin_rgba, bq)
            )
            mid += 1
            axle_x = 0.33 * body_len
            wheel_y = 0.48 * body_wid
        else:
            # Sedan / SUV chassis + translucent cabin glass so seated occupant / empty interior is visible
            markers.markers.append(
                self._make_part(header, ns, mid, Marker.CUBE, cx, cy, 0.55, body_len, body_wid, 0.62, body_rgba, bq)
            )
            mid += 1
            cab_x, cab_y = _local_to_base(cx, cy, -0.04 * body_len, 0.0, yaw)
            glass_rgba = (cabin_rgba[0], cabin_rgba[1], cabin_rgba[2], 0.36)
            markers.markers.append(
                self._make_part(header, ns, mid, Marker.CUBE, cab_x, cab_y, 1.10, 0.48 * body_len, 0.81 * body_wid, 0.48, glass_rgba, bq)
            )
            mid += 1
            axle_x = 0.31 * body_len
            wheel_y = 0.47 * body_wid

        # Four wheels
        for wx in (axle_x, -axle_x):
            for wy in (wheel_y, -wheel_y):
                px, py = _local_to_base(cx, cy, wx, wy, yaw)
                markers.markers.append(
                    self._make_part(header, ns, mid, Marker.CYLINDER, px, py, 0.34, 0.68, 0.68, 0.24, (0.12, 0.12, 0.14, 1.0), wq)
                )
                mid += 1

        # Headlights (front) and taillights (rear)
        lx_front = 0.495 * body_len
        for ly in (0.34 * body_wid, -0.34 * body_wid):
            fx, fy = _local_to_base(cx, cy, lx_front, ly, yaw)
            rx, ry = _local_to_base(cx, cy, -lx_front, ly, yaw)
            markers.markers.append(
                self._make_part(header, ns, mid, Marker.SPHERE, fx, fy, 0.58, 0.15, 0.22, 0.14, (1.0, 0.96, 0.75, 1.0), bq)
            )
            mid += 1
            markers.markers.append(
                self._make_part(header, ns, mid, Marker.SPHERE, rx, ry, 0.62, 0.14, 0.22, 0.14, (1.0, 0.12, 0.12, 1.0), bq)
            )
            mid += 1

        if show_driver and kind in ("car", "truck", "bus"):
            dx_s, dy_s = _local_to_base(cx, cy, 0.08 * body_len, 0.22 * body_wid, yaw)
            tz = 1.48 if kind == "truck" else (1.72 if kind == "bus" else 0.96)
            hz = tz + 0.30
            markers.markers.append(
                self._make_part(header, ns, mid, Marker.CYLINDER, dx_s, dy_s, tz, 0.44, 0.44, 0.42, (0.16, 0.20, 0.30, 0.98), bq)
            )
            mid += 1
            markers.markers.append(
                self._make_part(header, ns, mid, Marker.SPHERE, dx_s, dy_s, hz, 0.34, 0.34, 0.34, (0.98, 0.80, 0.64, 1.0), bq)
            )
            mid += 1

        return mid

    def _append_ego_car_markers(self, header: Header, markers: MarkerArray) -> None:
        """Render the ego vehicle model (no driver) and speed/status labels."""
        self._append_car_model(
            header=header,
            ns="ego_vehicle",
            mid_base=0,
            cx=0.0,
            cy=0.0,
            yaw=0.0,
            body_len=4.65,
            body_wid=1.85,
            body_rgba=(0.08, 0.58, 0.98, 0.95),
            cabin_rgba=(0.14, 0.22, 0.34, 0.95),
            markers=markers,
            kind="car",
            show_driver=False,
        )
        lbl = self._make_part(header, "ego_vehicle", 20, Marker.TEXT_VIEW_FACING, 0.0, 0.0, 2.05, 0.0, 0.0, 0.50, (0.35, 0.92, 1.0, 1.0))
        lbl.text = f"MY CAR ({abs(self._ego_vx) * 3.6:.0f} km/h)"
        markers.markers.append(lbl)

        status_text, status_rgba = format_ego_status_banner(
            self._ego_vx, self._behavior_state, self._safety_status
        )
        status_lbl = self._make_part(
            header, "ego_vehicle", 21, Marker.TEXT_VIEW_FACING, 0.0, 0.0, 2.85, 0.0, 0.0, 0.55, status_rgba
        )
        status_lbl.text = status_text
        markers.markers.append(status_lbl)

    def _append_object_markers(self, header: Header, f: FusedObstacle, mid_base: int, markers: MarkerArray) -> int:
        mid = mid_base
        if "pedestrian" in f.class_name:
            markers.markers.append(
                self._make_part(header, "fused_objects", mid, Marker.CYLINDER, f.x, f.y, 0.72, 0.45, 0.45, 1.10, (1.0, 0.25, 0.28, 0.92))
            )
            mid += 1
            markers.markers.append(
                self._make_part(header, "fused_objects", mid, Marker.SPHERE, f.x, f.y, 1.46, 0.30, 0.30, 0.30, (1.0, 0.75, 0.65, 0.95))
            )
            mid += 1
            ring = Marker()
            ring.header, ring.ns, ring.id = header, "fused_objects", mid
            mid += 1
            ring.type, ring.action = Marker.LINE_STRIP, Marker.ADD
            ring.pose.orientation.w = 1.0
            ring.scale.x = 0.06
            ring.color = ColorRGBA(r=1.0, g=0.25, b=0.28, a=0.9)
            for k in range(17):
                a = 2.0 * math.pi * k / 16.0
                ring.points.append(Point(x=f.x + 0.65 * math.cos(a), y=f.y + 0.65 * math.sin(a), z=0.08))
            markers.markers.append(ring)

            lbl = self._make_part(header, "fused_objects", mid, Marker.TEXT_VIEW_FACING, f.x, f.y, 2.05, 0.0, 0.0, 0.45, (1.0, 0.55, 0.55, 1.0))
            lbl.text = f"PED {f.distance:.1f}m"
            markers.markers.append(lbl)
            return mid + 1

        if "traffic_light" in f.class_name:
            if f.class_name.endswith("_red"):
                rgba = (1.0, 0.12, 0.12, 0.95)
            elif f.class_name.endswith("_yellow"):
                rgba = (1.0, 0.85, 0.10, 0.95)
            else:
                rgba = (0.15, 0.95, 0.35, 0.95)
            markers.markers.append(
                self._make_part(header, "fused_objects", mid, Marker.SPHERE, f.x, f.y, max(1.5, f.z), 0.65, 0.65, 0.65, rgba)
            )
            return mid + 1

        if f.class_name == "obstacle":
            sx, sy, sz = max(0.45, f.sx), max(0.45, f.sy), max(0.45, f.sz)
            cz = max(0.5 * sz, f.z)
            markers.markers.append(
                self._make_part(header, "fused_objects", mid, Marker.CUBE, f.x, f.y, cz, sx, sy, sz, (0.72, 0.65, 0.35, 0.20))
            )
            mid += 1
            wire = Marker()
            wire.header, wire.ns, wire.id = header, "fused_objects", mid
            mid += 1
            wire.type, wire.action = Marker.LINE_LIST, Marker.ADD
            wire.pose.orientation.w = 1.0
            wire.scale.x = 0.04
            wire.color = ColorRGBA(r=0.85, g=0.78, b=0.45, a=0.60)
            wire.points = _box_wireframe_points(f.x, f.y, cz, sx, sy, sz, 0.0)
            markers.markers.append(wire)
            return mid

        # Detected vehicles: realistic multi-part 3D vehicle + subtle sensor wireframe + velocity arrow + label
        yaw = f.heading

        if f.class_name == "bus":
            kind = "bus"
            body_len = max(6.5, min(9.5, f.sx))
            body_wid = max(2.2, min(2.6, f.sy))
            body_rgba = (0.72, 0.38, 0.96, 0.90)
            cabin_rgba = (0.20, 0.24, 0.36, 0.92)
            wire_rgba = (0.88, 0.55, 1.0, 0.70)
            lbl_str = f"BUS {f.distance:.1f}m"
            lbl_z = 2.95
        elif f.class_name == "truck":
            kind = "truck"
            body_len = max(5.2, min(8.0, f.sx))
            body_wid = max(2.0, min(2.4, f.sy))
            body_rgba = (0.62, 0.48, 0.98, 0.90)
            cabin_rgba = (0.78, 0.80, 0.86, 0.90)
            wire_rgba = (0.78, 0.65, 1.0, 0.70)
            lbl_str = f"TRUCK {f.distance:.1f}m"
            lbl_z = 2.75
        elif f.class_name in ("motorcycle", "bicycle"):
            kind = f.class_name
            body_len, body_wid = 1.85, 0.55
            body_rgba = (0.98, 0.75, 0.20, 0.92)
            cabin_rgba = (0.2, 0.2, 0.2, 0.92)
            wire_rgba = (1.0, 0.82, 0.35, 0.75)
            lbl_str = f"{f.class_name.upper()} {f.distance:.1f}m"
            lbl_z = 1.65
        else:
            kind = "car"
            body_len = max(4.1, min(4.8, max(f.sx, 4.2)))
            body_wid = max(1.75, min(2.0, f.sy if f.sy > 1.2 else 1.85))
            if f.is_stationary:
                body_rgba = (0.98, 0.50, 0.14, 0.90)
                cabin_rgba = (0.22, 0.20, 0.24, 0.92)
                wire_rgba = (1.0, 0.62, 0.20, 0.75)
                lbl_str = f"STOPPED {f.distance:.1f}m"
            else:
                body_rgba = (0.18, 0.85, 0.48, 0.90)
                cabin_rgba = (0.16, 0.26, 0.32, 0.92)
                wire_rgba = (0.30, 1.0, 0.60, 0.75)
                lbl_str = f"CAR {f.distance:.1f}m"
            lbl_z = 1.95

        mid = self._append_car_model(
            header, "fused_objects", mid, f.x, f.y, yaw, body_len, body_wid, body_rgba, cabin_rgba, markers, kind=kind, show_driver=True
        )

        # Subtle sensor bounding-box wireframe around the fused cluster
        sx_w, sy_w, sz_w = max(0.45, f.sx), max(0.45, f.sy), max(0.45, f.sz)
        wire = Marker()
        wire.header, wire.ns, wire.id = header, "fused_objects", mid
        mid += 1
        wire.type, wire.action = Marker.LINE_LIST, Marker.ADD
        wire.pose.orientation.w = 1.0
        wire.scale.x = 0.04
        wire.color = ColorRGBA(r=wire_rgba[0], g=wire_rgba[1], b=wire_rgba[2], a=wire_rgba[3])
        wire.points = _box_wireframe_points(f.x, f.y, 0.5 * sz_w, sx_w, sy_w, sz_w, yaw)
        markers.markers.append(wire)

        abs_vx = f.vx_rel + self._ego_vx - self._ego_wz * f.y
        abs_vy = f.vy_rel + self._ego_wz * f.x
        if not f.is_stationary and math.hypot(abs_vx, abs_vy) > 1.2:
            arr = Marker()
            arr.header, arr.ns, arr.id = header, "fused_objects", mid
            mid += 1
            arr.type, arr.action = Marker.ARROW, Marker.ADD
            arr.pose.orientation.w = 1.0
            arr.scale.x, arr.scale.y, arr.scale.z = 0.12, 0.24, 0.28
            arr.color = ColorRGBA(r=0.35, g=1.0, b=0.70, a=0.95)
            arr.points = [
                Point(x=f.x, y=f.y, z=1.55),
                Point(x=f.x + abs_vx * 0.45, y=f.y + abs_vy * 0.45, z=1.55),
            ]
            markers.markers.append(arr)

        lbl = self._make_part(header, "fused_objects", mid, Marker.TEXT_VIEW_FACING, f.x, f.y, lbl_z, 0.0, 0.0, 0.42, (wire_rgba[0], wire_rgba[1], wire_rgba[2], 1.0))
        lbl.text = lbl_str
        markers.markers.append(lbl)
        return mid + 1

    @staticmethod
    def _closest_buffered(buf: Deque[Tuple[float, object]], target_t: float, fallback):
        if not buf:
            return fallback
        best_item = min(buf, key=lambda pair: abs(pair[0] - target_t))
        if abs(best_item[0] - target_t) <= 0.25:
            return best_item[1]
        return fallback

    def _on_tracks(self, msg: TrackedObjectArray) -> None:
        t_s = float(msg.header.stamp.sec) + float(msg.header.stamp.nanosec) * 1e-9
        tracks_2d = [
            (
                int(o.id),
                str(o.class_name),
                float(o.confidence),
                float(o.pose.position.x),
                float(o.pose.position.y),
                float(o.size.x),
                float(o.size.y),
            )
            for o in msg.objects
        ]

        depth_img = self._closest_buffered(self._depth_buf, t_s, self._depth_img)
        lidar_boxes = self._closest_buffered(self._lidar_buf, t_s, self._lidar_boxes)
        rear_dets = self._closest_buffered(self._rear_dets_buf, t_s, self._rear_dets)
        radar_pts = self._closest_buffered(self._radar_buf, t_s, self._radar_pts)
        fused = self._engine.fuse(
            t_s,
            self._ego_vx,
            tracks_2d,
            depth_img,
            self._intrinsics,
            lidar_boxes,
            ego_wz=self._ego_wz,
            rear_dets=rear_dets,
            radar_pts=radar_pts,
        )

        out = TrackedObjectArray()
        out.header.stamp = msg.header.stamp
        out.header.frame_id = "base_link"

        markers = MarkerArray()
        clear_m = Marker()
        clear_m.header = out.header
        clear_m.action = Marker.DELETEALL
        markers.markers.append(clear_m)

        self._append_ego_car_markers(out.header, markers)

        mid = 0
        for f in fused:
            obj = TrackedObject()
            obj.id = int(f.track_id)
            obj.class_name = f.class_name
            obj.confidence = float(f.confidence)
            obj.pose.position.x = f.x
            obj.pose.position.y = f.y
            obj.pose.position.z = f.z
            obj.pose.orientation.w = 1.0
            obj.size.x = f.sx
            obj.size.y = f.sy
            obj.size.z = f.sz
            obj.velocity.x = f.vx_rel
            obj.velocity.y = f.vy_rel
            obj.distance = float(f.distance)
            obj.heading = float(f.heading)
            obj.last_seen = msg.header.stamp
            obj.is_stationary = bool(f.is_stationary)
            out.objects.append(obj)

            mid = self._append_object_markers(out.header, f, mid, markers)

        self._pub.publish(out)
        self._viz_pub.publish(markers)


def main(args=None) -> None:
    rclpy.init(args=args)
    node = SensorFusionNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
