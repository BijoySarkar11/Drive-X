"""Coordinate frame conversions and ROS 2 sensor message builders for CARLA 0.9.16.

CARLA uses a left-handed coordinate frame (X forward, Y right, Z up; degrees,
clockwise yaw positive). ROS 2 (REP-103) uses a right-handed ENU frame
(X forward, Y left, Z up; radians, counter-clockwise yaw positive), and ROS
camera optical frames use (X right, Y down, Z forward).
"""

import math
from typing import Tuple

import numpy as np
from geometry_msgs.msg import Quaternion, TransformStamped, Vector3
from sensor_msgs.msg import CameraInfo, PointCloud2, PointField
from std_msgs.msg import Header


def euler_to_quaternion(roll: float, pitch: float, yaw: float) -> Quaternion:
    """Convert intrinsic ZYX Euler angles (radians, ROS right-handed) to Quaternion."""
    cr, sr = math.cos(roll * 0.5), math.sin(roll * 0.5)
    cp, sp = math.cos(pitch * 0.5), math.sin(pitch * 0.5)
    cy, sy = math.cos(yaw * 0.5), math.sin(yaw * 0.5)

    q = Quaternion()
    q.w = cr * cp * cy + sr * sp * sy
    q.x = sr * cp * cy - cr * sp * sy
    q.y = cr * sp * cy + sr * cp * sy
    q.z = cr * cp * sy - sr * sp * cy
    return q


def quat_multiply(q1: Quaternion, q2: Quaternion) -> Quaternion:
    """Multiply two ROS quaternions (q1 * q2)."""
    out = Quaternion()
    out.w = q1.w * q2.w - q1.x * q2.x - q1.y * q2.y - q1.z * q2.z
    out.x = q1.w * q2.x + q1.x * q2.w + q1.y * q2.z - q1.z * q2.y
    out.y = q1.w * q2.y - q1.x * q2.z + q1.y * q2.w + q1.z * q2.x
    out.z = q1.w * q2.z + q1.x * q2.y - q1.y * q2.x + q1.z * q2.w
    return out


def carla_location_to_ros(x: float, y: float, z: float) -> Tuple[float, float, float]:
    """Convert CARLA left-handed position (m) to ROS right-handed position (m)."""
    return (float(x), -float(y), float(z))


def carla_rotation_to_ros_rpy(roll_deg: float, pitch_deg: float, yaw_deg: float) -> Tuple[float, float, float]:
    """Convert CARLA Euler rotation (degrees, left-handed) to ROS RPY (radians, right-handed)."""
    return (
        math.radians(float(roll_deg)),
        -math.radians(float(pitch_deg)),
        -math.radians(float(yaw_deg)),
    )


def world_to_body_velocity(
    vx_world: float,
    vy_world: float,
    vz_world: float,
    roll: float,
    pitch: float,
    yaw: float,
) -> Vector3:
    """Rotate ROS world-frame linear velocity into ego body (base_link) frame."""
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)

    # Rotation matrix R_world_from_body = Rz(yaw) * Ry(pitch) * Rx(roll); transpose for world->body.
    r00 = cy * cp
    r01 = cy * sp * sr - sy * cr
    r02 = cy * sp * cr + sy * sr
    r10 = sy * cp
    r11 = sy * sp * sr + cy * cr
    r12 = sy * sp * cr - cy * sr
    r20 = -sp
    r21 = cp * sr
    r22 = cp * cr

    v = Vector3()
    v.x = r00 * vx_world + r10 * vy_world + r20 * vz_world
    v.y = r01 * vx_world + r11 * vy_world + r21 * vz_world
    v.z = r02 * vx_world + r12 * vy_world + r22 * vz_world
    return v


def build_camera_info(
    header: Header,
    width: int,
    height: int,
    fov_deg: float,
) -> CameraInfo:
    """Construct a pinhole CameraInfo message from CARLA width, height, and horizontal FOV."""
    fx = width / (2.0 * math.tan(math.radians(fov_deg) / 2.0))
    fy = fx
    cx = width / 2.0
    cy = height / 2.0

    info = CameraInfo()
    info.header = header
    info.width = int(width)
    info.height = int(height)
    info.distortion_model = "plumb_bob"
    info.d = [0.0, 0.0, 0.0, 0.0, 0.0]
    info.k = [fx, 0.0, cx, 0.0, fy, cy, 0.0, 0.0, 1.0]
    info.r = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]
    info.p = [fx, 0.0, cx, 0.0, 0.0, fy, cy, 0.0, 0.0, 0.0, 1.0, 0.0]
    return info


def decode_carla_rgb(raw_data: bytes, width: int, height: int) -> np.ndarray:
    """Decode CARLA BGRA raw bytes into a contiguous HxWx3 uint8 BGR array."""
    bgra = np.frombuffer(raw_data, dtype=np.uint8).reshape((height, width, 4))
    return np.ascontiguousarray(bgra[:, :, :3])


def decode_carla_depth_meters(raw_data: bytes, width: int, height: int) -> np.ndarray:
    """Decode CARLA 24-bit BGRA depth buffer into float32 depth in meters (HxW)."""
    bgra = np.frombuffer(raw_data, dtype=np.uint8).reshape((height, width, 4)).astype(np.float32)
    b = bgra[:, :, 0]
    g = bgra[:, :, 1]
    r = bgra[:, :, 2]
    normalized = (r + g * 256.0 + b * 65536.0) / 16777215.0
    return np.ascontiguousarray(normalized * 1000.0, dtype=np.float32)


def carla_lidar_to_pointcloud2(
    raw_data: bytes,
    header: Header,
) -> PointCloud2:
    """Convert CARLA ray-cast LiDAR buffer [x, y, z, intensity] to ROS PointCloud2."""
    pts = np.frombuffer(raw_data, dtype=np.float32).reshape((-1, 4)).copy()
    if pts.size > 0:
        pts[:, 1] = -pts[:, 1]  # Left-handed (+Y right) -> Right-handed (+Y left)

    return numpy_xyzi_to_pointcloud2(pts, header, fourth_field="intensity")


def numpy_xyzi_to_pointcloud2(
    pts: np.ndarray,
    header: Header,
    fourth_field: str = "intensity",
) -> PointCloud2:
    """Pack an Nx4 float32 numpy array into a ROS 2 PointCloud2 message."""
    pts_f32 = np.ascontiguousarray(pts.reshape((-1, 4)), dtype=np.float32) if pts.size > 0 else np.empty((0, 4), dtype=np.float32)
    msg = PointCloud2()
    msg.header = header
    msg.height = 1
    msg.width = int(pts_f32.shape[0])
    msg.fields = [
        PointField(name="x", offset=0, datatype=PointField.FLOAT32, count=1),
        PointField(name="y", offset=4, datatype=PointField.FLOAT32, count=1),
        PointField(name="z", offset=8, datatype=PointField.FLOAT32, count=1),
        PointField(name=fourth_field, offset=12, datatype=PointField.FLOAT32, count=1),
    ]
    msg.is_bigendian = False
    msg.point_step = 16
    msg.row_step = 16 * msg.width
    msg.is_dense = True
    msg.data = pts_f32.tobytes()
    return msg


def carla_radar_detections_to_base_link(
    detections,  # sequence of (vel, azimuth_rad, altitude_rad, depth_m)
    mount_x: float,
    mount_y_carla: float,
    mount_z: float,
    mount_yaw_deg_carla: float,
) -> np.ndarray:
    """Transform CARLA radar detections into base_link Nx4 [x, y, z, radial_vel]."""
    if not detections:
        return np.empty((0, 4), dtype=np.float32)
    ros_yaw = -math.radians(float(mount_yaw_deg_carla))
    cy = math.cos(ros_yaw)
    sy = math.sin(ros_yaw)
    my_ros = -float(mount_y_carla)
    out = []
    for vel, az, alt, depth in detections:
        if depth <= 0.3:
            continue
        ca = math.cos(alt)
        sx_loc = depth * ca * math.cos(az)
        sy_loc = -depth * ca * math.sin(az)  # CARLA +az -> +Y right -> ROS -Y left
        sz_loc = depth * math.sin(alt)
        bx = mount_x + cy * sx_loc - sy * sy_loc
        by = my_ros + sy * sx_loc + cy * sy_loc
        bz = mount_z + sz_loc
        out.append((bx, by, bz, vel))
    if not out:
        return np.empty((0, 4), dtype=np.float32)
    return np.asarray(out, dtype=np.float32)


def make_static_transform(
    stamp,
    parent_frame: str,
    child_frame: str,
    x: float,
    y: float,
    z: float,
    roll: float,
    pitch: float,
    yaw: float,
) -> TransformStamped:
    """Build a static TransformStamped in ROS coordinates."""
    tf_msg = TransformStamped()
    tf_msg.header.stamp = stamp
    tf_msg.header.frame_id = parent_frame
    tf_msg.child_frame_id = child_frame
    tf_msg.transform.translation.x = float(x)
    tf_msg.transform.translation.y = float(y)
    tf_msg.transform.translation.z = float(z)
    tf_msg.transform.rotation = euler_to_quaternion(roll, pitch, yaw)
    return tf_msg
