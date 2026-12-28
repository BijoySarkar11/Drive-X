import math
import numpy as np
from sensor_msgs_py import point_cloud2
from std_msgs.msg import Header

from carla_interface.transforms import (
    build_camera_info,
    carla_lidar_to_pointcloud2,
    carla_location_to_ros,
    carla_radar_detections_to_base_link,
    carla_rotation_to_ros_rpy,
    decode_carla_depth_meters,
    decode_carla_rgb,
    euler_to_quaternion,
    world_to_body_velocity,
)


def test_carla_to_ros_coordinates():
    assert carla_location_to_ros(10.0, 2.5, 1.2) == (10.0, -2.5, 1.2)
    r, p, y = carla_rotation_to_ros_rpy(0.0, 10.0, 90.0)
    assert math.isclose(r, 0.0, abs_tol=1e-9)
    assert math.isclose(p, -math.radians(10.0), abs_tol=1e-9)
    assert math.isclose(y, -math.pi / 2.0, abs_tol=1e-9)


def test_quaternion_and_body_velocity():
    q = euler_to_quaternion(0.0, 0.0, math.pi / 2.0)
    assert math.isclose(q.w, math.sqrt(0.5), abs_tol=1e-6)
    assert math.isclose(q.z, math.sqrt(0.5), abs_tol=1e-6)

    # Vehicle facing +Y in ROS (yaw = +90 deg), moving at 5 m/s along world +Y -> body +X = 5 m/s.
    v_body = world_to_body_velocity(0.0, 5.0, 0.0, 0.0, 0.0, math.pi / 2.0)
    assert math.isclose(v_body.x, 5.0, abs_tol=1e-6)
    assert math.isclose(v_body.y, 0.0, abs_tol=1e-6)


def test_camera_info_intrinsics():
    header = Header()
    info = build_camera_info(header, width=640, height=480, fov_deg=90.0)
    assert math.isclose(info.k[0], 320.0, abs_tol=1e-5)
    assert math.isclose(info.k[4], 320.0, abs_tol=1e-5)
    assert math.isclose(info.k[2], 320.0, abs_tol=1e-5)
    assert math.isclose(info.k[5], 240.0, abs_tol=1e-5)


def test_decode_rgb_and_depth():
    bgra = np.array([[[10, 20, 30, 255], [40, 50, 60, 255]]], dtype=np.uint8)
    bgr = decode_carla_rgb(bgra.tobytes(), width=2, height=1)
    assert bgr.shape == (1, 2, 3)
    assert list(bgr[0, 0]) == [10, 20, 30]

    # Far plane (255, 255, 255) -> 1000.0 m; zero -> 0.0 m.
    depth_raw = np.array([[[0, 0, 0, 255], [255, 255, 255, 255]]], dtype=np.uint8)
    depth_m = decode_carla_depth_meters(depth_raw.tobytes(), width=2, height=1)
    assert math.isclose(float(depth_m[0, 0]), 0.0, abs_tol=1e-5)
    assert math.isclose(float(depth_m[0, 1]), 1000.0, abs_tol=1e-2)


def test_lidar_pointcloud2_negates_y():
    pts = np.array([[10.0, 2.0, 0.5, 0.8], [5.0, -3.0, 1.0, 0.2]], dtype=np.float32)
    header = Header()
    header.frame_id = "lidar_link"
    pc2 = carla_lidar_to_pointcloud2(pts.tobytes(), header)
    assert pc2.width == 2
    decoded = list(point_cloud2.read_points(pc2, field_names=("x", "y", "z", "intensity"), skip_nans=True))
    assert math.isclose(float(decoded[0][0]), 10.0, abs_tol=1e-5)
    assert math.isclose(float(decoded[0][1]), -2.0, abs_tol=1e-5)
    assert math.isclose(float(decoded[1][1]), 3.0, abs_tol=1e-5)


def test_carla_radar_transforms_side_and_rear():
    # Rear radar at x=-2.2, yaw=180 deg, target at depth=10m straight behind -> base_link x=-12.2, y=0
    rear = carla_radar_detections_to_base_link([(3.5, 0.0, 0.0, 10.0)], -2.2, 0.0, 0.75, 180.0)
    assert rear.shape == (1, 4)
    assert math.isclose(float(rear[0, 0]), -12.2, abs_tol=1e-4)
    assert math.isclose(float(rear[0, 1]), 0.0, abs_tol=1e-4)
    assert math.isclose(float(rear[0, 3]), 3.5, abs_tol=1e-4)

    # Left radar at CARLA y=-0.95 (ROS y=+0.95), yaw=-90 deg (ROS +90 deg), depth=2.5m -> base_link y=+3.45
    left = carla_radar_detections_to_base_link([(1.2, 0.0, 0.0, 2.5)], 0.0, -0.95, 0.75, -90.0)
    assert math.isclose(float(left[0, 0]), 0.0, abs_tol=1e-4)
    assert math.isclose(float(left[0, 1]), 3.45, abs_tol=1e-4)
