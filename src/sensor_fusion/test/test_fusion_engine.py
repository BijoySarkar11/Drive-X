import math
import numpy as np
from autonomous_interfaces.msg import BehaviorState, SafetyStatus
from sensor_fusion.fusion_engine import SensorFusionEngine
from sensor_fusion.fusion_node import (
    _box_wireframe_points,
    _local_to_base,
    _yaw_quat,
    _yaw_wheel_quat,
    format_ego_status_banner,
)


def _rotate_vec(q, v):
    qx, qy, qz, qw = q
    vx, vy, vz = v
    ux, uy, uz = qy * vz - qz * vy, qz * vx - qx * vz, qx * vy - qy * vx
    tx, ty, tz = qy * uz - qz * uy, qz * ux - qx * uz, qx * uy - qy * ux
    return (
        vx + 2.0 * qw * ux + 2.0 * tx,
        vy + 2.0 * qw * uy + 2.0 * ty,
        vz + 2.0 * qw * uz + 2.0 * tz,
    )


def test_depth_projection_and_lidar_fusion():
    eng = SensorFusionEngine(cam_x=1.6, cam_y=0.0, cam_z=1.45, cam_pitch_deg=0.0)
    depth = np.full((480, 640), 20.0, dtype=np.float32)
    intrinsics = (320.0, 320.0, 320.0, 240.0)
    # Center pixel (320, 240) at 20 m -> base_link x = 21.6 m, y = 0.0 m
    tracks = [(1, "car", 0.9, 320.0, 240.0, 60.0, 50.0)]
    lidar_boxes = [(21.4, 0.1, 0.75, 4.2, 1.9, 1.5)]
    out1 = eng.fuse(1.0, 5.0, tracks, depth, intrinsics, lidar_boxes)
    assert len(out1) == 1
    assert out1[0].class_name == "car"
    assert abs(out1[0].x - 21.46) < 0.2
    assert math.isclose(out1[0].sx, 4.2, abs_tol=1e-4)

    # Frame 2: car moves closer by 0.5m in 0.1s -> negative relative vx
    lidar_boxes2 = [(20.9, 0.1, 0.75, 4.2, 1.9, 1.5)]
    out2 = eng.fuse(1.1, 5.0, tracks, depth, intrinsics, lidar_boxes2)
    assert out2[0].vx_rel < -1.0


def test_vehicle_marker_geometry_helpers():
    q0 = _yaw_quat(0.0)
    assert math.isclose(sum(c * c for c in q0), 1.0, abs_tol=1e-9)
    assert math.isclose(q0[3], 1.0, abs_tol=1e-9)

    q_half_pi = _yaw_quat(math.pi / 2.0)
    assert math.isclose(sum(c * c for c in q_half_pi), 1.0, abs_tol=1e-9)
    rx, ry, rz = _rotate_vec(q_half_pi, (1.0, 0.0, 0.0))
    assert math.isclose(rx, 0.0, abs_tol=1e-6)
    assert math.isclose(ry, 1.0, abs_tol=1e-6)
    assert math.isclose(rz, 0.0, abs_tol=1e-6)

    wq0 = _yaw_wheel_quat(0.0)
    assert math.isclose(sum(c * c for c in wq0), 1.0, abs_tol=1e-9)
    wx0, wy0, wz0 = _rotate_vec(wq0, (0.0, 0.0, 1.0))
    assert math.isclose(wx0, 0.0, abs_tol=1e-6)
    assert math.isclose(abs(wy0), 1.0, abs_tol=1e-6)
    assert math.isclose(wz0, 0.0, abs_tol=1e-6)

    wq90 = _yaw_wheel_quat(math.pi / 2.0)
    assert math.isclose(sum(c * c for c in wq90), 1.0, abs_tol=1e-9)
    wx90, wy90, wz90 = _rotate_vec(wq90, (0.0, 0.0, 1.0))
    assert math.isclose(abs(wx90), 1.0, abs_tol=1e-6)
    assert math.isclose(wy90, 0.0, abs_tol=1e-6)
    assert math.isclose(wz90, 0.0, abs_tol=1e-6)

    bx, by = _local_to_base(10.0, 5.0, 2.0, 1.0, math.pi / 2.0)
    assert math.isclose(bx, 9.0, abs_tol=1e-6)
    assert math.isclose(by, 7.0, abs_tol=1e-6)

    pts = _box_wireframe_points(10.0, 2.0, 0.8, 4.4, 2.0, 1.6, 0.3)
    assert len(pts) == 24
    assert all(-1e-6 <= p.z <= 1.6 + 1e-6 for p in pts)
    xs = [p.x for p in pts]
    ys = [p.y for p in pts]
    assert math.isclose(sum(xs) / len(xs), 10.0, abs_tol=1e-6)
    assert math.isclose(sum(ys) / len(ys), 2.0, abs_tol=1e-6)


def test_stationary_car_does_not_jitter_or_spin_heading():
    eng = SensorFusionEngine(cam_x=1.6, cam_y=0.0, cam_z=1.45, cam_pitch_deg=0.0)
    depth = np.full((480, 640), 15.0, dtype=np.float32)
    intrinsics = (320.0, 320.0, 320.0, 240.0)

    ys_out = []
    for k in range(25):
        jitter_y = 0.11 if (k % 2 == 0) else -0.11
        jitter_x = 0.09 if (k % 3 == 0) else -0.06
        tracks = [(7, "car", 0.92, 320.0 + jitter_y * 8.0, 240.0, 70.0, 60.0)]
        lidar_boxes = [(16.6 + jitter_x, jitter_y, 0.75, 4.3, 1.85, 1.5)]
        out = eng.fuse(1.0 + k * 0.05, 0.0, tracks, depth, intrinsics, lidar_boxes, ego_wz=0.0)
        assert len(out) == 1
        assert out[0].is_stationary is True
        assert abs(out[0].heading) < 1e-6
        ys_out.append(out[0].y)

    # Heavy stationary damping must keep lateral output much tighter than +-0.11 m jitter
    assert max(abs(y) for y in ys_out[3:]) < 0.04


def test_moving_car_learns_smooth_heading_and_holds_when_stopped():
    eng = SensorFusionEngine(cam_x=1.6, cam_y=0.0, cam_z=1.45, cam_pitch_deg=0.0)
    depth = np.full((480, 640), 20.0, dtype=np.float32)
    intrinsics = (320.0, 320.0, 320.0, 240.0)

    # Car moves at +4 m/s forward and +4 m/s left across 12 frames (heading ~ pi/4)
    y_pos = 0.0
    x_pos = 20.0
    for k in range(12):
        dt = 0.05
        if k > 0:
            x_pos += 4.0 * dt
            y_pos += 4.0 * dt
        d_m = x_pos - 1.6
        depth.fill(d_m)
        u_px = 320.0 - (y_pos / d_m) * 320.0
        tracks = [(11, "car", 0.9, u_px, 240.0, 60.0, 50.0)]
        lidar_boxes = [(x_pos, y_pos, 0.75, 4.2, 1.9, 1.5)]
        out = eng.fuse(1.0 + k * dt, 0.0, tracks, depth, intrinsics, lidar_boxes, ego_wz=0.0)

    assert out[0].is_stationary is False
    assert math.isclose(out[0].heading, math.pi / 4.0, abs_tol=0.15)
    learned_heading = out[0].heading

    # Now the car stops; it transitions back to stationary and preserves its learned heading
    for m in range(1, 16):
        tracks = [(11, "car", 0.9, u_px, 240.0, 60.0, 50.0)]
        lidar_boxes = [(x_pos, y_pos, 0.75, 4.2, 1.9, 1.5)]
        out = eng.fuse(1.0 + (11 + m) * 0.05, 0.0, tracks, depth, intrinsics, lidar_boxes, ego_wz=0.0)

    assert out[0].is_stationary is True
    assert math.isclose(out[0].heading, learned_heading, abs_tol=0.1)


def test_surround_exact_side_and_rear_car_detection_with_radar_and_rear_cam():
    eng = SensorFusionEngine()
    # Car on exact side (x=0.0, y=+3.5) and rear car at (x=-12.0, y=0.0) without front camera tracks
    side_box = (0.0, 3.5, 0.75, 4.3, 1.9, 1.5)
    rear_box = (-12.0, 0.0, 0.75, 4.3, 1.9, 1.5)
    rear_dets = [("car", 0.91, math.pi)]
    radar_pts = np.array([
        [-12.0, 0.0, 0.75, 4.0],
        [-12.1, 0.2, 0.75, 4.0],
    ], dtype=np.float32)

    out1 = eng.fuse(1.0, 5.0, [], None, None, [side_box, rear_box], rear_dets=rear_dets, radar_pts=radar_pts)
    assert len(out1) == 2
    assert all(o.class_name == "car" for o in out1)
    assert any(abs(o.x) < 0.5 and 3.0 < o.y < 4.0 for o in out1)
    rear_out = [o for o in out1 if o.x < -10.0][0]
    assert rear_out.confidence > 0.85

    # Next frames: rear car advances closer (x=-11.5) while side car moves forward alongside ego
    out2 = eng.fuse(
        1.1,
        5.0,
        [],
        None,
        None,
        [(0.2, 3.5, 0.75, 4.3, 1.9, 1.5), (-11.5, 0.0, 0.75, 4.3, 1.9, 1.5)],
        rear_dets=rear_dets,
        radar_pts=radar_pts,
    )
    assert len(out2) == 2
    assert len({o.track_id for o in out1} & {o.track_id for o in out2}) == 2


def test_stopped_car_with_lateral_lidar_jitter_never_turns_sideways():
    eng = SensorFusionEngine(cam_x=1.6, cam_y=0.0, cam_z=1.45, cam_pitch_deg=0.0)
    depth = np.full((480, 640), 7.0, dtype=np.float32)
    intrinsics = (320.0, 320.0, 320.0, 240.0)

    # Simulate ego stopped behind a stopped car whose LiDAR/depth lateral centroid jitters +-0.25m
    # (which previously spiked wy > 1.5 m/s and froze a sideways 60-90 deg heading)
    for k in range(25):
        jy = 0.25 if (k % 3 == 0) else (-0.25 if (k % 3 == 1) else 0.0)
        tracks = [(33, "car", 0.94, 320.0 - jy * 20.0, 240.0, 95.0, 75.0)]
        lidar_boxes = [(8.6, jy, 0.75, 4.2, 1.9, 1.5)]
        out = eng.fuse(1.0 + k * 0.05, 0.0, tracks, depth, intrinsics, lidar_boxes, ego_wz=0.0)
        assert len(out) == 1
        assert out[0].is_stationary is True
        assert abs(out[0].heading) < 1e-6


def test_steady_truck_lateral_centroid_jump_and_rviz_status_banner():
    eng = SensorFusionEngine(cam_x=1.6, cam_y=0.0, cam_z=1.45, cam_pitch_deg=0.0)
    depth = np.full((480, 640), 12.0, dtype=np.float32)
    intrinsics = (320.0, 320.0, 320.0, 240.0)

    # Passing a parked truck whose LiDAR centroid jumps laterally by +0.9m over 4 frames
    x_world = 14.0
    for k in range(10):
        t = 1.0 + k * 0.05
        x_rel = x_world - 5.0 * (k * 0.05)
        y_cluster = -3.4 + (0.95 if k >= 4 else 0.0)
        depth.fill(max(2.0, x_rel - 1.6))
        tracks = [(44, "truck", 0.9, 320.0 - (y_cluster / max(2.0, x_rel - 1.6)) * 320.0, 240.0, 80.0, 70.0)]
        lidar_boxes = [(x_rel, y_cluster, 1.0, 5.2, 2.2, 2.0)]
        out = eng.fuse(t, 5.0, tracks, depth, intrinsics, lidar_boxes, ego_wz=0.0)
        assert len(out) == 1
        assert out[0].is_stationary is True
        assert abs(out[0].heading) < 1e-6

    beh_red = BehaviorState(state=BehaviorState.STATE_STOPPING_FOR_RED_LIGHT, reason="red_light_line_0.0m")
    assert format_ego_status_banner(0.0, beh_red, None)[0] == "STOPPED: RED TRAFFIC LIGHT"

    beh_ped = BehaviorState(state=BehaviorState.STATE_PEDESTRIAN_YIELDING, reason="pedestrian_at_7.0m")
    assert format_ego_status_banner(0.0, beh_ped, None)[0] == "STOPPED: PEDESTRIAN CROSSING"

    beh_veh = BehaviorState(state=BehaviorState.STATE_VEHICLE_FOLLOWING, reason="stopped_behind_car")
    assert format_ego_status_banner(0.0, beh_veh, None)[0] == "STOPPED: VEHICLE AHEAD"

    beh_ov = BehaviorState(state=BehaviorState.STATE_OBSTACLE_AVOIDANCE, lane_change_direction=-1, reason="avoid_static_car")
    assert format_ego_status_banner(4.0, beh_ov, None)[0] == "OVERTAKING LEFT"


def test_decelerating_oncoming_car_never_freezes_sideways_when_stopped():
    eng = SensorFusionEngine(cam_x=1.6, cam_y=0.0, cam_z=1.45, cam_pitch_deg=0.0)
    depth = np.full((480, 640), 15.0, dtype=np.float32)
    intrinsics = (320.0, 320.0, 320.0, 240.0)

    # Oncoming left-lane car approaches (vx = -6.0 m/s), decelerates with lateral LiDAR wobble, and stops
    x_pos = 24.0
    dt = 0.05
    for k in range(18):
        if k < 8:
            x_pos -= 6.0 * dt
            y_pos = 3.5
        else:
            # Decelerating to zero with lateral LiDAR shift up to +-0.6m
            x_pos -= max(0.0, (12 - k) * 0.03)
            y_pos = 3.5 + (0.6 if k % 2 == 0 else -0.2)
        d_m = max(2.0, x_pos - 1.6)
        depth.fill(d_m)
        u_px = 320.0 - (y_pos / d_m) * 320.0
        tracks = [(55, "car", 0.93, u_px, 240.0, 75.0, 65.0)]
        lidar_boxes = [(x_pos, y_pos, 0.75, 4.4, 1.9, 1.5)]
        out = eng.fuse(1.0 + k * dt, 0.0, tracks, depth, intrinsics, lidar_boxes, ego_wz=0.0)

    # Hold stopped for 6 frames -> must stay stationary and longitudinal (cos ~ -1, sin ~ 0)
    for m in range(6):
        tracks = [(55, "car", 0.93, u_px, 240.0, 75.0, 65.0)]
        lidar_boxes = [(x_pos, 3.5, 0.75, 4.4, 1.9, 1.5)]
        out = eng.fuse(1.0 + (18 + m) * dt, 0.0, tracks, depth, intrinsics, lidar_boxes, ego_wz=0.0)
    assert out[0].is_stationary is True
    assert abs(math.sin(out[0].heading)) < 0.35
