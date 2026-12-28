import math
from trajectory_planning.route_utils import (
    apply_lateral_pass_offset,
    check_trajectory_collision,
    compute_adaptive_pass_profile,
    compute_curvatures,
    compute_speed_profile,
)


def test_curvature_on_circle():
    R = 15.0
    pts = [(R * math.cos(a), R * math.sin(a)) for a in [i * 0.08 for i in range(25)]]
    curvs = compute_curvatures(pts, window_pts=0)
    assert abs(curvs[10] - (1.0 / R)) < 0.01


def test_speed_profile_slows_for_curve_and_stop():
    pts = [(float(i), 0.0) for i in range(30)]
    curvs = [0.0] * 30
    curvs[20] = 0.2
    _, speeds = compute_speed_profile(
        pts, curvs, [29], start_speed_mps=8.0, cruise_speed_mps=8.0,
        max_lat_accel_mps2=2.0, max_accel_mps2=2.0, max_decel_mps2=3.0,
    )
    assert speeds[20] <= math.sqrt(2.0 / 0.2) + 1e-5
    assert speeds[29] == 0.0
    assert speeds[28] < 3.0


def test_lateral_pass_offset_and_collision_guard():
    pts = [(float(i), 0.0) for i in range(45)]
    yaws = [0.0] * 45
    shifted = apply_lateral_pass_offset(pts, yaws, lane_width_m=3.5, return_to_lane=True)
    assert abs(shifted[0][1]) < 1e-4
    assert shifted[18][1] > 3.3
    assert abs(shifted[42][1]) < 0.2

    # Obstacle on straight path triggers collision; obstacle avoided on shifted path does not
    assert check_trajectory_collision(pts, 0.0, 0.0, 0.0, [(12.0, 0.0, 4.0, 1.8)])
    assert not check_trajectory_collision(shifted, 0.0, 0.0, 0.0, [(12.0, -3.5, 4.0, 1.8)])


def test_adaptive_pass_clears_close_stopped_car():
    pts = [(float(i) * 1.5, 0.0) for i in range(30)]
    yaws = [0.0] * 30
    close_car = [(8.4, 0.0, 4.2, 1.9)]

    p_start, p_peak, p_hold, p_end = compute_adaptive_pass_profile(close_car, cur_lat_offset_m=0.0)
    pass_pts = apply_lateral_pass_offset(
        pts,
        yaws,
        lane_width_m=3.5,
        pass_start_m=p_start,
        pass_peak_m=p_peak,
        pass_end_m=p_end,
        return_to_lane=True,
        pass_hold_end_m=p_hold,
        start_offset_m=0.0,
    )
    assert not check_trajectory_collision(pass_pts, 0.0, 0.0, 0.0, close_car)
    assert pass_pts[-1][1] < 0.2

    # When ego is already shifted 3.4m left beside the car, trajectory stays in left lane until past it
    beside_car = [(1.5, -3.4, 4.2, 1.9)]
    p_s2, p_p2, p_h2, p_e2 = compute_adaptive_pass_profile(beside_car, cur_lat_offset_m=3.4)
    hold_pts = apply_lateral_pass_offset(
        pts,
        yaws,
        lane_width_m=3.5,
        pass_start_m=p_s2,
        pass_peak_m=p_p2,
        pass_end_m=p_e2,
        return_to_lane=True,
        pass_hold_end_m=p_h2,
        start_offset_m=3.4,
    )
    assert hold_pts[0][1] >= 3.3
    assert hold_pts[3][1] >= 3.4


def test_box_collision_does_not_false_trigger_on_roadside_fence():
    pts = [(float(i) * 1.5, 0.0) for i in range(15)]
    # Wide roadside fence/guardrail cluster at y=+5.22m (inner edge at +3.08m) must not block lane
    roadside_fence = [(4.85, 5.22, 3.54, 4.28)]
    assert not check_trajectory_collision(pts, 0.0, 0.0, 0.0, roadside_fence, ego_radius_m=0.95, check_horizon_m=8.5)
    # Real vehicle in left lane still triggers collision if trajectory enters left lane
    left_pts = [(float(i) * 1.5, 3.5) for i in range(15)]
    assert check_trajectory_collision(left_pts, 0.0, 0.0, 0.0, [(6.0, 3.5, 4.2, 1.9)], ego_radius_m=0.95)


def test_right_side_same_direction_pass_offset():
    pts = [(float(i) * 1.5, 0.0) for i in range(30)]
    yaws = [0.0] * 30
    stopped = [(8.0, 0.0, 4.2, 1.9)]
    p_s, p_p, p_h, p_e = compute_adaptive_pass_profile(stopped, cur_lat_offset_m=0.0, lane_width_m=3.5, pass_dir=1)
    right_pts = apply_lateral_pass_offset(
        pts,
        yaws,
        lane_width_m=-3.5,
        pass_start_m=p_s,
        pass_peak_m=p_p,
        pass_end_m=p_e,
        return_to_lane=True,
        pass_hold_end_m=p_h,
        start_offset_m=0.0,
    )
    assert min(p[1] for p in right_pts) < -3.3
    assert not check_trajectory_collision(right_pts, 0.0, 0.0, 0.0, stopped, ego_radius_m=0.85, check_horizon_m=6.5)
