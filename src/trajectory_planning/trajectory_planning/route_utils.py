"""Curvature estimation, lateral lane-offset shaping, collision checking, and speed profiling."""

import math
from typing import List, Optional, Sequence, Tuple


def menger_curvature(
    p0: Tuple[float, float], p1: Tuple[float, float], p2: Tuple[float, float]
) -> float:
    """Unsigned curvature (1/m) through three 2D points using circumradius formula."""
    x0, y0 = p0
    x1, y1 = p1
    x2, y2 = p2
    d01 = math.hypot(x1 - x0, y1 - y0)
    d12 = math.hypot(x2 - x1, y2 - y1)
    d02 = math.hypot(x2 - x0, y2 - y0)
    denom = d01 * d12 * d02
    if denom < 1e-6:
        return 0.0
    twice_area = abs((x1 - x0) * (y2 - y0) - (y1 - y0) * (x2 - x0))
    return (2.0 * twice_area) / denom


def compute_curvatures(
    points_xy: Sequence[Tuple[float, float]], window_pts: int = 2
) -> List[float]:
    """Compute smoothed curvature (max over +-window_pts) for each waypoint."""
    n = len(points_xy)
    if n < 3:
        return [0.0] * n
    raw = [0.0] * n
    for i in range(1, n - 1):
        raw[i] = menger_curvature(points_xy[i - 1], points_xy[i], points_xy[i + 1])
    raw[0] = raw[1]
    raw[-1] = raw[-2]

    if window_pts <= 0:
        return raw
    smoothed = [0.0] * n
    for i in range(n):
        lo = max(0, i - window_pts)
        hi = min(n, i + window_pts + 1)
        smoothed[i] = max(raw[lo:hi])
    return smoothed


def apply_lateral_pass_offset(
    points_xy: Sequence[Tuple[float, float]],
    yaws: Sequence[float],
    lane_width_m: float = 3.5,
    pass_start_m: float = 3.0,
    pass_peak_m: float = 18.0,
    pass_end_m: float = 38.0,
    return_to_lane: bool = True,
    pass_hold_end_m: Optional[float] = None,
    start_offset_m: float = 0.0,
) -> List[Tuple[float, float]]:
    """Offset trajectory smoothly into left lane (+left in ROS), optionally hold, and return."""
    hold_end = pass_peak_m if pass_hold_end_m is None else max(pass_peak_m, pass_hold_end_m)
    out: List[Tuple[float, float]] = []
    s = 0.0
    for i, (px, py) in enumerate(points_xy):
        if i > 0:
            s += math.hypot(px - points_xy[i - 1][0], py - points_xy[i - 1][1])
        offset = start_offset_m
        if s <= pass_start_m:
            offset = start_offset_m
        elif s < pass_peak_m:
            u = (s - pass_start_m) / max(1e-3, pass_peak_m - pass_start_m)
            offset = start_offset_m + (lane_width_m - start_offset_m) * 0.5 * (1.0 - math.cos(math.pi * u))
        elif s <= hold_end:
            offset = lane_width_m
        else:
            if not return_to_lane:
                offset = lane_width_m
            elif s < pass_end_m:
                u = (s - hold_end) / max(1e-3, pass_end_m - hold_end)
                offset = lane_width_m * 0.5 * (1.0 + math.cos(math.pi * u))
            else:
                offset = 0.0
        nx = -math.sin(yaws[i])
        ny = math.cos(yaws[i])
        out.append((px + offset * nx, py + offset * ny))
    return out


def compute_adaptive_pass_profile(
    obstacles_base_link: Sequence[Tuple[float, float, float, float]],
    cur_lat_offset_m: float,
    lane_width_m: float = 3.5,
    pass_dir: int = -1,
) -> Tuple[float, float, float, float]:
    """Return (pass_start_m, pass_peak_m, pass_hold_end_m, pass_end_m) tailored to obstacle distance."""
    ahead = [
        o for o in obstacles_base_link
        if 0.5 <= o[0] <= 28.0 and abs(o[1]) <= 2.3
    ]
    if ahead:
        ox, _, sx, _ = min(ahead, key=lambda o: o[0])
        rear_s = max(0.8, ox - 0.5 * sx)
        front_s = max(rear_s + 2.0, ox + 0.5 * sx)
        pass_start = 0.0
        pass_peak = max(1.8, min(10.0, rear_s - 0.5))
        hold_end = max(pass_peak + 5.0, front_s + 3.5)
        pass_end = hold_end + 14.0
    else:
        if pass_dir == 1:
            beside = [
                o for o in obstacles_base_link
                if -3.5 <= o[0] <= 4.5 and -1.2 <= o[1] <= 4.5
            ]
        else:
            beside = [
                o for o in obstacles_base_link
                if -3.5 <= o[0] <= 4.5 and -4.5 <= o[1] <= 1.2
            ]
        if beside:
            ox, _, sx, _ = max(beside, key=lambda o: o[0])
            pass_start = 0.0
            pass_peak = 0.5
            hold_end = max(4.0, ox + 0.5 * sx + 3.5)
            pass_end = hold_end + 14.0
        else:
            pass_start, pass_peak, hold_end, pass_end = 0.0, 6.0, 14.0, 28.0

    target_sign = 1.0 if pass_dir == -1 else -1.0
    if cur_lat_offset_m * target_sign >= abs(lane_width_m) - 0.35:
        pass_peak = min(pass_peak, 0.5)
        hold_end = max(pass_peak, hold_end)
    return pass_start, pass_peak, hold_end, pass_end


def check_trajectory_collision(
    points_xy: Sequence[Tuple[float, float]],
    ego_x: float,
    ego_y: float,
    ego_yaw: float,
    obstacles_base_link: Sequence[Tuple[float, float, float, float]],  # x, y, sx, sy
    ego_radius_m: float = 1.1,
    check_horizon_m: float = 18.0,
    min_check_s: float = 0.0,
) -> bool:
    """Return True if any trajectory point within [min_check_s, check_horizon_m] collides with an obstacle."""
    if not obstacles_base_link or not points_xy:
        return False
    cos_y = math.cos(ego_yaw)
    sin_y = math.sin(ego_yaw)
    s = 0.0
    for i, (wx, wy) in enumerate(points_xy):
        if i > 0:
            s += math.hypot(wx - points_xy[i - 1][0], wy - points_xy[i - 1][1])
        if s < min_check_s:
            continue
        if s > check_horizon_m:
            break
        dx = wx - ego_x
        dy = wy - ego_y
        bx = cos_y * dx + sin_y * dy
        by = -sin_y * dx + cos_y * dy
        for ox, oy, osx, osy in obstacles_base_link:
            dx_box = max(0.0, abs(bx - ox) - 0.5 * max(0.4, osx))
            dy_box = max(0.0, abs(by - oy) - 0.5 * max(0.4, osy))
            if math.hypot(dx_box, dy_box) < (ego_radius_m + 0.15):
                return True
    return False


def compute_speed_profile(
    points_xy: Sequence[Tuple[float, float]],
    curvatures: Sequence[float],
    stop_indices: Sequence[int],
    start_speed_mps: float,
    cruise_speed_mps: float,
    max_lat_accel_mps2: float,
    max_accel_mps2: float,
    max_decel_mps2: float,
) -> Tuple[List[float], List[float]]:
    """Return (arc_lengths_m, target_speeds_mps) respecting curve & braking limits."""
    n = len(points_xy)
    if n == 0:
        return [], []

    arc_s = [0.0] * n
    for i in range(1, n):
        ds = math.hypot(points_xy[i][0] - points_xy[i - 1][0], points_xy[i][1] - points_xy[i - 1][1])
        arc_s[i] = arc_s[i - 1] + ds

    speeds = [0.0] * n
    for i in range(n):
        k = max(abs(curvatures[i]), 1e-4)
        v_curve = math.sqrt(max_lat_accel_mps2 / k)
        speeds[i] = min(cruise_speed_mps, v_curve)

    if stop_indices:
        first_stop = min(i for i in stop_indices if 0 <= i < n)
        for i in range(first_stop, n):
            speeds[i] = 0.0

    # Backward braking pass so corners and stops are decelerated for ahead of time.
    for i in range(n - 2, -1, -1):
        ds = max(0.0, arc_s[i + 1] - arc_s[i])
        v_allow = math.sqrt(max(0.0, speeds[i + 1] ** 2 + 2.0 * max_decel_mps2 * ds))
        speeds[i] = min(speeds[i], v_allow)

    # Forward acceleration pass starting from current speed.
    if speeds[0] > 0.0:
        speeds[0] = min(speeds[0], max(start_speed_mps, 2.0))
    for i in range(1, n):
        ds = max(0.0, arc_s[i] - arc_s[i - 1])
        v_allow = math.sqrt(max(0.0, speeds[i - 1] ** 2 + 2.0 * max_accel_mps2 * ds))
        speeds[i] = min(speeds[i], v_allow)

    return arc_s, speeds
