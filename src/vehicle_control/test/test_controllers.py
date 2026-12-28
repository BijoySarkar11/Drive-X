import math
from vehicle_control.controllers import (
    PidConfig,
    PidSpeedController,
    PurePursuitConfig,
    PurePursuitController,
)


def test_pure_pursuit_left_circle():
    cfg = PurePursuitConfig(wheelbase_m=2.875, max_steer_rate_rad_s=0.0, base_lookahead_m=5.0, lookahead_gain_s=0.0, min_lookahead_m=5.0, max_lookahead_m=5.0)
    pp = PurePursuitController(cfg)
    # Circle of radius R = 20 m turning left (+Y), ego at (0, 0) facing +X (yaw=0).
    R = 20.0
    pts = [(R * math.sin(a), R * (1.0 - math.cos(a))) for a in [i * 0.02 for i in range(1, 40)]]
    steer, _ = pp.compute_steering(0.0, 0.0, 0.0, 5.0, pts, dt=0.05)
    expected = math.atan(2.875 / R)
    assert steer > 0.0
    assert abs(steer - expected) < 0.03


def test_pure_pursuit_rate_limit():
    cfg = PurePursuitConfig(max_steer_rate_rad_s=1.0)
    pp = PurePursuitController(cfg)
    pts = [(4.0, 4.0)]
    steer1, _ = pp.compute_steering(0.0, 0.0, 0.0, 0.0, pts, dt=0.05)
    assert abs(steer1) <= 0.05 + 1e-6


def test_pid_acceleration_and_stop():
    pid = PidSpeedController(PidConfig())
    a_acc = pid.compute_acceleration(8.0, 2.0, 0.05)
    assert a_acc > 0.0

    a_dec = pid.compute_acceleration(2.0, 8.0, 0.05)
    assert a_dec < 0.0

    a_hold = pid.compute_acceleration(0.0, 0.05, 0.05)
    assert a_hold < -1.0


def test_reverse_pure_pursuit_and_pid():
    cfg = PurePursuitConfig(wheelbase_m=2.875, max_steer_rate_rad_s=0.0, base_lookahead_m=5.0, lookahead_gain_s=0.0, min_lookahead_m=5.0, max_lookahead_m=5.0)
    pp = PurePursuitController(cfg)
    # Target 6m behind and 2.5m to the right (-Y) -> steer < 0 (front wheels right swings rear right)
    pts_rev = [(-2.0, -0.5), (-6.0, -2.5)]
    steer, _ = pp.compute_steering(0.0, 0.0, 0.0, -1.5, pts_rev, dt=0.05, reverse=True)
    assert steer < 0.0

    pid = PidSpeedController(PidConfig())
    a_rev = pid.compute_acceleration(-2.0, 0.0, 0.05)
    assert a_rev > 0.0
