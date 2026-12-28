"""Pure Pursuit lateral steering and PID longitudinal speed controllers."""

import math
from dataclasses import dataclass
from typing import Sequence, Tuple


def clamp(val: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, val))


@dataclass
class PurePursuitConfig:
    wheelbase_m: float = 2.875
    max_steer_angle_rad: float = 1.22173
    max_steer_rate_rad_s: float = 1.2
    base_lookahead_m: float = 3.5
    lookahead_gain_s: float = 0.35
    min_lookahead_m: float = 3.0
    max_lookahead_m: float = 12.0


@dataclass
class PidConfig:
    kp: float = 1.4
    ki: float = 0.15
    kd: float = 0.05
    integral_limit: float = 4.0
    max_accel_mps2: float = 2.5
    max_decel_mps2: float = 4.5
    stop_hold_decel_mps2: float = 3.0


class PurePursuitController:
    """Geometric path-tracking steering controller in ego base_link coordinates."""

    def __init__(self, cfg: PurePursuitConfig) -> None:
        self.cfg = cfg
        self._prev_steer = 0.0

    def reset(self) -> None:
        self._prev_steer = 0.0

    def lookahead_distance(self, speed_mps: float) -> float:
        ld = self.cfg.base_lookahead_m + self.cfg.lookahead_gain_s * abs(speed_mps)
        return clamp(ld, self.cfg.min_lookahead_m, self.cfg.max_lookahead_m)

    def compute_steering(
        self,
        ego_x: float,
        ego_y: float,
        ego_yaw: float,
        speed_mps: float,
        waypoints_xy: Sequence[Tuple[float, float]],
        dt: float,
        reverse: bool = False,
    ) -> Tuple[float, Tuple[float, float]]:
        """Compute steering angle (rad, +left) and chosen lookahead point (world xy)."""
        if not waypoints_xy:
            return 0.0, (ego_x, ego_y)

        ld = self.lookahead_distance(speed_mps)
        cos_y = math.cos(ego_yaw)
        sin_y = math.sin(ego_yaw)

        target_world = waypoints_xy[-1]
        target_local = (0.0, 0.0)
        best_dist = -1.0

        for wx, wy in waypoints_xy:
            dx = wx - ego_x
            dy = wy - ego_y
            lx = cos_y * dx + sin_y * dy
            ly = -sin_y * dx + cos_y * dy
            if reverse:
                if lx >= -0.2:
                    continue
            elif lx <= 0.2:
                continue
            dist = math.hypot(lx, ly)
            if dist >= ld:
                target_world = (wx, wy)
                target_local = (lx, ly)
                break
            if dist > best_dist:
                best_dist = dist
                target_world = (wx, wy)
                target_local = (lx, ly)

        lx, ly = target_local
        d_sq = lx * lx + ly * ly
        if d_sq < 1e-4:
            raw_steer = 0.0
        else:
            raw_steer = math.atan2(2.0 * self.cfg.wheelbase_m * ly, d_sq)

        raw_steer = clamp(raw_steer, -self.cfg.max_steer_angle_rad, self.cfg.max_steer_angle_rad)
        if dt > 0.0 and self.cfg.max_steer_rate_rad_s > 0.0:
            max_delta = self.cfg.max_steer_rate_rad_s * dt
            steer = clamp(raw_steer, self._prev_steer - max_delta, self._prev_steer + max_delta)
        else:
            steer = raw_steer
        self._prev_steer = steer
        return steer, target_world


class PidSpeedController:
    """Longitudinal PID controller outputting acceleration command (m/s^2)."""

    def __init__(self, cfg: PidConfig) -> None:
        self.cfg = cfg
        self._integral = 0.0
        self._prev_error = 0.0
        self._has_prev = False

    def reset(self) -> None:
        self._integral = 0.0
        self._prev_error = 0.0
        self._has_prev = False

    def compute_acceleration(
        self, target_speed_mps: float, current_speed_mps: float, dt: float
    ) -> float:
        if target_speed_mps < -0.05:
            # Reverse speed regulation: positive accel drives reverse throttle in carla_bridge_node
            target_mag = -target_speed_mps
            cur_mag = max(0.0, -current_speed_mps)
            error = target_mag - cur_mag
            return clamp(self.cfg.kp * error, -self.cfg.max_decel_mps2, self.cfg.max_accel_mps2)

        if target_speed_mps <= 0.05 and current_speed_mps <= 0.2:
            self.reset()
            return -self.cfg.stop_hold_decel_mps2

        error = target_speed_mps - current_speed_mps
        if dt > 1e-4:
            self._integral = clamp(
                self._integral + error * dt,
                -self.cfg.integral_limit,
                self.cfg.integral_limit,
            )
            deriv = (error - self._prev_error) / dt if self._has_prev else 0.0
        else:
            deriv = 0.0

        self._prev_error = error
        self._has_prev = True

        accel = self.cfg.kp * error + self.cfg.ki * self._integral + self.cfg.kd * deriv
        return clamp(accel, -self.cfg.max_decel_mps2, self.cfg.max_accel_mps2)
