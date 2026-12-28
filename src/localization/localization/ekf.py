"""2D Extended Kalman Filter fusing odometry, IMU yaw-rate, and GNSS position."""

import math
from typing import Tuple

import numpy as np


def normalize_angle(a: float) -> float:
    return (a + math.pi) % (2.0 * math.pi) - math.pi


class LocalizationEKF:
    """State: [x, y, yaw, v]^T in odom/map frame."""

    def __init__(self) -> None:
        self.x = np.zeros(4, dtype=np.float64)
        self.P = np.eye(4, dtype=np.float64) * 0.5
        self.initialized = False

    def initialize(self, x: float, y: float, yaw: float, v: float) -> None:
        self.x = np.array([x, y, normalize_angle(yaw), v], dtype=np.float64)
        self.P = np.diag([0.1, 0.1, 0.05, 0.1])
        self.initialized = True

    def predict(self, dt: float, yaw_rate_rad_s: float, accel_x_mps2: float = 0.0) -> None:
        if not self.initialized or dt <= 0.0:
            return
        x, y, yaw, v = self.x
        v_new = v + accel_x_mps2 * dt
        yaw_new = normalize_angle(yaw + yaw_rate_rad_s * dt)
        x_new = x + v * math.cos(yaw) * dt
        y_new = y + v * math.sin(yaw) * dt
        self.x = np.array([x_new, y_new, yaw_new, v_new], dtype=np.float64)

        F = np.eye(4, dtype=np.float64)
        F[0, 2] = -v * math.sin(yaw) * dt
        F[0, 3] = math.cos(yaw) * dt
        F[1, 2] = v * math.cos(yaw) * dt
        F[1, 3] = math.sin(yaw) * dt
        Q = np.diag([0.02, 0.02, 0.01, 0.08]) * dt
        self.P = F @ self.P @ F.T + Q

    def update_odom(self, x: float, y: float, yaw: float, v: float) -> None:
        if not self.initialized:
            self.initialize(x, y, yaw, v)
            return
        z = np.array([x, y, yaw, v], dtype=np.float64)
        y_res = z - self.x
        y_res[2] = normalize_angle(y_res[2])
        R = np.diag([0.05, 0.05, 0.02, 0.05])
        S = self.P + R
        K = self.P @ np.linalg.inv(S)
        self.x = self.x + K @ y_res
        self.x[2] = normalize_angle(self.x[2])
        self.P = (np.eye(4) - K) @ self.P

    def update_gnss_xy(self, gx: float, gy: float) -> None:
        if not self.initialized:
            return
        H = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]], dtype=np.float64)
        z = np.array([gx, gy], dtype=np.float64)
        y_res = z - H @ self.x
        R = np.diag([2.5, 2.5])
        S = H @ self.P @ H.T + R
        K = self.P @ H.T @ np.linalg.inv(S)
        self.x = self.x + K @ y_res
        self.P = (np.eye(4) - K @ H) @ self.P

    def state(self) -> Tuple[float, float, float, float]:
        return float(self.x[0]), float(self.x[1]), float(self.x[2]), float(self.x[3])
