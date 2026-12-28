"""ROS 2 Pure Pursuit + PID vehicle control node."""

import math
from typing import Optional

import rclpy
from ackermann_msgs.msg import AckermannDriveStamped
from autonomous_interfaces.msg import Trajectory
from nav_msgs.msg import Odometry
from rclpy.node import Node

from vehicle_control.controllers import (
    PidConfig,
    PidSpeedController,
    PurePursuitConfig,
    PurePursuitController,
)


def _yaw_from_quaternion(q) -> float:
    siny_cosp = 2.0 * (q.w * q.z + q.x * q.y)
    cosy_cosp = 1.0 - 2.0 * (q.y * q.y + q.z * q.z)
    return math.atan2(siny_cosp, cosy_cosp)


class VehicleControlNode(Node):
    """Tracks /planning/trajectory using Pure Pursuit steering and PID speed control."""

    def __init__(self) -> None:
        super().__init__("vehicle_control_node")
        self._declare_parameters()

        pp_cfg = PurePursuitConfig(
            wheelbase_m=float(self.get_parameter("wheelbase_m").value),
            max_steer_angle_rad=float(self.get_parameter("max_steer_angle_rad").value),
            max_steer_rate_rad_s=float(self.get_parameter("max_steer_rate_rad_s").value),
            base_lookahead_m=float(self.get_parameter("base_lookahead_m").value),
            lookahead_gain_s=float(self.get_parameter("lookahead_gain_s").value),
            min_lookahead_m=float(self.get_parameter("min_lookahead_m").value),
            max_lookahead_m=float(self.get_parameter("max_lookahead_m").value),
        )
        pid_cfg = PidConfig(
            kp=float(self.get_parameter("pid.kp").value),
            ki=float(self.get_parameter("pid.ki").value),
            kd=float(self.get_parameter("pid.kd").value),
            integral_limit=float(self.get_parameter("pid.integral_limit").value),
            max_accel_mps2=float(self.get_parameter("pid.max_accel_mps2").value),
            max_decel_mps2=float(self.get_parameter("pid.max_decel_mps2").value),
            stop_hold_decel_mps2=float(self.get_parameter("pid.stop_hold_decel_mps2").value),
        )

        self._pp = PurePursuitController(pp_cfg)
        self._pid = PidSpeedController(pid_cfg)

        self._odom: Optional[Odometry] = None
        self._traj: Optional[Trajectory] = None
        self._last_traj_wall_s: float = 0.0
        self._last_tick_wall_s: float = self._now_wall_s()

        self.create_subscription(Odometry, "/vehicle/odometry", self._on_odom, 20)
        self.create_subscription(Trajectory, "/planning/trajectory", self._on_trajectory, 10)

        out_topic = str(self.get_parameter("output_topic").value)
        self._cmd_pub = self.create_publisher(AckermannDriveStamped, out_topic, 10)

        rate_hz = float(self.get_parameter("control_rate_hz").value)
        self._timer = self.create_timer(1.0 / rate_hz, self._on_timer)
        self.get_logger().info(f"vehicle_control_node ready at {rate_hz:.1f} Hz -> {out_topic}")

    def _declare_parameters(self) -> None:
        defaults = {
            "control_rate_hz": 20.0,
            "trajectory_timeout_s": 0.75,
            "speed_preview_distance_m": 1.5,
            "output_topic": "/vehicle/control",
            "wheelbase_m": 2.875,
            "max_steer_angle_rad": 1.22173,
            "max_steer_rate_rad_s": 1.35,
            "base_lookahead_m": 4.0,
            "lookahead_gain_s": 0.35,
            "min_lookahead_m": 3.5,
            "max_lookahead_m": 12.0,
            "pid.kp": 1.4,
            "pid.ki": 0.15,
            "pid.kd": 0.05,
            "pid.integral_limit": 4.0,
            "pid.max_accel_mps2": 2.5,
            "pid.max_decel_mps2": 4.5,
            "pid.stop_hold_decel_mps2": 3.0,
        }
        for k, v in defaults.items():
            self.declare_parameter(k, v)

    def _now_wall_s(self) -> float:
        return self.get_clock().now().nanoseconds * 1e-9

    def _on_odom(self, msg: Odometry) -> None:
        self._odom = msg

    def _on_trajectory(self, msg: Trajectory) -> None:
        self._traj = msg
        self._last_traj_wall_s = self._now_wall_s()

    def _select_target_speed(self, ego_x: float, ego_y: float) -> float:
        pts = self._traj.points
        if not pts:
            return 0.0
        # Find nearest waypoint, then preview speed slightly ahead along arc length.
        best_i = 0
        best_d2 = float("inf")
        for i, p in enumerate(pts):
            dx = p.pose.position.x - ego_x
            dy = p.pose.position.y - ego_y
            d2 = dx * dx + dy * dy
            if d2 < best_d2:
                best_d2 = d2
                best_i = i

        preview_dist = float(self.get_parameter("speed_preview_distance_m").value)
        s0 = pts[best_i].s_m
        target_speed = pts[best_i].target_speed_mps
        for j in range(best_i, len(pts)):
            if pts[j].is_stop and (pts[j].s_m - s0) <= 1.0:
                return 0.0
            if (pts[j].s_m - s0) >= preview_dist:
                target_speed = pts[j].target_speed_mps
                break
        return max(0.0, float(target_speed))

    def _on_timer(self) -> None:
        now = self._now_wall_s()
        dt = max(1e-3, min(0.2, now - self._last_tick_wall_s))
        self._last_tick_wall_s = now

        if self._odom is None:
            return

        cmd = AckermannDriveStamped()
        cmd.header.stamp = self._odom.header.stamp
        cmd.header.frame_id = "base_link"

        timeout_s = float(self.get_parameter("trajectory_timeout_s").value)
        stale = (self._traj is None) or ((now - self._last_traj_wall_s) > timeout_s)
        if stale or not self._traj.points or not self._traj.is_collision_free:
            cmd.drive.steering_angle = 0.0
            cmd.drive.speed = 0.0
            cmd.drive.acceleration = -float(self.get_parameter("pid.stop_hold_decel_mps2").value)
            self._cmd_pub.publish(cmd)
            return

        ego_x = self._odom.pose.pose.position.x
        ego_y = self._odom.pose.pose.position.y
        ego_yaw = _yaw_from_quaternion(self._odom.pose.pose.orientation)
        speed = float(self._odom.twist.twist.linear.x)

        xy = [(p.pose.position.x, p.pose.position.y) for p in self._traj.points]
        is_reverse = float(self._traj.points[0].target_speed_mps) < -0.05
        if is_reverse:
            steer, _ = self._pp.compute_steering(ego_x, ego_y, ego_yaw, speed, xy, dt, reverse=True)
            target_speed = float(self._traj.points[0].target_speed_mps)
        else:
            steer, _ = self._pp.compute_steering(ego_x, ego_y, ego_yaw, speed, xy, dt)
            target_speed = self._select_target_speed(ego_x, ego_y)
        accel = self._pid.compute_acceleration(target_speed, speed, dt)

        cmd.drive.steering_angle = float(steer)
        cmd.drive.speed = float(target_speed)
        cmd.drive.acceleration = float(accel)
        self._cmd_pub.publish(cmd)


def main(args=None) -> None:
    rclpy.init(args=args)
    node = VehicleControlNode()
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
