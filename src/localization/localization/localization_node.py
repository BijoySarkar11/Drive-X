"""ROS 2 localization node fusing /vehicle/odometry, /imu/data, and /gnss/fix."""

import math
from typing import Optional

import rclpy
from nav_msgs.msg import Odometry
from rclpy.node import Node
from sensor_msgs.msg import Imu, NavSatFix

from carla_interface.transforms import euler_to_quaternion
from localization.ekf import LocalizationEKF


def _yaw_from_q(q) -> float:
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))


class LocalizationNode(Node):
    def __init__(self) -> None:
        super().__init__("localization_node")
        self._ekf = LocalizationEKF()
        self._last_imu_t: Optional[float] = None
        self._gnss_origin: Optional[tuple] = None
        self._odom_origin: Optional[tuple] = None
        self._yaw_rate: float = 0.0

        self.create_subscription(Imu, "/imu/data", self._on_imu, 20)
        self.create_subscription(Odometry, "/vehicle/odometry", self._on_odom, 20)
        self.create_subscription(NavSatFix, "/gnss/fix", self._on_gnss, 10)
        self._pose_pub = self.create_publisher(Odometry, "/localization/pose", 20)
        self.get_logger().info("localization_node (EKF) ready.")

    def _on_imu(self, msg: Imu) -> None:
        t = float(msg.header.stamp.sec) + float(msg.header.stamp.nanosec) * 1e-9
        self._yaw_rate = float(msg.angular_velocity.z)
        if self._last_imu_t is not None:
            dt = max(0.0, min(0.2, t - self._last_imu_t))
            self._ekf.predict(dt, self._yaw_rate, float(msg.linear_acceleration.x))
        self._last_imu_t = t

    def _on_gnss(self, msg: NavSatFix) -> None:
        if not self._ekf.initialized:
            return
        if self._gnss_origin is None and self._odom_origin is not None:
            self._gnss_origin = (float(msg.latitude), float(msg.longitude))
            return
        if self._gnss_origin is None or self._odom_origin is None:
            return
        lat0, lon0 = self._gnss_origin
        ox, oy = self._odom_origin
        r_earth = 6378137.0
        d_east = math.radians(float(msg.longitude) - lon0) * r_earth * math.cos(math.radians(lat0))
        d_north = math.radians(float(msg.latitude) - lat0) * r_earth
        # CARLA GNSS maps +x_carla to East (lon) and -y_carla to North (lat), matching ROS +X/+Y
        self._ekf.update_gnss_xy(ox + d_east, oy + d_north)

    def _on_odom(self, msg: Odometry) -> None:
        px = float(msg.pose.pose.position.x)
        py = float(msg.pose.pose.position.y)
        yaw = _yaw_from_q(msg.pose.pose.orientation)
        v = float(msg.twist.twist.linear.x)
        if self._odom_origin is None:
            self._odom_origin = (px, py)
        self._ekf.update_odom(px, py, yaw, v)

        ex, ey, eyaw, ev = self._ekf.state()
        out = Odometry()
        out.header = msg.header
        out.header.frame_id = "map"
        out.child_frame_id = "base_link"
        out.pose.pose.position.x = ex
        out.pose.pose.position.y = ey
        out.pose.pose.position.z = msg.pose.pose.position.z
        out.pose.pose.orientation = euler_to_quaternion(0.0, 0.0, eyaw)
        out.twist.twist.linear.x = ev
        out.twist.twist.angular.z = self._yaw_rate
        self._pose_pub.publish(out)


def main(args=None) -> None:
    rclpy.init(args=args)
    node = LocalizationNode()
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
