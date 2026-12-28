"""ROS 2 Safety Supervisor node gating /vehicle/control -> /vehicle/cmd_final."""

import time
from typing import List, Optional

import rclpy
from ackermann_msgs.msg import AckermannDriveStamped
from autonomous_interfaces.msg import BehaviorState, SafetyStatus, TrackedObjectArray
from nav_msgs.msg import Odometry
from rclpy.node import Node

from safety_supervisor.supervisor import HazardInput, SafetySupervisor


class SafetySupervisorNode(Node):
    def __init__(self) -> None:
        super().__init__("safety_supervisor_node")
        self.declare_parameter("max_brake_decel_mps2", 6.0)
        self.declare_parameter("min_confirm_frames", 2)

        self._sup = SafetySupervisor(
            max_brake_decel_mps2=float(self.get_parameter("max_brake_decel_mps2").value),
            min_confirm_frames=int(self.get_parameter("min_confirm_frames").value),
        )
        self._ego_speed = 0.0
        self._is_overtaking = False
        self._hazards: List[HazardInput] = []
        self._latest_ctrl: Optional[AckermannDriveStamped] = None

        self.create_subscription(Odometry, "/vehicle/odometry", self._on_odom, 20)
        self.create_subscription(TrackedObjectArray, "/perception/object_states", self._on_objects, 10)
        self.create_subscription(BehaviorState, "/planning/behavior", self._on_behavior, 10)
        self.create_subscription(AckermannDriveStamped, "/vehicle/control", self._on_control, 20)

        self._cmd_pub = self.create_publisher(AckermannDriveStamped, "/vehicle/cmd_final", 20)
        self._status_pub = self.create_publisher(SafetyStatus, "/vehicle/safety_status", 10)
        self.get_logger().info("safety_supervisor_node ready -> /vehicle/cmd_final")

    def _on_odom(self, msg: Odometry) -> None:
        self._ego_speed = float(msg.twist.twist.linear.x)

    def _on_behavior(self, msg: BehaviorState) -> None:
        self._is_overtaking = msg.state in (
            BehaviorState.STATE_OBSTACLE_AVOIDANCE,
            BehaviorState.STATE_LANE_CHANGING,
        )

    def _on_objects(self, msg: TrackedObjectArray) -> None:
        self._hazards = [
            HazardInput(
                obj_id=int(o.id),
                class_name=str(o.class_name),
                confidence=float(o.confidence),
                x=float(o.pose.position.x),
                y=float(o.pose.position.y),
                sx=float(o.size.x),
                sy=float(o.size.y),
                vx_rel=float(o.velocity.x),
                vy_rel=float(o.velocity.y),
            )
            for o in msg.objects
        ]

    def _on_control(self, msg: AckermannDriveStamped) -> None:
        self._latest_ctrl = msg
        is_rev = float(msg.drive.speed) < -0.05
        res = self._sup.evaluate(
            self._ego_speed,
            float(msg.drive.steering_angle),
            self._hazards,
            is_reverse=is_rev,
            is_overtaking=self._is_overtaking,
        )

        status = SafetyStatus()
        status.header = msg.header
        status.emergency_brake_active = res.emergency_brake_active
        status.min_ttc_s = res.min_ttc_s
        status.min_obstacle_distance_m = res.min_obstacle_distance_m
        status.collision_risk = res.collision_risk
        status.trigger_reason = res.trigger_reason
        self._status_pub.publish(status)

        out = AckermannDriveStamped()
        out.header = msg.header
        if res.emergency_brake_active:
            out.drive.steering_angle = 0.0
            out.drive.speed = 0.0
            out.drive.acceleration = -6.0
            now_log = time.monotonic()
            if (now_log - getattr(self, "_last_aeb_log_t", 0.0)) >= 2.0:
                self._last_aeb_log_t = now_log
                self.get_logger().warn(f"[AEB] {res.trigger_reason}")
        else:
            out.drive = msg.drive
        self._cmd_pub.publish(out)


def main(args=None) -> None:
    rclpy.init(args=args)
    node = SafetySupervisorNode()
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
