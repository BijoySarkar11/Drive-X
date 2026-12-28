"""Keyboard manual teleoperation node for testing CARLA vehicle control directly."""

import select
import sys
import termios
import tty

import rclpy
from ackermann_msgs.msg import AckermannDriveStamped
from rclpy.node import Node

HELP = """
Manual CARLA Vehicle Control (WASD / Space / Q):
  W : accelerate forward
  S : brake / decelerate
  A : steer left
  D : steer right
  Space : full brake & center steering
  Q : quit
"""


class ManualTeleopNode(Node):
    def __init__(self) -> None:
        super().__init__("manual_teleop_node")
        self.pub = self.create_publisher(AckermannDriveStamped, "/vehicle/control", 10)
        self.steer = 0.0
        self.accel = 0.0
        self.speed = 0.0

    def publish_cmd(self) -> None:
        msg = AckermannDriveStamped()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = "base_link"
        msg.drive.steering_angle = float(self.steer)
        msg.drive.acceleration = float(self.accel)
        msg.drive.speed = float(self.speed)
        self.pub.publish(msg)


def main(args=None) -> None:
    rclpy.init(args=args)
    node = ManualTeleopNode()
    print(HELP)
    settings = termios.tcgetattr(sys.stdin)
    try:
        tty.setraw(sys.stdin.fileno())
        while rclpy.ok():
            rlist, _, _ = select.select([sys.stdin], [], [], 0.05)
            if rlist:
                ch = sys.stdin.read(1).lower()
                if ch == "q":
                    break
                if ch == "w":
                    node.accel = 1.8
                    node.speed = 8.0
                elif ch == "s":
                    node.accel = -3.0
                    node.speed = 0.0
                elif ch == "a":
                    node.steer = min(0.8, node.steer + 0.1)
                elif ch == "d":
                    node.steer = max(-0.8, node.steer - 0.1)
                elif ch == " ":
                    node.steer = 0.0
                    node.accel = -4.0
                    node.speed = 0.0
            else:
                node.steer *= 0.9
            node.publish_cmd()
            rclpy.spin_once(node, timeout_sec=0.0)
    finally:
        termios.tcsetattr(sys.stdin, termios.TCSADRAIN, settings)
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
