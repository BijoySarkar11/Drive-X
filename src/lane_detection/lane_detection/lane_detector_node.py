"""ROS 2 node wrapping LaneDetectorPipeline."""

import rclpy
from autonomous_interfaces.msg import LaneState
from cv_bridge import CvBridge
from rclpy.node import Node
from sensor_msgs.msg import Image

from lane_detection.lane_pipeline import LaneDetectorPipeline


class LaneDetectorNode(Node):
    def __init__(self) -> None:
        super().__init__("lane_detector_node")
        self.declare_parameter("publish_debug_image", True)
        self.declare_parameter("lane_width_m", 3.5)

        self._pipeline = LaneDetectorPipeline(
            lane_width_m=float(self.get_parameter("lane_width_m").value)
        )
        self._bridge = CvBridge()

        self._lane_pub = self.create_publisher(LaneState, "/perception/lane", 10)
        self._dbg_pub = self.create_publisher(Image, "/perception/lane_debug", 10)
        self.create_subscription(Image, "/camera/rgb/image", self._on_image, 5)
        self.get_logger().info("lane_detector_node ready.")

    def _on_image(self, msg: Image) -> None:
        bgr = self._bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")
        draw_dbg = bool(self.get_parameter("publish_debug_image").value)
        res = self._pipeline.process(bgr, draw_debug=draw_dbg)

        out = LaneState()
        out.header = msg.header
        out.header.frame_id = "base_link"
        out.detected = res.detected
        out.left_detected = res.left_detected
        out.right_detected = res.right_detected
        out.left_coeffs = res.left_coeffs
        out.right_coeffs = res.right_coeffs
        out.center_coeffs = res.center_coeffs
        out.lateral_offset_m = res.lateral_offset_m
        out.heading_error_rad = res.heading_error_rad
        out.curvature = res.curvature
        out.lane_width_m = res.lane_width_m
        out.confidence = res.confidence
        self._lane_pub.publish(out)

        if draw_dbg and res.debug_bgr is not None:
            dbg_msg = self._bridge.cv2_to_imgmsg(res.debug_bgr, encoding="bgr8")
            dbg_msg.header = msg.header
            self._dbg_pub.publish(dbg_msg)


def main(args=None) -> None:
    rclpy.init(args=args)
    node = LaneDetectorNode()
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
