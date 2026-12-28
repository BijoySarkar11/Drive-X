"""ROS 2 ByteTrack node converting Detection2DArray -> TrackedObjectArray."""

import rclpy
from autonomous_interfaces.msg import TrackedObject, TrackedObjectArray
from rclpy.node import Node
from vision_msgs.msg import Detection2DArray

from object_tracking.tracker import ByteTrack2D


class ObjectTrackerNode(Node):
    def __init__(self) -> None:
        super().__init__("object_tracker_node")
        self.declare_parameter("high_thresh", 0.45)
        self.declare_parameter("low_thresh", 0.20)
        self.declare_parameter("iou_thresh", 0.25)
        self.declare_parameter("max_age", 15)

        self._tracker = ByteTrack2D(
            high_thresh=float(self.get_parameter("high_thresh").value),
            low_thresh=float(self.get_parameter("low_thresh").value),
            iou_thresh=float(self.get_parameter("iou_thresh").value),
            max_age=int(self.get_parameter("max_age").value),
        )
        self._pub = self.create_publisher(TrackedObjectArray, "/perception/tracked_objects", 10)
        self.create_subscription(Detection2DArray, "/perception/detections", self._on_detections, 10)
        self.get_logger().info("object_tracker_node ready.")

    def _on_detections(self, msg: Detection2DArray) -> None:
        dets = []
        for d in msg.detections:
            if not d.results:
                continue
            cx = float(d.bbox.center.position.x)
            cy = float(d.bbox.center.position.y)
            w = float(d.bbox.size_x)
            h = float(d.bbox.size_y)
            score = float(d.results[0].hypothesis.score)
            cls_name = str(d.results[0].hypothesis.class_id)
            dets.append((cx - 0.5 * w, cy - 0.5 * h, cx + 0.5 * w, cy + 0.5 * h, score, cls_name))

        tracks = self._tracker.update(dets)
        out = TrackedObjectArray()
        out.header = msg.header
        for t in tracks:
            obj = TrackedObject()
            obj.id = int(t.track_id)
            obj.class_name = t.class_name
            obj.confidence = float(t.score)
            # Encode 2D pixel center and bbox size cleanly in TrackedObject before 3D fusion
            obj.pose.position.x = float(0.5 * (t.box[0] + t.box[2]))
            obj.pose.position.y = float(0.5 * (t.box[1] + t.box[3]))
            obj.size.x = float(max(1.0, t.box[2] - t.box[0]))
            obj.size.y = float(max(1.0, t.box[3] - t.box[1]))
            obj.last_seen = msg.header.stamp
            out.objects.append(obj)
        self._pub.publish(out)


def main(args=None) -> None:
    rclpy.init(args=args)
    node = ObjectTrackerNode()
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
