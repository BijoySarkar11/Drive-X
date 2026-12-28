"""YOLO11n + HSV traffic light detector node for ROS 2."""

import os
import cv2
import rclpy
import torch
from cv_bridge import CvBridge
from rclpy.node import Node
from sensor_msgs.msg import Image
from ultralytics import YOLO
from vision_msgs.msg import Detection2D, Detection2DArray, ObjectHypothesisWithPose

from object_detection.tl_classifier import classify_traffic_light_bgr

CLASS_ALIASES = {
    "person": "pedestrian",
    "bicycle": "bicycle",
    "car": "car",
    "motorcycle": "motorcycle",
    "bus": "bus",
    "truck": "truck",
    "traffic light": "traffic_light",
    "stop sign": "stop_sign",
}


class ObjectDetectorNode(Node):
    """Runs YOLO11n on /camera/rgb/image and publishes Detection2DArray."""

    def __init__(self) -> None:
        super().__init__("object_detector_node")
        self.declare_parameter("model_path", "models/yolo11n.pt")
        self.declare_parameter("confidence_threshold", 0.35)
        self.declare_parameter("imgsz", 640)
        self.declare_parameter("device", "cuda:0" if torch.cuda.is_available() else "cpu")
        self.declare_parameter("publish_debug_image", True)

        model_path = str(self.get_parameter("model_path").value)
        if not os.path.isabs(model_path) and not os.path.exists(model_path):
            # Walk up from this file to locate a workspace-relative model when launched outside repo root
            cur = os.path.dirname(os.path.realpath(__file__))
            for _ in range(8):
                candidate = os.path.join(cur, model_path)
                if os.path.exists(candidate):
                    model_path = candidate
                    break
                parent = os.path.dirname(cur)
                if parent == cur:
                    break
                cur = parent
        model_dir = os.path.dirname(model_path)
        if model_dir:
            os.makedirs(model_dir, exist_ok=True)
        self._device = str(self.get_parameter("device").value)
        self._model = YOLO(model_path)
        self._bridge = CvBridge()

        self._det_pub = self.create_publisher(Detection2DArray, "/perception/detections", 10)
        self._rear_det_pub = self.create_publisher(Detection2DArray, "/perception/rear_detections", 10)
        self._dbg_pub = self.create_publisher(Image, "/perception/debug_image", 10)
        self.create_subscription(Image, "/camera/rgb/image", self._on_image, 5)
        self.create_subscription(Image, "/camera/rear/image", self._on_rear_image, 5)
        self.get_logger().info(f"object_detector_node ready (model={model_path}, device={self._device})")

    def _run_yolo(self, msg: Image, imgsz: int, is_rear: bool, draw_dbg: bool):
        bgr = self._bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")
        conf = float(self.get_parameter("confidence_threshold").value)

        results = self._model.predict(
            source=bgr,
            conf=conf if is_rear else min(conf, 0.20),
            imgsz=imgsz,
            device=self._device,
            verbose=False,
        )
        arr = Detection2DArray()
        arr.header = msg.header

        dbg = bgr.copy() if draw_dbg else None
        h_img, w_img = bgr.shape[:2]

        if results:
            res = results[0]
            names = res.names
            for box in res.boxes:
                cls_id = int(box.cls.item())
                raw_name = names.get(cls_id, str(cls_id))
                mapped = CLASS_ALIASES.get(raw_name)
                if mapped is None:
                    continue
                if is_rear and mapped in ("traffic_light", "stop_sign"):
                    continue

                score = float(box.conf.item())
                min_score = 0.20 if (mapped == "traffic_light" and not is_rear) else conf
                if score < min_score:
                    continue
                x1, y1, x2, y2 = [float(v) for v in box.xyxy[0].tolist()]
                x1c, y1c = max(0, int(x1)), max(0, int(y1))
                x2c, y2c = min(w_img, int(x2)), min(h_img, int(y2))

                label = mapped
                if mapped == "traffic_light" and not is_rear and x2c > x1c and y2c > y1c:
                    tl_state, _ = classify_traffic_light_bgr(bgr[y1c:y2c, x1c:x2c])
                    label = f"traffic_light_{tl_state}"

                det = Detection2D()
                det.header = msg.header
                det.bbox.center.position.x = 0.5 * (x1 + x2)
                det.bbox.center.position.y = 0.5 * (y1 + y2)
                det.bbox.size_x = max(1.0, x2 - x1)
                det.bbox.size_y = max(1.0, y2 - y1)

                hyp = ObjectHypothesisWithPose()
                hyp.hypothesis.class_id = label
                hyp.hypothesis.score = score
                det.results.append(hyp)
                arr.detections.append(det)

                if dbg is not None:
                    color = (0, 255, 0)
                    if "red" in label:
                        color = (0, 0, 255)
                    elif "yellow" in label:
                        color = (0, 220, 255)
                    elif label == "pedestrian":
                        color = (255, 165, 0)
                    cv2.rectangle(dbg, (x1c, y1c), (x2c, y2c), color, 2)
                    cv2.putText(
                        dbg,
                        f"{label} {score:.2f}",
                        (x1c, max(15, y1c - 5)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.5,
                        color,
                        1,
                        cv2.LINE_AA,
                    )
        return arr, dbg

    def _on_image(self, msg: Image) -> None:
        imgsz = int(self.get_parameter("imgsz").value)
        draw_dbg = bool(self.get_parameter("publish_debug_image").value)
        arr, dbg = self._run_yolo(msg, imgsz=imgsz, is_rear=False, draw_dbg=draw_dbg)
        self._det_pub.publish(arr)
        if dbg is not None:
            dbg_msg = self._bridge.cv2_to_imgmsg(dbg, encoding="bgr8")
            dbg_msg.header = msg.header
            self._dbg_pub.publish(dbg_msg)

    def _on_rear_image(self, msg: Image) -> None:
        arr, _ = self._run_yolo(msg, imgsz=480, is_rear=True, draw_dbg=False)
        self._rear_det_pub.publish(arr)


def main(args=None) -> None:
    rclpy.init(args=args)
    node = ObjectDetectorNode()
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
