"""ROS 2 LiDAR ground removal and obstacle clustering node."""

import numpy as np
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import PointCloud2, PointField
from std_msgs.msg import Header
from vision_msgs.msg import Detection3D, Detection3DArray, ObjectHypothesisWithPose

from sensor_processing.lidar_pipeline import process_lidar_points


def _xyz_to_pointcloud2(pts_xyz: np.ndarray, header: Header) -> PointCloud2:
    msg = PointCloud2()
    msg.header = header
    msg.height = 1
    msg.width = int(pts_xyz.shape[0])
    msg.fields = [
        PointField(name="x", offset=0, datatype=PointField.FLOAT32, count=1),
        PointField(name="y", offset=4, datatype=PointField.FLOAT32, count=1),
        PointField(name="z", offset=8, datatype=PointField.FLOAT32, count=1),
    ]
    msg.is_bigendian = False
    msg.point_step = 12
    msg.row_step = 12 * msg.width
    msg.is_dense = True
    msg.data = pts_xyz.astype(np.float32).tobytes()
    return msg


class LidarProcessorNode(Node):
    def __init__(self) -> None:
        super().__init__("lidar_processor_node")
        self.declare_parameter("lidar_height_m", 2.1)
        self.declare_parameter("ground_dist_thresh", 0.20)
        self.declare_parameter("cluster_eps", 0.80)
        self.declare_parameter("cluster_min_points", 8)

        self._ng_pub = self.create_publisher(PointCloud2, "/perception/lidar_nonground", 10)
        self._obs_pub = self.create_publisher(Detection3DArray, "/perception/lidar_obstacles", 10)
        self.create_subscription(PointCloud2, "/lidar/points", self._on_points, 5)
        self.get_logger().info("lidar_processor_node ready.")

    def _on_points(self, msg: PointCloud2) -> None:
        if msg.width == 0 or not msg.data:
            return
        step_floats = msg.point_step // 4
        raw = np.frombuffer(msg.data, dtype=np.float32).reshape((-1, step_floats))
        pts_xyz = raw[:, :3]

        nonground, boxes = process_lidar_points(
            pts_xyz,
            lidar_height_m=float(self.get_parameter("lidar_height_m").value),
            ground_dist_thresh=float(self.get_parameter("ground_dist_thresh").value),
            cluster_eps=float(self.get_parameter("cluster_eps").value),
            cluster_min_points=int(self.get_parameter("cluster_min_points").value),
        )

        out_header = Header(stamp=msg.header.stamp, frame_id="base_link")
        self._ng_pub.publish(_xyz_to_pointcloud2(nonground, out_header))

        arr = Detection3DArray()
        arr.header = out_header
        for b in boxes:
            det = Detection3D()
            det.header = out_header
            det.bbox.center.position.x = b.cx
            det.bbox.center.position.y = b.cy
            det.bbox.center.position.z = b.cz
            det.bbox.size.x = max(0.3, b.sx)
            det.bbox.size.y = max(0.3, b.sy)
            det.bbox.size.z = max(0.3, b.sz)
            hyp = ObjectHypothesisWithPose()
            hyp.hypothesis.class_id = "obstacle"
            hyp.hypothesis.score = min(1.0, b.num_points / 40.0)
            det.results.append(hyp)
            arr.detections.append(det)
        self._obs_pub.publish(arr)


def main(args=None) -> None:
    rclpy.init(args=args)
    node = LidarProcessorNode()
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
