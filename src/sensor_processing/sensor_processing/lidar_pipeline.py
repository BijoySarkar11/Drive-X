"""LiDAR preprocessing, RANSAC ground removal, and DBSCAN obstacle clustering."""

from dataclasses import dataclass
from typing import List, Tuple

import numpy as np
import open3d as o3d


@dataclass
class LidarBox:
    cx: float
    cy: float
    cz: float
    sx: float
    sy: float
    sz: float
    num_points: int


def process_lidar_points(
    points_xyz: np.ndarray,
    lidar_height_m: float = 2.1,
    x_range: Tuple[float, float] = (-28.0, 60.0),
    y_abs_max: float = 18.0,
    z_range_base: Tuple[float, float] = (-0.3, 2.1),
    ground_dist_thresh: float = 0.20,
    cluster_eps: float = 0.80,
    cluster_min_points: int = 8,
) -> Tuple[np.ndarray, List[LidarBox]]:
    """Transform points from lidar_link to base_link, remove ground, and cluster obstacles."""
    if points_xyz.size == 0:
        return np.empty((0, 3), dtype=np.float32), []

    pts = points_xyz[:, :3].astype(np.float64, copy=True)
    pts[:, 2] += lidar_height_m  # lidar_link -> base_link (ground near z = 0.0)

    # ROI + ego-vehicle self-body mask
    roi_mask = (
        (pts[:, 0] >= x_range[0])
        & (pts[:, 0] <= x_range[1])
        & (np.abs(pts[:, 1]) <= y_abs_max)
        & (pts[:, 2] >= z_range_base[0])
        & (pts[:, 2] <= z_range_base[1])
        & ~((np.abs(pts[:, 0]) < 2.6) & (np.abs(pts[:, 1]) < 1.15))
    )
    pts = pts[roi_mask]
    if pts.shape[0] < 15:
        return np.empty((0, 3), dtype=np.float32), []

    # Separate candidate ground points (near z=0) so RANSAC finds the road plane, not tall walls.
    pcd_all = o3d.geometry.PointCloud()
    pcd_all.points = o3d.utility.Vector3dVector(pts)
    pcd_down = pcd_all.voxel_down_sample(voxel_size=0.15)
    pts_down = np.asarray(pcd_down.points)
    if pts_down.shape[0] < 10:
        return np.empty((0, 3), dtype=np.float32), []

    low_pts = pts_down[pts_down[:, 2] < 0.35]
    if low_pts.shape[0] >= 15:
        pcd_low = o3d.geometry.PointCloud()
        pcd_low.points = o3d.utility.Vector3dVector(low_pts)
        plane_model, _ = pcd_low.segment_plane(
            distance_threshold=ground_dist_thresh, ransac_n=3, num_iterations=60
        )
        a, b, c, d = plane_model
        norm = max(1e-6, float(np.sqrt(a * a + b * b + c * c)))
        # Ensure plane normal points roughly upward (road plane), otherwise fall back to z > 0.25.
        if abs(c) / norm > 0.85:
            signed_dist = (pts_down @ np.array([a, b, c]) + d) / norm
            if c < 0:
                signed_dist = -signed_dist
            nonground = pts_down[signed_dist > ground_dist_thresh]
        else:
            nonground = pts_down[pts_down[:, 2] > 0.25]
    else:
        nonground = pts_down[pts_down[:, 2] > 0.25]

    if nonground.shape[0] < cluster_min_points:
        return nonground.astype(np.float32), []

    pcd_ng = o3d.geometry.PointCloud()
    pcd_ng.points = o3d.utility.Vector3dVector(nonground)
    labels = np.array(
        pcd_ng.cluster_dbscan(eps=cluster_eps, min_points=cluster_min_points, print_progress=False)
    )

    boxes: List[LidarBox] = []
    if labels.size > 0 and labels.max() >= 0:
        for cid in range(int(labels.max()) + 1):
            c_pts = nonground[labels == cid]
            if c_pts.shape[0] < cluster_min_points:
                continue
            mins = c_pts.min(axis=0)
            maxs = c_pts.max(axis=0)
            sx, sy, sz = (maxs - mins).tolist()
            # Filter out huge building facades, flat curb slivers, or overhanging tree canopies/signal arms
            if sx > 15.0 or sy > 15.0 or sz < 0.25 or float(mins[2]) > 1.75:
                continue
            cx, cy, cz = ((mins + maxs) * 0.5).tolist()
            boxes.append(LidarBox(cx=cx, cy=cy, cz=cz, sx=sx, sy=sy, sz=sz, num_points=int(c_pts.shape[0])))

    return nonground.astype(np.float32), boxes
