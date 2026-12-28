import numpy as np
from sensor_processing.lidar_pipeline import process_lidar_points


def test_lidar_removes_ground_and_clusters_car():
    rng = np.random.default_rng(42)
    # Ground plane at z = -2.1 in lidar_link (z=0 in base_link)
    gx = rng.uniform(2.0, 40.0, size=1500)
    gy = rng.uniform(-10.0, 10.0, size=1500)
    gz = np.full(1500, -2.1) + rng.normal(0.0, 0.02, size=1500)
    ground = np.column_stack([gx, gy, gz])

    # Simulated car box at x in [14, 18], y in [-1, 1], z in [0.1, 1.6] base_link (i.e. -2.0 to -0.5 lidar_link)
    cx = rng.uniform(14.0, 18.0, size=120)
    cy = rng.uniform(-1.0, 1.0, size=120)
    cz = rng.uniform(-2.0, -0.5, size=120)
    car = np.column_stack([cx, cy, cz])

    pts = np.vstack([ground, car]).astype(np.float32)
    nonground, boxes = process_lidar_points(pts, lidar_height_m=2.1)
    assert nonground.shape[0] > 20
    assert len(boxes) == 1
    assert 13.5 < boxes[0].cx < 18.5
    assert abs(boxes[0].cy) < 1.0


def test_lidar_ignores_overhanging_tree_canopy():
    rng = np.random.default_rng(7)
    gx = rng.uniform(2.0, 30.0, size=1200)
    gy = rng.uniform(-8.0, 8.0, size=1200)
    gz = np.full(1200, -2.1) + rng.normal(0.0, 0.02, size=1200)
    ground = np.column_stack([gx, gy, gz])

    # Overhanging tree canopy at z = 2.2..2.8 m in base_link (+0.1..+0.7 in lidar_link)
    tx = rng.uniform(5.0, 8.0, size=80)
    ty = rng.uniform(-2.0, 0.5, size=80)
    tz = rng.uniform(0.1, 0.7, size=80)
    canopy = np.column_stack([tx, ty, tz])

    pts = np.vstack([ground, canopy]).astype(np.float32)
    _, boxes = process_lidar_points(pts, lidar_height_m=2.1)
    assert len(boxes) == 0


def test_lidar_detects_exact_side_and_rear_vehicles():
    rng = np.random.default_rng(9)
    gx = rng.uniform(-25.0, 20.0, size=1800)
    gy = rng.uniform(-10.0, 10.0, size=1800)
    gz = np.full(1800, -2.1) + rng.normal(0.0, 0.02, size=1800)
    ground = np.column_stack([gx, gy, gz])

    # Exact side car at x in [-2, +2], y in [+2.6, +4.4]
    side = np.column_stack([
        rng.uniform(-2.0, 2.0, size=120),
        rng.uniform(2.6, 4.4, size=120),
        rng.uniform(-2.0, -0.5, size=120),
    ])
    # Far rear car at x in [-20, -16], y in [-1.0, +1.0]
    rear = np.column_stack([
        rng.uniform(-20.0, -16.0, size=120),
        rng.uniform(-1.0, 1.0, size=120),
        rng.uniform(-2.0, -0.5, size=120),
    ])
    pts = np.vstack([ground, side, rear]).astype(np.float32)
    _, boxes = process_lidar_points(pts, lidar_height_m=2.1)
    assert len(boxes) == 2
    assert any(abs(b.cx) < 2.2 and 2.5 < b.cy < 4.6 for b in boxes)
    assert any(-20.5 < b.cx < -15.5 and abs(b.cy) < 1.2 for b in boxes)
