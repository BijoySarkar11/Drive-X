# carla_interface

Synchronous CARLA 0.9.16 interface node built directly against the `carla==0.9.16` Python API for ROS 2 Jazzy.

## Responsibilities
1. Connects to CARLA in synchronous mode (`fixed_delta_seconds: 0.05`, 20 Hz).
2. Spawns the ego vehicle (`vehicle.tesla.model3`) and virtual sensors:
   - RGB Camera (`640x480`, 90° FOV) -> `/camera/rgb/image`, `/camera/rgb/camera_info`
   - Depth Camera (colocated, `32FC1` meters) -> `/camera/depth/image`, `/camera/depth/camera_info`
   - 32-channel Ray-Cast LiDAR -> `/lidar/points` (`sensor_msgs/PointCloud2`)
   - GNSS -> `/gnss/fix` (`sensor_msgs/NavSatFix`)
   - IMU -> `/imu/data` (`sensor_msgs/Imu`)
3. Converts CARLA left-handed coordinates (`+X` forward, `+Y` right, `+Z` up) to ROS REP-103 (`+X` forward, `+Y` left, `+Z` up) and REP-105 optical camera frames (`+Z` forward, `+X` right, `+Y` down).
4. Broadcasts TF2 (`map -> odom -> base_link -> sensors`) and `/vehicle/odometry`.
5. Applies Ackermann commands from `/vehicle/control`.
6. Publishes simulator ground-truth actors strictly on `/eval/ground_truth_actors` (for Phase 9 evaluation only; never subscribed to by autonomy nodes).

## Run
```bash
# Terminal 1: CARLA (set CARLA_ROOT to your CARLA 0.9.16 directory if not in ~/)
export CARLA_ROOT="${CARLA_ROOT:-$HOME/CARLA_0.9.16}"
"$CARLA_ROOT/CarlaUE4.sh" -RenderOffScreen -quality-level=Low -nosound

# Terminal 2: carla_interface + RViz2
source /opt/ros/jazzy/setup.bash
source ~/Drive-X/install/setup.bash
ros2 launch carla_interface carla_interface.launch.py
```

## Test
```bash
python3 -m pytest ~/Drive-X/src/carla_interface/test/
```
