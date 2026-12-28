# vehicle_control

Pure Pursuit steering and PID longitudinal speed/braking control (`Phase 3`).

## Nodes
- `vehicle_control_node`: Subscribes to `/planning/trajectory` (`autonomous_interfaces/Trajectory`) and `/vehicle/odometry` (`nav_msgs/Odometry`), publishes `/vehicle/control` (`ackermann_msgs/AckermannDriveStamped`) at 20 Hz.
- `manual_teleop`: Keyboard WASD/Space test utility for standalone vehicle control verification in CARLA.

## Test
```bash
python3 -m pytest ~/drive-X/src/vehicle_control/test/ -v
```
