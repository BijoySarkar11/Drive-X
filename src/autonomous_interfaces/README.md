# autonomous_interfaces

Custom ROS 2 message definitions used only where standard ROS 2 messages (`sensor_msgs`, `vision_msgs`, `nav_msgs`, `ackermann_msgs`) are insufficient.

## Messages
- `TrackedObject.msg` / `TrackedObjectArray.msg` — fused 3D tracked obstacles with ID, class, distance, and relative velocity
- `LaneState.msg` — polynomial lane boundaries, lateral displacement, curvature, and confidence
- `BehaviorState.msg` — finite-state machine output, speed limit, stop constraint, and lane-change request
- `TrajectoryPoint.msg` / `Trajectory.msg` — collision-checked trajectory with per-point target speed and curvature
- `SafetyStatus.msg` — independent safety supervisor collision risk and emergency brake status
