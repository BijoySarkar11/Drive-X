# trajectory_planning

CARLA map waypoint route planner + curvature-aware kinematic speed profiler (`Phase 3` baseline).

## Nodes
- `waypoint_planner_node`: Publishes rolling Town01 trajectories on `/planning/trajectory` (`autonomous_interfaces/Trajectory`) and `/planning/trajectory_viz` (`nav_msgs/Path`). Supports RViz2 `2D Goal Pose` (`/goal_pose`) via A* over CARLA road waypoints.

## Run (Phase 3 Closed-Loop Waypoint Following)
```bash
ros2 launch trajectory_planning phase3_autonomy.launch.py
```

## Test
```bash
python3 -m pytest ~/drive-X/src/trajectory_planning/test/ -v
```
