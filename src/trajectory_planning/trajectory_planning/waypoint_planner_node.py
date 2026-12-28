"""CARLA waypoint-based local trajectory planner with behavior constraints & collision check."""

import heapq
import math
import time
from typing import List, Optional, Tuple

import carla
import rclpy
from autonomous_interfaces.msg import BehaviorState, TrackedObjectArray, Trajectory, TrajectoryPoint
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Odometry, Path
from rclpy.node import Node

from carla_interface.transforms import (
    carla_location_to_ros,
    carla_rotation_to_ros_rpy,
    euler_to_quaternion,
)
from trajectory_planning.route_utils import (
    apply_lateral_pass_offset,
    check_trajectory_collision,
    compute_adaptive_pass_profile,
    compute_curvatures,
    compute_speed_profile,
)


def _wp_to_ros(wp: carla.Waypoint) -> Tuple[float, float, float, float]:
    t = wp.transform
    px, py, pz = carla_location_to_ros(t.location.x, t.location.y, t.location.z)
    _, _, yaw = carla_rotation_to_ros_rpy(t.rotation.roll, t.rotation.pitch, t.rotation.yaw)
    return px, py, pz, yaw


def _yaw_from_q(q) -> float:
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))


def _plan_astar_route(
    carla_map: carla.Map,
    start_wp: carla.Waypoint,
    goal_wp: carla.Waypoint,
    step_m: float = 2.0,
    max_expansions: int = 4000,
) -> Optional[List[carla.Waypoint]]:
    gx, gy = goal_wp.transform.location.x, goal_wp.transform.location.y

    def key(wp: carla.Waypoint) -> Tuple[int, int, int]:
        loc = wp.transform.location
        yaw_bin = int(round((wp.transform.rotation.yaw % 360.0) / 30.0)) % 12
        return (int(round(loc.x / 1.5)), int(round(loc.y / 1.5)), yaw_bin)

    def h(wp: carla.Waypoint) -> float:
        loc = wp.transform.location
        return math.hypot(gx - loc.x, gy - loc.y)

    nodes = [start_wp]
    parents = [-1]
    g_costs = [0.0]
    pq = [(h(start_wp), 0)]
    best_g = {key(start_wp): 0.0}

    expansions = 0
    while pq and expansions < max_expansions:
        _, idx = heapq.heappop(pq)
        cur = nodes[idx]
        if h(cur) <= step_m * 1.6:
            path = []
            while idx != -1:
                path.append(nodes[idx])
                idx = parents[idx]
            path.reverse()
            return path
        expansions += 1
        cur_g = g_costs[idx]
        for nxt in cur.next(step_m):
            ng = cur_g + step_m
            k = key(nxt)
            if ng < best_g.get(k, float("inf")):
                best_g[k] = ng
                n_idx = len(nodes)
                nodes.append(nxt)
                parents.append(idx)
                g_costs.append(ng)
                heapq.heappush(pq, (ng + h(nxt), n_idx))
    return None


class WaypointPlannerNode(Node):
    """Generates collision-checked local trajectories honoring /planning/behavior."""

    def __init__(self) -> None:
        super().__init__("waypoint_planner_node")
        self._declare_parameters()

        host = str(self.get_parameter("host").value)
        port = int(self.get_parameter("port").value)
        self._client = carla.Client(host, port)
        self._client.set_timeout(15.0)
        self._map_name = ""
        self._map = None
        self._refresh_map_if_needed()

        self._odom: Optional[Odometry] = None
        self._behavior: Optional[BehaviorState] = None
        self._obstacles_base: List[Tuple[float, float, float, float]] = []
        self._route_wps: List[carla.Waypoint] = []
        self._goal_mode: bool = False
        self._last_lane_switch_t: float = 0.0
        self._temp_offset_active: bool = False

        self.create_subscription(Odometry, "/vehicle/odometry", self._on_odom, 20)
        self.create_subscription(PoseStamped, "/goal_pose", self._on_goal, 10)
        self.create_subscription(BehaviorState, "/planning/behavior", self._on_behavior, 10)
        self.create_subscription(TrackedObjectArray, "/perception/object_states", self._on_objects, 10)

        self._traj_pub = self.create_publisher(Trajectory, "/planning/trajectory", 10)
        self._path_pub = self.create_publisher(Path, "/planning/trajectory_viz", 10)

        rate_hz = float(self.get_parameter("publish_rate_hz").value)
        self._timer = self.create_timer(1.0 / rate_hz, self._on_timer)
        self.get_logger().info(f"waypoint_planner_node ready (map='{self._map_name}').")

    def _refresh_map_if_needed(self) -> bool:
        if self._map is not None:
            return True
        expected_town = str(self.get_parameter("town").value)
        world = self._client.get_world()
        cur_name = world.get_map().name.split("/")[-1]
        if expected_town and cur_name != expected_town:
            return False
        self._map = world.get_map()
        self._map_name = cur_name
        self._route_wps = []
        self._goal_mode = False
        self.get_logger().info(f"Loaded CARLA map '{self._map_name}'.")
        return True

    def _declare_parameters(self) -> None:
        defaults = {
            "host": "localhost",
            "port": 2000,
            "town": "Town05_Opt",
            "publish_rate_hz": 10.0,
            "horizon_m": 75.0,
            "waypoint_spacing_m": 1.5,
            "cruise_speed_mps": 7.5,
            "max_lat_accel_mps2": 2.2,
            "max_accel_mps2": 2.0,
            "max_decel_mps2": 3.0,
            "curvature_window_pts": 2,
        }
        for k, v in defaults.items():
            self.declare_parameter(k, v)

    def _on_odom(self, msg: Odometry) -> None:
        self._odom = msg

    def _on_behavior(self, msg: BehaviorState) -> None:
        self._behavior = msg

    def _on_objects(self, msg: TrackedObjectArray) -> None:
        obs = []
        for o in msg.objects:
            if "traffic_light" in o.class_name or "stop_sign" in o.class_name:
                continue
            ox = float(o.pose.position.x)
            oy = float(o.pose.position.y)
            if ox < 0.8 or ox > 28.0:
                continue
            osx = min(4.8, max(0.4, float(o.size.x)))
            osy = min(2.2, max(0.4, float(o.size.y)))
            # Ignore generic roadside fence, building, wall, and curb clusters outside driving lane
            # Matches BehaviorFSM center_limit (1.35m) so planner cannot deadlock while FSM sees clear_road
            if o.class_name == "obstacle" and (
                float(o.size.x) > 4.8
                or float(o.size.y) > 3.2
                or abs(oy) >= 1.35
            ):
                continue
            obs.append((ox, oy, osx, osy))
        self._obstacles_base = obs

    def _on_goal(self, msg: PoseStamped) -> None:
        if self._odom is None or not self._refresh_map_if_needed():
            return
        ego_loc = carla.Location(
            x=float(self._odom.pose.pose.position.x),
            y=-float(self._odom.pose.pose.position.y),
            z=float(self._odom.pose.pose.position.z),
        )
        goal_loc = carla.Location(x=float(msg.pose.position.x), y=-float(msg.pose.position.y), z=0.5)
        start_wp = self._map.get_waypoint(ego_loc, project_to_road=True)
        goal_wp = self._map.get_waypoint(goal_loc, project_to_road=True)
        if start_wp is None or goal_wp is None:
            return
        spacing = float(self.get_parameter("waypoint_spacing_m").value)
        route = _plan_astar_route(self._map, start_wp, goal_wp, step_m=spacing)
        if route is not None:
            self._route_wps = route
            self._goal_mode = True
            self.get_logger().info(f"Planned A* route to goal ({len(route)} waypoints).")

    def _ensure_rolling_route(self, ego_x: float, ego_y: float) -> None:
        spacing = float(self.get_parameter("waypoint_spacing_m").value)
        horizon_pts = max(10, int(float(self.get_parameter("horizon_m").value) / spacing))

        if not self._route_wps:
            ego_loc = carla.Location(x=ego_x, y=-ego_y, z=0.5)
            wp = self._map.get_waypoint(ego_loc, project_to_road=True)
            if wp is None:
                return
            self._route_wps = [wp]

        best_i = 0
        best_d2 = float("inf")
        for i in range(min(len(self._route_wps), 25)):
            wx, wy, _, _ = _wp_to_ros(self._route_wps[i])
            d2 = (wx - ego_x) ** 2 + (wy - ego_y) ** 2
            if d2 < best_d2:
                best_d2 = d2
                best_i = i
        if best_i > 0:
            self._route_wps = self._route_wps[best_i:]

        if not self._goal_mode:
            while len(self._route_wps) < horizon_pts:
                nxt = self._route_wps[-1].next(spacing)
                if not nxt:
                    break
                self._route_wps.append(nxt[0])

    def _on_timer(self) -> None:
        if self._odom is None or not self._refresh_map_if_needed():
            return

        ego_x = float(self._odom.pose.pose.position.x)
        ego_y = float(self._odom.pose.pose.position.y)
        ego_yaw = _yaw_from_q(self._odom.pose.pose.orientation)
        ego_speed = float(self._odom.twist.twist.linear.x)

        self._ensure_rolling_route(ego_x, ego_y)
        if len(self._route_wps) < 2:
            return

        spacing = float(self.get_parameter("waypoint_spacing_m").value)

        # Reverse recovery trajectory: guide ego backward straight along its current lane behind ego
        if (
            self._behavior is not None
            and self._behavior.state == BehaviorState.STATE_RECOVERY
            and self._behavior.target_speed_mps < -0.1
        ):
            ego_wp = self._map.get_waypoint(carla.Location(x=ego_x, y=-ego_y, z=0.5), project_to_road=True)
            rev_wps: List[carla.Waypoint] = [ego_wp if ego_wp is not None else self._route_wps[0]]
            for _ in range(10):
                prevs = rev_wps[-1].previous(spacing)
                if not prevs:
                    break
                rev_wps.append(prevs[0])
            ros_rev = [_wp_to_ros(wp) for wp in rev_wps]
            stamp = self._odom.header.stamp
            traj = Trajectory()
            traj.header.stamp = stamp
            traj.header.frame_id = "odom"
            traj.is_collision_free = True
            viz = Path()
            viz.header = traj.header
            arc_s = 0.0
            for idx, (px, py, pz, yaw) in enumerate(ros_rev):
                if idx > 0:
                    arc_s += math.hypot(px - ros_rev[idx - 1][0], py - ros_rev[idx - 1][1])
                q = euler_to_quaternion(0.0, 0.0, yaw)
                tp = TrajectoryPoint()
                tp.pose.position.x = px
                tp.pose.position.y = py
                tp.pose.position.z = pz
                tp.pose.orientation = q
                tp.target_speed_mps = float(self._behavior.target_speed_mps)
                tp.curvature = 0.0
                tp.s_m = float(arc_s)
                tp.is_stop = False
                traj.points.append(tp)
                ps = PoseStamped()
                ps.header = traj.header
                ps.pose = tp.pose
                viz.poses.append(ps)
            self._traj_pub.publish(traj)
            self._path_pub.publish(viz)
            return

        horizon_pts = max(10, int(float(self.get_parameter("horizon_m").value) / spacing))
        window = self._route_wps[:horizon_pts]

        ros_pts = [_wp_to_ros(wp) for wp in window]
        pts_xy = [(p[0], p[1]) for p in ros_pts]
        yaws = [p[3] for p in ros_pts]

        # Current signed lateral offset of ego (+left, -right in ROS) from base lane centerline
        cur_lat_offset = max(
            -3.8,
            min(
                3.8,
                -(ego_x - pts_xy[0][0]) * math.sin(yaws[0]) + (ego_y - pts_xy[0][1]) * math.cos(yaws[0]),
            ),
        )

        # Perform real lane switch onto adjacent same-direction lane (idempotent if current lane is already clear)
        now_t = time.monotonic()
        if self._behavior is not None and self._behavior.lane_change_direction in (-1, 1):
            pass_dir = int(self._behavior.lane_change_direction)
            route_blocked = check_trajectory_collision(
                pts_xy,
                ego_x,
                ego_y,
                ego_yaw,
                self._obstacles_base,
                ego_radius_m=0.85,
                check_horizon_m=18.0,
                min_check_s=1.0,
            )
            if not route_blocked and not self._temp_offset_active:
                pass
            else:
                adj_wp = window[0].get_left_lane() if pass_dir == -1 else window[0].get_right_lane()
                same_dir_adj = (
                    not window[0].is_junction
                    and adj_wp is not None
                    and adj_wp.lane_type == carla.LaneType.Driving
                    and (adj_wp.lane_id * window[0].lane_id > 0)
                )
                if same_dir_adj and not self._goal_mode:
                    if (now_t - self._last_lane_switch_t) >= 2.5:
                        min_obs_ahead = min(
                            (o[0] for o in self._obstacles_base if 0.5 <= o[0] <= 20.0 and abs(o[1]) <= 2.2),
                            default=99.0,
                        )
                        if min_obs_ahead >= 10.0:
                            # Plenty of headway ahead: blend gradually over ~5-6 m into the adjacent lane
                            entry_ahead = max(5.5, 3.5 * spacing)
                            start_adj = adj_wp.next(entry_ahead)
                            lead_wps = []
                            cur_lead = window[0]
                            for _ in range(2):
                                nx_l = cur_lead.next(spacing)
                                if not nx_l:
                                    break
                                lead_wps.append(nx_l[0])
                                cur_lead = nx_l[0]
                        else:
                            # Close stopped car ahead: steer immediately into the clear adjacent lane
                            start_adj = adj_wp.next(max(1.8, 1.5 * spacing))
                            lead_wps = []
                        if start_adj:
                            self._route_wps = lead_wps + [start_adj[0]]
                            while len(self._route_wps) < horizon_pts:
                                nxt = self._route_wps[-1].next(spacing)
                                if not nxt:
                                    break
                                self._route_wps.append(nxt[0])
                            window = self._route_wps[:horizon_pts]
                            ros_pts = [_wp_to_ros(wp) for wp in window]
                            pts_xy = [(p[0], p[1]) for p in ros_pts]
                            yaws = [p[3] for p in ros_pts]
                            self._last_lane_switch_t = now_t
                            self._temp_offset_active = False
                elif same_dir_adj and route_blocked:
                    lane_w = float(adj_wp.lane_width) if (adj_wp is not None and adj_wp.lane_width > 2.0) else 3.5
                    target_offset = lane_w if pass_dir == -1 else -lane_w
                    return_to_lane = self._behavior.state == BehaviorState.STATE_OBSTACLE_AVOIDANCE
                    p_start, p_peak, p_hold_end, p_end = compute_adaptive_pass_profile(
                        self._obstacles_base, cur_lat_offset, lane_width_m=lane_w, pass_dir=pass_dir
                    )
                    pts_xy = apply_lateral_pass_offset(
                        pts_xy,
                        yaws,
                        lane_width_m=target_offset,
                        pass_start_m=p_start,
                        pass_peak_m=p_peak,
                        pass_end_m=p_end,
                        return_to_lane=return_to_lane,
                        pass_hold_end_m=p_hold_end,
                        start_offset_m=cur_lat_offset,
                    )
                    self._temp_offset_active = True
        elif self._temp_offset_active and abs(cur_lat_offset) > 0.35:
            # Smoothly merge back after a temporary lateral-offset pass
            pts_xy = apply_lateral_pass_offset(
                pts_xy,
                yaws,
                lane_width_m=cur_lat_offset,
                pass_start_m=0.0,
                pass_peak_m=0.0,
                pass_end_m=12.0,
                return_to_lane=True,
                pass_hold_end_m=0.0,
                start_offset_m=cur_lat_offset,
            )
        else:
            self._temp_offset_active = False

        curvatures = compute_curvatures(
            pts_xy, window_pts=int(self.get_parameter("curvature_window_pts").value)
        )

        cruise = float(self.get_parameter("cruise_speed_mps").value)
        stop_indices: List[int] = []
        if self._goal_mode and len(self._route_wps) <= horizon_pts:
            stop_indices.append(len(ros_pts) - 1)

        if self._behavior is not None:
            cruise = min(cruise, max(0.0, float(self._behavior.target_speed_mps)))
            if self._behavior.stop_distance_m >= 0.0:
                stop_idx = max(0, min(len(pts_xy) - 1, int(round(self._behavior.stop_distance_m / spacing))))
                stop_indices.append(stop_idx)

        # Independent trajectory collision check against fused obstacles (short imminent horizon)
        passing_now = self._behavior is not None and self._behavior.lane_change_direction != 0
        chk_radius = 0.65 if passing_now else 0.45
        chk_horizon = 6.5 if passing_now else 8.5
        chk_min_s = 1.4 if passing_now else 1.8
        collision = check_trajectory_collision(
            pts_xy,
            ego_x,
            ego_y,
            ego_yaw,
            self._obstacles_base,
            ego_radius_m=chk_radius,
            check_horizon_m=chk_horizon,
            min_check_s=chk_min_s,
        )

        _, speeds = compute_speed_profile(
            pts_xy,
            curvatures,
            stop_indices,
            start_speed_mps=ego_speed,
            cruise_speed_mps=cruise,
            max_lat_accel_mps2=float(self.get_parameter("max_lat_accel_mps2").value),
            max_accel_mps2=float(self.get_parameter("max_accel_mps2").value),
            max_decel_mps2=float(self.get_parameter("max_decel_mps2").value),
        )

        stamp = self._odom.header.stamp
        traj = Trajectory()
        traj.header.stamp = stamp
        traj.header.frame_id = "odom"
        # Only flag collision_free=False if obstacle blocks non-passing path without an active stop
        traj.is_collision_free = passing_now or not (collision and not stop_indices)
        if abs(ego_speed) < 0.5 and (not traj.is_collision_free or (stop_indices and min(stop_indices) <= 2)):
            now_log = time.monotonic()
            if (now_log - getattr(self, "_last_stop_log_t", 0.0)) >= 2.0:
                self._last_stop_log_t = now_log
                beh = self._behavior.reason if self._behavior is not None else "no_behavior"
                near_obs = ",".join(
                    f"({o[0]:.1f},{o[1]:.1f},{o[2]:.1f}x{o[3]:.1f})"
                    for o in sorted(self._obstacles_base, key=lambda x: x[0])[:2]
                )
                self.get_logger().info(
                    f"[PlannerHold] collision={collision} stop_idx={stop_indices[:2]} beh={beh} obs=[{near_obs}]"
                )

        viz = Path()
        viz.header = traj.header

        arc_s = 0.0
        for idx, (px, py) in enumerate(pts_xy):
            if idx > 0:
                arc_s += math.hypot(px - pts_xy[idx - 1][0], py - pts_xy[idx - 1][1])
            q = euler_to_quaternion(0.0, 0.0, yaws[idx])

            tp = TrajectoryPoint()
            tp.pose.position.x = px
            tp.pose.position.y = py
            tp.pose.position.z = ros_pts[idx][2]
            tp.pose.orientation = q
            tp.target_speed_mps = float(speeds[idx])
            tp.curvature = float(curvatures[idx])
            tp.s_m = float(arc_s)
            tp.is_stop = idx in stop_indices
            traj.points.append(tp)

            ps = PoseStamped()
            ps.header = traj.header
            ps.pose = tp.pose
            viz.poses.append(ps)

        self._traj_pub.publish(traj)
        self._path_pub.publish(viz)


def main(args=None) -> None:
    rclpy.init(args=args)
    node = WaypointPlannerNode()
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
