"""ROS 2 finite-state machine behavior planner node."""

import math
import time
from typing import List, Optional, Tuple

import carla
import rclpy
from autonomous_interfaces.msg import BehaviorState, TrackedObjectArray, Trajectory
from nav_msgs.msg import Odometry
from rclpy.node import Node

from behavior_planning.fsm import BehaviorFSM, PerceivedObject


class BehaviorPlannerNode(Node):
    def __init__(self) -> None:
        super().__init__("behavior_planner_node")
        self.declare_parameter("cruise_speed_mps", 7.5)
        self.declare_parameter("standstill_gap_m", 4.5)
        self.declare_parameter("time_headway_s", 1.5)
        self.declare_parameter("static_confirm_s", 1.5)
        self.declare_parameter("host", "localhost")
        self.declare_parameter("port", 2000)
        self.declare_parameter("town", "Town05_Opt")
        self.declare_parameter("allow_oncoming_pass", False)

        self._fsm = BehaviorFSM(
            cruise_speed_mps=float(self.get_parameter("cruise_speed_mps").value),
            standstill_gap_m=float(self.get_parameter("standstill_gap_m").value),
            time_headway_s=float(self.get_parameter("time_headway_s").value),
            tl_stop_margin_m=3.5,
            static_confirm_s=float(self.get_parameter("static_confirm_s").value),
        )
        self._odom: Optional[Odometry] = None
        self._objects: List[PerceivedObject] = []
        self._has_traj = False
        self._traj_world_xy: List[Tuple[float, float]] = []
        self._carla_client: Optional[carla.Client] = None
        self._carla_world: Optional[carla.World] = None
        self._carla_map: Optional[carla.Map] = None
        self._carla_map_name: str = ""
        self._cached_tl_swps: List[Tuple[carla.TrafficLight, float, float, float, float]] = []
        self._last_map_try_t: float = 0.0

        self.create_subscription(Odometry, "/vehicle/odometry", self._on_odom, 20)
        self.create_subscription(TrackedObjectArray, "/perception/object_states", self._on_objects, 10)
        self.create_subscription(Trajectory, "/planning/trajectory", self._on_traj, 10)
        self._pub = self.create_publisher(BehaviorState, "/planning/behavior", 10)

        self._dt = 0.05
        self.create_timer(self._dt, self._on_timer)
        self.get_logger().info("behavior_planner_node (10-state FSM) ready.")

    def _on_odom(self, msg: Odometry) -> None:
        self._odom = msg

    def _on_traj(self, msg: Trajectory) -> None:
        self._has_traj = len(msg.points) > 0
        self._traj_world_xy = [
            (float(p.pose.position.x), float(p.pose.position.y))
            for p in msg.points[:35]
        ]

    def _traj_in_base_link(self) -> Optional[List[Tuple[float, float]]]:
        if self._odom is None or len(self._traj_world_xy) < 2:
            return None
        ex = float(self._odom.pose.pose.position.x)
        ey = float(self._odom.pose.pose.position.y)
        q = self._odom.pose.pose.orientation
        yaw = math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))
        cy, sy = math.cos(yaw), math.sin(yaw)
        pts: List[Tuple[float, float]] = []
        for wx, wy in self._traj_world_xy:
            dx, dy = wx - ex, wy - ey
            bx = cy * dx + sy * dy
            by = -sy * dx + cy * dy
            if bx >= -1.5:
                pts.append((bx, by))
        return pts if len(pts) >= 2 else None

    def _on_objects(self, msg: TrackedObjectArray) -> None:
        parsed: List[PerceivedObject] = []
        for o in msg.objects:
            parsed.append(
                PerceivedObject(
                    obj_id=int(o.id),
                    class_name=str(o.class_name),
                    confidence=float(o.confidence),
                    x=float(o.pose.position.x),
                    y=float(o.pose.position.y),
                    z=float(o.pose.position.z),
                    sx=float(o.size.x),
                    sy=float(o.size.y),
                    vx_rel=float(o.velocity.x),
                    vy_rel=float(o.velocity.y),
                    is_stationary=bool(o.is_stationary),
                )
            )
        self._objects = parsed

    def _map_traffic_context(
        self,
    ) -> Tuple[bool, bool, Optional[float], Optional[float], bool, Optional[float], bool]:
        """Return (same_left, same_right, red_stop_d, yellow_stop_d, green_ahead, stop_sign_d, in_or_near_junc)."""
        if self._odom is None:
            return False, False, None, None, False, None, False
        try:
            if self._carla_map is None or self._carla_world is None:
                now_t = time.monotonic()
                if (now_t - self._last_map_try_t) < 2.0:
                    return False, False, None, None, False, None, False
                self._last_map_try_t = now_t
                if self._carla_client is None:
                    self._carla_client = carla.Client(
                        str(self.get_parameter("host").value),
                        int(self.get_parameter("port").value),
                    )
                    self._carla_client.set_timeout(2.0)
                expected_town = str(self.get_parameter("town").value)
                world = self._carla_client.get_world()
                cur_name = world.get_map().name.split("/")[-1]
                if expected_town and cur_name != expected_town:
                    return False, False, None, None, False, None, False
                self._carla_world = world
                self._carla_map = world.get_map()
                self._carla_map_name = cur_name
                self._cached_tl_swps = []
                for tl in world.get_actors().filter("traffic.traffic_light"):
                    for swp in tl.get_stop_waypoints():
                        sf = swp.transform.get_forward_vector()
                        sl = swp.transform.location
                        self._cached_tl_swps.append((tl, float(sl.x), float(sl.y), float(sf.x), float(sf.y)))

            ex = float(self._odom.pose.pose.position.x)
            ey = float(self._odom.pose.pose.position.y)
            q = self._odom.pose.pose.orientation
            ros_yaw = math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))
            carla_yaw = -ros_yaw
            cfwd_x, cfwd_y = math.cos(carla_yaw), math.sin(carla_yaw)

            loc = carla.Location(x=ex, y=-ey, z=float(self._odom.pose.pose.position.z))
            wp = self._carla_map.get_waypoint(loc, project_to_road=True)
            if wp is None:
                return False, False, None, None, False, None, False

            in_or_near_junc = wp.is_junction
            if not in_or_near_junc:
                for probe_d in (4.0, 8.0, 12.0):
                    nxt_p = wp.next(probe_d)
                    if nxt_p and nxt_p[0].is_junction:
                        in_or_near_junc = True
                        break

            same_left = False
            same_right = False
            if not in_or_near_junc:
                solid_types = {carla.LaneMarkingType.SolidSolid}
                lw = wp.get_left_lane()
                rw = wp.get_right_lane()
                l_mark = getattr(wp, "left_lane_marking", None)
                r_mark = getattr(wp, "right_lane_marking", None)
                l_ok = l_mark is None or l_mark.type not in solid_types
                r_ok = r_mark is None or r_mark.type not in solid_types
                same_left = (
                    lw is not None
                    and lw.lane_type == carla.LaneType.Driving
                    and (lw.lane_id * wp.lane_id > 0)
                    and l_ok
                )
                same_right = (
                    rw is not None
                    and rw.lane_type == carla.LaneType.Driving
                    and (rw.lane_id * wp.lane_id > 0)
                    and r_ok
                )

            red_stop_d: Optional[float] = None
            yellow_stop_d: Optional[float] = None
            green_ahead = False
            min_fwd = -3.0 if wp.is_junction else -9.0
            for tl, sx, sy, sfx, sfy in self._cached_tl_swps:
                if not tl.is_alive:
                    self._carla_world = None
                    self._carla_map = None
                    self._cached_tl_swps = []
                    break
                if (sfx * cfwd_x + sfy * cfwd_y) < 0.65:
                    continue
                dx, dy = sx - loc.x, sy - loc.y
                fwd = dx * cfwd_x + dy * cfwd_y
                if fwd < min_fwd or fwd > 45.0:
                    continue
                lat = abs(-dx * cfwd_y + dy * cfwd_x)
                if lat > 4.8:
                    continue
                st = tl.state
                if st == carla.TrafficLightState.Red:
                    stop_d = max(0.0, fwd - 3.5)
                    if red_stop_d is None or stop_d < red_stop_d:
                        red_stop_d = stop_d
                elif st == carla.TrafficLightState.Yellow and not wp.is_junction and fwd >= -2.0:
                    stop_d = max(0.0, fwd - 3.5)
                    if yellow_stop_d is None or stop_d < yellow_stop_d:
                        yellow_stop_d = stop_d
                elif st == carla.TrafficLightState.Green:
                    green_ahead = True

            stop_sign_d: Optional[float] = None
            if not wp.is_junction:
                for lm in wp.get_landmarks(26.0, stop_at_junction=True):
                    if str(lm.type) == "206" or "stop" in str(lm.name).lower():
                        d_s = max(0.0, float(lm.distance) - 3.2)
                        if stop_sign_d is None or d_s < stop_sign_d:
                            stop_sign_d = d_s

            return (
                same_left,
                same_right,
                red_stop_d,
                yellow_stop_d,
                green_ahead,
                stop_sign_d,
                in_or_near_junc,
            )
        except Exception:
            return False, False, None, None, False, None, False

    def _on_timer(self) -> None:
        ego_v = float(self._odom.twist.twist.linear.x) if self._odom is not None else 0.0
        (
            same_left,
            same_right,
            red_stop_d,
            yellow_stop_d,
            green_ahead,
            stop_sign_d,
            in_or_near_junc,
        ) = self._map_traffic_context()
        allow_oncoming = bool(self.get_parameter("allow_oncoming_pass").value)
        dec = self._fsm.step(
            self._dt,
            ego_v,
            has_localization=(self._odom is not None),
            has_trajectory=True,
            objects=self._objects,
            same_dir_left=same_left,
            same_dir_right=same_right,
            allow_oncoming_pass=allow_oncoming,
            path_xy=self._traj_in_base_link(),
            map_red_stop_d=red_stop_d,
            map_yellow_stop_d=yellow_stop_d,
            map_green_ahead=green_ahead,
            map_stop_sign_d=stop_sign_d,
            in_or_near_junction=in_or_near_junc,
        )

        msg = BehaviorState()
        if self._odom is not None:
            msg.header = self._odom.header
        msg.state = dec.state
        msg.state_name = dec.state_name
        msg.target_speed_mps = float(dec.target_speed_mps)
        msg.stop_distance_m = float(dec.stop_distance_m)
        msg.lane_change_direction = int(dec.lane_change_direction)
        msg.reason = dec.reason
        self._pub.publish(msg)
        if abs(ego_v) < 0.5 and dec.target_speed_mps <= 0.1:
            now_log = time.monotonic()
            if (now_log - getattr(self, "_last_hold_log_t", 0.0)) >= 2.0:
                self._last_hold_log_t = now_log
                fwd = [o for o in self._objects if 0.3 <= o.x <= 25.0 and abs(o.y) <= 8.0]
                near_txt = (
                    ",".join(f"{o.class_name}@({o.x:.1f},{o.y:.1f},sx={o.sx:.1f},sy={o.sy:.1f})" for o in sorted(fwd, key=lambda a: a.x)[:2])
                    or "none"
                )
                self.get_logger().info(
                    f"[FSMHold] state={dec.state_name} reason={dec.reason} stop_d={dec.stop_distance_m:.1f}m near=[{near_txt}]"
                )


def main(args=None) -> None:
    rclpy.init(args=args)
    node = BehaviorPlannerNode()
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
