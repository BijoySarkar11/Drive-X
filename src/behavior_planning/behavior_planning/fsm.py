"""Finite-state machine behavior planner for urban autonomous driving."""

import math
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple


STATE_INITIALIZING = 0
STATE_LANE_FOLLOWING = 1
STATE_VEHICLE_FOLLOWING = 2
STATE_APPROACHING_INTERSECTION = 3
STATE_STOPPING_FOR_RED_LIGHT = 4
STATE_PEDESTRIAN_YIELDING = 5
STATE_OBSTACLE_AVOIDANCE = 6
STATE_LANE_CHANGING = 7
STATE_EMERGENCY_BRAKING = 8
STATE_RECOVERY = 9

STATE_NAMES = {
    STATE_INITIALIZING: "INITIALIZING",
    STATE_LANE_FOLLOWING: "LANE_FOLLOWING",
    STATE_VEHICLE_FOLLOWING: "VEHICLE_FOLLOWING",
    STATE_APPROACHING_INTERSECTION: "APPROACHING_INTERSECTION",
    STATE_STOPPING_FOR_RED_LIGHT: "STOPPING_FOR_RED_LIGHT",
    STATE_PEDESTRIAN_YIELDING: "PEDESTRIAN_YIELDING",
    STATE_OBSTACLE_AVOIDANCE: "OBSTACLE_AVOIDANCE",
    STATE_LANE_CHANGING: "LANE_CHANGING",
    STATE_EMERGENCY_BRAKING: "EMERGENCY_BRAKING",
    STATE_RECOVERY: "RECOVERY",
}


@dataclass
class PerceivedObject:
    obj_id: int
    class_name: str
    confidence: float
    x: float
    y: float
    z: float
    sx: float
    sy: float
    vx_rel: float
    vy_rel: float
    is_stationary: bool


@dataclass
class BehaviorDecision:
    state: int
    state_name: str
    target_speed_mps: float
    stop_distance_m: float
    lane_change_direction: int
    reason: str


class BehaviorFSM:
    """Deterministic FSM selecting lateral & longitudinal behavior from perception."""

    def __init__(
        self,
        cruise_speed_mps: float = 7.5,
        lane_half_width_m: float = 1.65,
        standstill_gap_m: float = 4.0,
        time_headway_s: float = 1.5,
        tl_stop_margin_m: float = 3.0,
        static_confirm_s: float = 3.0,
        emergency_ttc_s: float = 1.3,
    ) -> None:
        self.cruise_speed_mps = cruise_speed_mps
        self.lane_half_width_m = lane_half_width_m
        self.standstill_gap_m = standstill_gap_m
        self.time_headway_s = time_headway_s
        self.tl_stop_margin_m = tl_stop_margin_m
        self.static_confirm_s = static_confirm_s
        self.emergency_ttc_s = emergency_ttc_s

        self._static_timer_s = 0.0
        self._avoiding_timer_s = 0.0
        self._avoiding_dir = 0
        self._stuck_timer_s = 0.0
        self._reverse_timer_s = 0.0
        self._post_reverse_cooldown_s = 0.0
        self._red_light_hits = 0
        self._stop_sign_hold_s = 0.0
        self._stop_sign_cooldown_s = 0.0
        self._recovery_timer_s = 0.0
        self._last_state = STATE_INITIALIZING

    @staticmethod
    def _path_distance_and_signed_lat(
        x: float,
        y: float,
        path_xy: Optional[Sequence[Tuple[float, float]]],
    ) -> Tuple[float, float]:
        """Return (unsigned_perp_dist_m, signed_lat_m +left/-right) of (x, y) to path polyline."""
        if not path_xy or len(path_xy) < 2:
            return abs(y), y
        best_d2 = float("inf")
        best_signed = y
        for i in range(len(path_xy) - 1):
            x0, y0 = path_xy[i]
            x1, y1 = path_xy[i + 1]
            dx, dy = x1 - x0, y1 - y0
            seg_len2 = dx * dx + dy * dy
            if seg_len2 < 1e-8:
                continue
            t = max(0.0, min(1.0, ((x - x0) * dx + (y - y0) * dy) / seg_len2))
            px, py = x0 + t * dx, y0 + t * dy
            d2 = (x - px) ** 2 + (y - py) ** 2
            if d2 < best_d2:
                best_d2 = d2
                seg_len = math.sqrt(seg_len2)
                best_signed = (-dy * (x - x0) + dx * (y - y0)) / seg_len
        if best_d2 == float("inf"):
            return abs(y), y
        return math.sqrt(best_d2), best_signed

    @staticmethod
    def _is_roadside_fence(o: PerceivedObject, lat: float) -> bool:
        """Return True for unmatched LiDAR roadside fence, building, hedge, or curb clusters."""
        if o.class_name != "obstacle":
            return False
        if o.sx > 4.8 or o.sy > 3.2:
            return True
        if (abs(lat) >= 1.55 and o.sy <= 1.40) or abs(lat) >= 2.15:
            return True
        if abs(lat) >= 3.5 and max(o.sx, o.sy) >= 2.2:
            return True
        return False

    def _is_left_lane_clear(
        self,
        objects: List[PerceivedObject],
        path_xy: Optional[Sequence[Tuple[float, float]]] = None,
    ) -> bool:
        for o in objects:
            if "traffic_light" in o.class_name or "stop_sign" in o.class_name:
                continue
            _, lat = self._path_distance_and_signed_lat(o.x, o.y, path_xy)
            if self._is_roadside_fence(o, lat):
                continue
            # Left lane in road frame is lat in [1.5, 5.2] (guard side blind spot & fast rear approachers)
            if 1.5 <= lat <= 5.2:
                max_x = 55.0 if o.vx_rel < -1.5 else 34.0
                min_x = -16.0 if o.vx_rel > 1.5 else -12.0
                if min_x <= o.x <= max_x:
                    return False
        return True

    def _is_right_lane_clear(
        self,
        objects: List[PerceivedObject],
        path_xy: Optional[Sequence[Tuple[float, float]]] = None,
    ) -> bool:
        for o in objects:
            if "traffic_light" in o.class_name or "stop_sign" in o.class_name:
                continue
            _, lat = self._path_distance_and_signed_lat(o.x, o.y, path_xy)
            if self._is_roadside_fence(o, lat):
                continue
            # Right lane in road frame is lat in [-5.2, -1.5]
            if -5.2 <= lat <= -1.5:
                max_x = 45.0 if o.vx_rel < -1.5 else 34.0
                min_x = -16.0 if o.vx_rel > 1.5 else -12.0
                if min_x <= o.x <= max_x:
                    return False
        return True

    def _choose_pass_direction(
        self,
        objects: List[PerceivedObject],
        same_dir_left: bool,
        same_dir_right: bool,
        allow_oncoming_pass: bool,
        path_xy: Optional[Sequence[Tuple[float, float]]] = None,
    ) -> int:
        if same_dir_left and self._is_left_lane_clear(objects, path_xy):
            return -1
        if same_dir_right and self._is_right_lane_clear(objects, path_xy):
            return 1
        if allow_oncoming_pass and self._is_left_lane_clear(objects, path_xy):
            return -1
        return 0

    def _has_passing_obstacle(self, objects: List[PerceivedObject], pass_dir: int) -> bool:
        for o in objects:
            if "pedestrian" in o.class_name or "traffic_light" in o.class_name or "stop_sign" in o.class_name:
                continue
            if pass_dir == -1 and -3.5 <= o.x <= 8.0 and -4.5 <= o.y <= 1.2:
                return True
            if pass_dir == 1 and -3.5 <= o.x <= 8.0 and -1.2 <= o.y <= 4.5:
                return True
        return False

    def _has_right_passing_obstacle(self, objects: List[PerceivedObject]) -> bool:
        for o in objects:
            if "pedestrian" in o.class_name or "traffic_light" in o.class_name or "stop_sign" in o.class_name:
                continue
            if -3.5 <= o.x <= 8.0 and -4.5 <= o.y <= 1.2:
                return True
        return False

    def _has_rear_obstacle(self, objects: List[PerceivedObject], max_dist_m: float = 4.5) -> bool:
        for o in objects:
            if "traffic_light" in o.class_name or "stop_sign" in o.class_name:
                continue
            if -max_dist_m <= o.x <= -0.3 and abs(o.y) <= 1.6:
                return True
        return False

    def step(
        self,
        dt: float,
        ego_speed_mps: float,
        has_localization: bool,
        has_trajectory: bool,
        objects: List[PerceivedObject],
        same_dir_left: bool = True,
        same_dir_right: bool = False,
        allow_oncoming_pass: bool = False,
        path_xy: Optional[Sequence[Tuple[float, float]]] = None,
        map_red_stop_d: Optional[float] = None,
        map_yellow_stop_d: Optional[float] = None,
        map_green_ahead: bool = False,
        map_stop_sign_d: Optional[float] = None,
        in_or_near_junction: bool = False,
    ) -> BehaviorDecision:
        if not has_localization or not has_trajectory:
            self._last_state = STATE_INITIALIZING
            return BehaviorDecision(
                STATE_INITIALIZING, STATE_NAMES[STATE_INITIALIZING], 0.0, 0.0, 0, "waiting_for_inputs"
            )

        # 1. Check pedestrians intersecting forward corridor (now or within 3.0s predicted path)
        vehicle_objs = [
            v for v in objects
            if any(k in v.class_name for k in ("car", "truck", "bus"))
        ]
        nearest_ped: Optional[PerceivedObject] = None
        for o in objects:
            if "pedestrian" not in o.class_name:
                continue
            if not (0.3 <= o.x <= 35.0):
                continue
            # Ignore a seated driver visible inside a tracked vehicle's cabin center
            if any(
                abs(o.x - v.x) <= 0.45 * max(3.6, v.sx)
                and abs(o.y - v.y) <= 0.45 * max(1.7, v.sy)
                for v in vehicle_objs
            ):
                continue
            # Check current or predicted lateral overlap relative to path curve;
            # once past ego lane and walking away, resume immediately.
            d_ped, lat_ped = self._path_distance_and_signed_lat(o.x, o.y, path_xy)
            moving_away = abs(o.vy_rel) >= 0.25 and (lat_ped * o.vy_rel > 0.0)
            if d_ped > (self.lane_half_width_m + 0.75) and moving_away:
                continue
            intersects = d_ped <= (self.lane_half_width_m + (1.20 if o.x <= 26.0 else 0.90))
            if not intersects:
                for t_pred in (0.5, 1.0, 1.5, 2.0, 2.5, 3.0):
                    y_pred = o.y + o.vy_rel * t_pred
                    x_pred = o.x + o.vx_rel * t_pred
                    d_pred, _ = self._path_distance_and_signed_lat(x_pred, y_pred, path_xy)
                    if 0.0 <= x_pred <= 30.0 and d_pred <= (self.lane_half_width_m + 0.65):
                        intersects = True
                        break
            if intersects and (nearest_ped is None or o.x < nearest_ped.x):
                nearest_ped = o

        # 2. Check vehicles/obstacles intersecting planned curved path corridor (incl. crossing NPCs)
        nearest_obs: Optional[PerceivedObject] = None
        for o in objects:
            if "pedestrian" in o.class_name or "traffic_light" in o.class_name or "stop_sign" in o.class_name:
                continue
            if o.x < 0.5 or o.x > 45.0:
                continue
            d_path, lat = self._path_distance_and_signed_lat(o.x, o.y, path_xy)
            if self._is_roadside_fence(o, lat):
                continue
            max_sy = 4.6 if (o.class_name != "obstacle" and abs(o.vy_rel) >= 0.8) else 2.4
            eff_sy = min(max_sy, max(0.4, o.sy))
            inner_edge_y = d_path - 0.5 * eff_sy
            lane_tol = 0.85 if o.class_name == "obstacle" else 1.15
            center_limit = 1.35 if o.class_name == "obstacle" else 99.0
            in_corridor = inner_edge_y <= lane_tol and d_path <= center_limit
            if (
                not in_corridor
                and o.class_name != "obstacle"
                and abs(o.vy_rel) >= 1.5
                and o.x <= 28.0
                and not (lat * o.vy_rel > 0.0)
            ):
                for tp in (0.5, 1.0):
                    d_fut, _ = self._path_distance_and_signed_lat(o.x + o.vx_rel * tp, o.y + o.vy_rel * tp, path_xy)
                    if (d_fut - 0.5 * eff_sy) <= 1.15:
                        in_corridor = True
                        break
            if in_corridor:
                if nearest_obs is None or o.x < nearest_obs.x:
                    nearest_obs = o

        # 3. Check traffic lights applicable to forward corridor (camera + OpenDRIVE stop line)
        tl_red: Optional[PerceivedObject] = None
        tl_green_or_yellow: Optional[PerceivedObject] = None
        for o in objects:
            if "traffic_light" not in o.class_name:
                continue
            d_tl, _ = self._path_distance_and_signed_lat(o.x, o.y, path_xy)
            eff_tl_lat = min(d_tl, abs(o.y))
            if not (4.0 <= o.x <= 48.0) or eff_tl_lat > 6.2 or o.z < 1.5:
                continue
            if o.class_name.endswith("_red") and not map_green_ahead:
                if tl_red is None or o.x < tl_red.x:
                    tl_red = o
            elif o.class_name.endswith("_yellow") and not map_green_ahead:
                stop_dist = max(0.0, o.x - self.tl_stop_margin_m)
                comfortable_stop = (ego_speed_mps ** 2) / (2.0 * 3.0)
                if stop_dist >= comfortable_stop * 0.85:
                    if tl_red is None or o.x < tl_red.x:
                        tl_red = o
                else:
                    tl_green_or_yellow = o
            elif o.class_name.endswith("_green"):
                tl_green_or_yellow = o

        if tl_red is not None or map_red_stop_d is not None:
            self._red_light_hits = min(5, self._red_light_hits + 1)
        elif map_yellow_stop_d is not None:
            comfortable_stop = (ego_speed_mps ** 2) / (2.0 * 3.0)
            if map_yellow_stop_d >= comfortable_stop * 0.45 or abs(ego_speed_mps) < 2.0:
                self._red_light_hits = min(5, self._red_light_hits + 1)
            else:
                self._red_light_hits = max(0, self._red_light_hits - 1)
        else:
            self._red_light_hits = max(0, self._red_light_hits - 1)

        if self._post_reverse_cooldown_s > 0.0:
            self._post_reverse_cooldown_s = max(0.0, self._post_reverse_cooldown_s - dt)
        if self._stop_sign_cooldown_s > 0.0:
            self._stop_sign_cooldown_s = max(0.0, self._stop_sign_cooldown_s - dt)

        # 3a. Check stop signs in forward corridor (full stop ~2s once per encounter)
        nearest_stop_sign: Optional[PerceivedObject] = None
        if self._stop_sign_cooldown_s <= 0.0:
            for o in objects:
                if "stop_sign" not in o.class_name:
                    continue
                d_sign, _ = self._path_distance_and_signed_lat(o.x, o.y, path_xy)
                if 3.5 <= o.x <= 24.0 and d_sign <= 4.5:
                    if nearest_stop_sign is None or o.x < nearest_stop_sign.x:
                        nearest_stop_sign = o

        # Compute effective longitudinal gap (account for curved lateral offset so far objects don't subtract 0.5*sx onto ego)
        if nearest_obs is None:
            obs_gap = float("inf")
        elif abs(nearest_obs.y) > 1.8:
            eff_x = math.hypot(nearest_obs.x, nearest_obs.y)
            obs_gap = max(0.0, eff_x - 2.3 - 0.5 * min(nearest_obs.sx, 4.5))
        else:
            obs_gap = max(0.0, nearest_obs.x - 2.3 - 0.5 * min(nearest_obs.sx, 5.0))

        # 3b. Active reverse recovery maneuver (back up until >=3.6m clearance behind close obstacle or road clear)
        if self._reverse_timer_s > 0.0:
            if nearest_obs is None or self._has_rear_obstacle(objects, max_dist_m=4.0) or obs_gap >= 3.6:
                self._reverse_timer_s = 0.0
                self._post_reverse_cooldown_s = 0.0 if nearest_obs is None else 0.5
                if nearest_obs is not None:
                    self._static_timer_s = self.static_confirm_s
            else:
                self._reverse_timer_s = max(0.0, self._reverse_timer_s - dt)
                if self._reverse_timer_s <= 0.0:
                    self._post_reverse_cooldown_s = 1.0
                    self._static_timer_s = self.static_confirm_s
                self._last_state = STATE_RECOVERY
                return BehaviorDecision(
                    STATE_RECOVERY,
                    STATE_NAMES[STATE_RECOVERY],
                    -2.0,
                    -1.0,
                    0,
                    "reverse_back_to_lane",
                )

        # 3c. Detect nose-to-nose / boxed-in deadlock (only reverse if too tight to pull out or pass blocked)
        pinned_close = (
            abs(ego_speed_mps) < 0.35
            and tl_red is None
            and nearest_ped is None
            and nearest_obs is not None
            and self._post_reverse_cooldown_s <= 0.0
            and (
                obs_gap < 1.4
                or (obs_gap < 3.0 and self._avoiding_dir == 0)
                or (
                    obs_gap < 4.5
                    and self._last_state in (STATE_EMERGENCY_BRAKING, STATE_RECOVERY)
                )
            )
        )
        if pinned_close:
            self._stuck_timer_s += dt
            if self._stuck_timer_s >= 2.8 and not self._has_rear_obstacle(objects, max_dist_m=4.5):
                self._stuck_timer_s = 0.0
                self._avoiding_timer_s = 0.0
                self._recovery_timer_s = 0.0
                self._reverse_timer_s = 2.0
                self._last_state = STATE_RECOVERY
                return BehaviorDecision(
                    STATE_RECOVERY,
                    STATE_NAMES[STATE_RECOVERY],
                    -2.0,
                    -1.0,
                    0,
                    "reverse_back_to_lane",
                )
        elif abs(ego_speed_mps) >= 0.8 or nearest_obs is None:
            self._stuck_timer_s = 0.0
        else:
            self._stuck_timer_s = max(0.0, self._stuck_timer_s - 0.5 * dt)

        # 4. Emergency braking check (high closing speed / critical range)
        for hazard in [h for h in (nearest_ped, nearest_obs) if h is not None]:
            if (
                "pedestrian" not in hazard.class_name
                and self._avoiding_dir != 0
                and ego_speed_mps <= 3.5
                and (abs(hazard.y) >= 1.15 or obs_gap >= 1.8)
            ):
                continue
            gap = max(0.0, hazard.x - 2.3 - 0.5 * hazard.sx)
            closing = max(0.0, -hazard.vx_rel)
            ttc = gap / closing if closing > 0.5 else float("inf")
            if (gap < 2.2 and ego_speed_mps > 1.0) or (ttc < self.emergency_ttc_s and gap < 10.0):
                self._last_state = STATE_EMERGENCY_BRAKING
                self._recovery_timer_s = 0.8
                return BehaviorDecision(
                    STATE_EMERGENCY_BRAKING,
                    STATE_NAMES[STATE_EMERGENCY_BRAKING],
                    0.0,
                    0.0,
                    0,
                    f"imminent_{hazard.class_name}_gap_{gap:.1f}m_ttc_{ttc:.1f}s",
                )

        if self._last_state == STATE_EMERGENCY_BRAKING and self._recovery_timer_s > 0.0:
            self._recovery_timer_s -= dt
            self._last_state = STATE_RECOVERY
            return BehaviorDecision(
                STATE_RECOVERY, STATE_NAMES[STATE_RECOVERY], 0.0, 0.0, 0, "post_emergency_hold"
            )

        # 5. Pedestrian yielding
        if nearest_ped is not None:
            stop_d = max(0.0, nearest_ped.x - 8.0)
            ped_approach_v = min(self.cruise_speed_mps, 3.2, math.sqrt(2.0 * 1.6 * stop_d))
            self._last_state = STATE_PEDESTRIAN_YIELDING
            return BehaviorDecision(
                STATE_PEDESTRIAN_YIELDING,
                STATE_NAMES[STATE_PEDESTRIAN_YIELDING],
                0.0 if stop_d < 2.0 else ped_approach_v,
                stop_d,
                0,
                f"pedestrian_at_{nearest_ped.x:.1f}m",
            )

        # 6. Red / stopping-yellow traffic light handling (prefer exact OpenDRIVE stop line when available)
        active_red_stop_d: Optional[float] = None
        red_label = ""
        if map_red_stop_d is not None:
            active_red_stop_d = max(0.0, float(map_red_stop_d))
            red_label = f"red_light_line_{active_red_stop_d:.1f}m"
        elif map_yellow_stop_d is not None:
            comfortable_stop = (ego_speed_mps ** 2) / (2.0 * 3.0)
            if map_yellow_stop_d >= comfortable_stop * 0.45 or abs(ego_speed_mps) < 2.0:
                active_red_stop_d = max(0.0, float(map_yellow_stop_d))
                red_label = f"yellow_light_line_{active_red_stop_d:.1f}m"
        elif tl_red is not None and (
            self._red_light_hits >= 2 or (ego_speed_mps > 2.0 and tl_red.x <= 24.0)
        ):
            active_red_stop_d = max(0.0, tl_red.x - self.tl_stop_margin_m)
            red_label = f"red_light_at_{tl_red.x:.1f}m"

        if active_red_stop_d is not None:
            stop_d = active_red_stop_d
            # If an obstacle is even closer than the stop line, stop behind the obstacle
            if nearest_obs is not None:
                obs_stop = max(0.0, nearest_obs.x - 2.3 - 0.5 * nearest_obs.sx - self.standstill_gap_m)
                stop_d = min(stop_d, obs_stop)
            approach_v = min(self.cruise_speed_mps, max(1.8, math.sqrt(2.0 * 2.2 * stop_d)))
            self._avoiding_timer_s = 0.0
            self._avoiding_dir = 0
            self._last_state = STATE_STOPPING_FOR_RED_LIGHT
            return BehaviorDecision(
                STATE_STOPPING_FOR_RED_LIGHT,
                STATE_NAMES[STATE_STOPPING_FOR_RED_LIGHT],
                0.0 if stop_d < 2.0 else approach_v,
                stop_d,
                0,
                red_label,
            )

        # 6b. Stop sign handling (camera or OpenDRIVE landmark: approach, full 2.0s pause, then cooldown)
        stop_sign_d: Optional[float] = None
        stop_sign_label = ""
        if self._stop_sign_cooldown_s <= 0.0:
            if map_stop_sign_d is not None and 0.0 <= map_stop_sign_d <= 22.0:
                stop_sign_d = max(0.0, float(map_stop_sign_d))
                stop_sign_label = f"stop_sign_at_{stop_sign_d:.1f}m"
            elif nearest_stop_sign is not None:
                stop_sign_d = max(0.0, nearest_stop_sign.x - 3.0)
                stop_sign_label = f"stop_sign_at_{nearest_stop_sign.x:.1f}m"

        if stop_sign_d is not None:
            stop_d = stop_sign_d
            if stop_d < 2.5 and abs(ego_speed_mps) < 0.45:
                self._stop_sign_hold_s += dt
                if self._stop_sign_hold_s >= 2.0:
                    self._stop_sign_hold_s = 0.0
                    self._stop_sign_cooldown_s = 12.0
                else:
                    self._last_state = STATE_APPROACHING_INTERSECTION
                    return BehaviorDecision(
                        STATE_APPROACHING_INTERSECTION,
                        STATE_NAMES[STATE_APPROACHING_INTERSECTION],
                        0.0,
                        0.0,
                        0,
                        "stop_sign_hold",
                    )
            else:
                self._last_state = STATE_APPROACHING_INTERSECTION
                return BehaviorDecision(
                    STATE_APPROACHING_INTERSECTION,
                    STATE_NAMES[STATE_APPROACHING_INTERSECTION],
                    0.0 if stop_d < 1.5 else min(self.cruise_speed_mps, 5.0),
                    stop_d,
                    0,
                    stop_sign_label,
                )
        else:
            self._stop_sign_hold_s = 0.0

        # 7. Continue active passing maneuver until cleared past obstacle (abort if target lane gets blocked)
        if (
            self._avoiding_timer_s > 0.0
            and self._avoiding_dir != 0
            and self._last_state in (STATE_OBSTACLE_AVOIDANCE, STATE_LANE_CHANGING)
        ):
            self._avoiding_timer_s = max(0.0, self._avoiding_timer_s - dt)
            if self._avoiding_dir == -1:
                blocked_ahead = any(
                    ("traffic_light" not in o.class_name and "stop_sign" not in o.class_name
                     and not self._is_roadside_fence(o, o.y)
                     and 1.4 <= o.y <= 5.2 and 0.5 <= o.x <= (26.0 if o.vx_rel < -1.5 else 10.0))
                    for o in objects
                )
            else:
                blocked_ahead = any(
                    ("traffic_light" not in o.class_name and "stop_sign" not in o.class_name
                     and not self._is_roadside_fence(o, o.y)
                     and -5.2 <= o.y <= -1.4 and 0.5 <= o.x <= (26.0 if o.vx_rel < -1.5 else 10.0))
                    for o in objects
                )
            if blocked_ahead:
                self._avoiding_timer_s = 0.0
                self._avoiding_dir = 0
            elif nearest_obs is not None or self._has_passing_obstacle(objects, self._avoiding_dir):
                self._last_state = STATE_OBSTACLE_AVOIDANCE
                return BehaviorDecision(
                    STATE_OBSTACLE_AVOIDANCE,
                    STATE_NAMES[STATE_OBSTACLE_AVOIDANCE],
                    min(self.cruise_speed_mps, 3.0),
                    -1.0,
                    self._avoiding_dir,
                    "passing_in_adjacent_lane",
                )
        else:
            self._avoiding_dir = 0

        # 8. Obstacle in lane: static avoidance, lane change, or vehicle following
        has_red_or_yellow_ahead = (active_red_stop_d is not None) or (tl_red is not None)
        if nearest_obs is not None:
            gap = obs_gap
            lead_abs_speed = max(0.0, ego_speed_mps + nearest_obs.vx_rel)
            effectively_stopped = nearest_obs.is_stationary or (lead_abs_speed < 0.9 and ego_speed_mps < 0.8)
            if effectively_stopped:
                self._static_timer_s += dt
                if self._post_reverse_cooldown_s > 0.0 and gap < 8.0:
                    self._last_state = STATE_VEHICLE_FOLLOWING
                    return BehaviorDecision(
                        STATE_VEHICLE_FOLLOWING,
                        STATE_NAMES[STATE_VEHICLE_FOLLOWING],
                        0.0,
                        0.0,
                        0,
                        f"post_reverse_hold_{nearest_obs.class_name}",
                    )
                pass_dir = (
                    self._choose_pass_direction(objects, same_dir_left, same_dir_right, allow_oncoming_pass, path_xy)
                    if (
                        self._static_timer_s >= self.static_confirm_s
                        and 0.2 <= gap < 24.0
                        and not has_red_or_yellow_ahead
                        and not in_or_near_junction
                        and self._post_reverse_cooldown_s <= 0.0
                    )
                    else 0
                )
                if pass_dir != 0:
                    self._avoiding_timer_s = 6.0
                    self._avoiding_dir = pass_dir
                    self._last_state = STATE_OBSTACLE_AVOIDANCE
                    return BehaviorDecision(
                        STATE_OBSTACLE_AVOIDANCE,
                        STATE_NAMES[STATE_OBSTACLE_AVOIDANCE],
                        min(self.cruise_speed_mps, 2.6),
                        -1.0,
                        pass_dir,
                        f"avoid_static_{nearest_obs.class_name}",
                    )
                stop_d = max(0.0, gap - self.standstill_gap_m)
                approach_v = min(
                    self.cruise_speed_mps,
                    4.5,
                    math.sqrt(2.0 * 2.0 * stop_d),
                )
                self._last_state = STATE_VEHICLE_FOLLOWING
                return BehaviorDecision(
                    STATE_VEHICLE_FOLLOWING,
                    STATE_NAMES[STATE_VEHICLE_FOLLOWING],
                    0.0 if stop_d < 1.0 else approach_v,
                    stop_d,
                    0,
                    f"stopped_behind_{nearest_obs.class_name}",
                )
            else:
                self._static_timer_s = max(0.0, self._static_timer_s - dt)
                # Slow moving vehicle ahead -> lane change in same-direction lane if clear
                pass_dir = (
                    self._choose_pass_direction(objects, same_dir_left, same_dir_right, allow_oncoming_pass, path_xy)
                    if (
                        lead_abs_speed < 0.65 * self.cruise_speed_mps
                        and 2.5 <= gap < 24.0
                        and self._post_reverse_cooldown_s <= 0.0
                        and not has_red_or_yellow_ahead
                        and not in_or_near_junction
                    )
                    else 0
                )
                if pass_dir != 0:
                    self._avoiding_timer_s = 5.0
                    self._avoiding_dir = pass_dir
                    self._last_state = STATE_LANE_CHANGING
                    return BehaviorDecision(
                        STATE_LANE_CHANGING,
                        STATE_NAMES[STATE_LANE_CHANGING],
                        min(self.cruise_speed_mps, 3.1),
                        -1.0,
                        pass_dir,
                        f"overtake_slow_{nearest_obs.class_name}",
                    )
                desired_gap = self.standstill_gap_m + self.time_headway_s * ego_speed_mps
                follow_v = max(0.0, min(self.cruise_speed_mps, lead_abs_speed + 0.35 * (gap - desired_gap)))
                if lead_abs_speed > 0.9 and gap >= 1.5:
                    stop_d = -1.0
                    follow_v = max(follow_v, min(self.cruise_speed_mps, lead_abs_speed))
                else:
                    stop_d = max(0.0, gap - self.standstill_gap_m) if gap < desired_gap * 0.85 else -1.0
                    if stop_d >= 0.0:
                        follow_v = min(follow_v, math.sqrt(2.0 * 2.0 * stop_d))
                self._last_state = STATE_VEHICLE_FOLLOWING
                return BehaviorDecision(
                    STATE_VEHICLE_FOLLOWING,
                    STATE_NAMES[STATE_VEHICLE_FOLLOWING],
                    follow_v,
                    stop_d,
                    0,
                    f"follow_{nearest_obs.class_name}_gap_{gap:.1f}m",
                )

        self._static_timer_s = 0.0

        # 8. Approaching green/yellow intersection
        if tl_green_or_yellow is not None:
            self._last_state = STATE_APPROACHING_INTERSECTION
            return BehaviorDecision(
                STATE_APPROACHING_INTERSECTION,
                STATE_NAMES[STATE_APPROACHING_INTERSECTION],
                min(self.cruise_speed_mps, 6.0),
                -1.0,
                0,
                "intersection_clear",
            )

        self._last_state = STATE_LANE_FOLLOWING
        return BehaviorDecision(
            STATE_LANE_FOLLOWING,
            STATE_NAMES[STATE_LANE_FOLLOWING],
            self.cruise_speed_mps,
            -1.0,
            0,
            "clear_road",
        )
