"""Independent collision-risk evaluator and emergency braking supervisor."""

import math
from dataclasses import dataclass
from typing import Dict, List


@dataclass
class HazardInput:
    obj_id: int
    class_name: str
    confidence: float
    x: float  # base_link forward (m)
    y: float  # base_link left (m)
    sx: float
    sy: float
    vx_rel: float  # m/s (negative means approaching)
    vy_rel: float


@dataclass
class SafetyAssessment:
    emergency_brake_active: bool
    min_ttc_s: float
    min_obstacle_distance_m: float
    collision_risk: float
    trigger_reason: str


class SafetySupervisor:
    """Multi-criteria collision supervisor overriding control only on confirmed hazard."""

    def __init__(
        self,
        ego_front_bumper_m: float = 2.35,
        ego_half_width_m: float = 0.95,
        max_brake_decel_mps2: float = 6.0,
        reaction_time_s: float = 0.40,
        min_confirm_frames: int = 2,
    ) -> None:
        self.ego_front_bumper_m = ego_front_bumper_m
        self.ego_half_width_m = ego_half_width_m
        self.max_brake_decel_mps2 = max_brake_decel_mps2
        self.reaction_time_s = reaction_time_s
        self.min_confirm_frames = min_confirm_frames
        self._hazard_hits: Dict[int, int] = {}

    def evaluate(
        self,
        ego_speed_mps: float,
        steer_angle_rad: float,
        hazards: List[HazardInput],
        is_reverse: bool = False,
        is_overtaking: bool = False,
    ) -> SafetyAssessment:
        min_ttc = 99.0
        min_dist = 99.0
        max_risk = 0.0
        worst_reason = "nominal"
        active_ids = set()
        confirmed_emergency = False

        # Required stopping distance from braking physics + reaction latency
        speed_mag = abs(ego_speed_mps)
        d_stop_req = (speed_mag ** 2) / (2.0 * self.max_brake_decel_mps2) + speed_mag * self.reaction_time_s

        if is_reverse:
            for h in hazards:
                if "traffic_light" in h.class_name or "stop_sign" in h.class_name:
                    continue
                if h.x > -0.3 or h.x < -10.0 or abs(h.y) > 1.8:
                    continue
                gap = max(0.0, -h.x - self.ego_front_bumper_m - 0.5 * max(0.4, h.sx))
                closing = max(0.0, h.vx_rel)
                min_dist = min(min_dist, gap)
                ttc = gap / closing if closing > 0.4 else 99.0
                min_ttc = min(min_ttc, ttc)
                if gap < 1.8 or (ttc < 1.2 and gap < 4.5):
                    confirmed_emergency = True
                    max_risk = 1.0
                    worst_reason = f"aeb_reverse_{h.class_name}_gap_{gap:.1f}m"
            return SafetyAssessment(
                emergency_brake_active=confirmed_emergency,
                min_ttc_s=float(min_ttc),
                min_obstacle_distance_m=float(min_dist),
                collision_risk=float(max_risk),
                trigger_reason=worst_reason,
            )

        for h in hazards:
            if "traffic_light" in h.class_name or "stop_sign" in h.class_name:
                continue
            if h.x < 0.3 or h.x > 40.0:
                continue
            if h.class_name == "obstacle" and (
                h.sx > 4.8
                or h.sy > 3.2
                or (abs(h.y) >= 1.55 and h.sy <= 1.40)
                or abs(h.y) >= 2.15
            ):
                continue

            # Uncertainty margin grows when detector confidence is lower
            uncertainty_margin = (0.05 if is_overtaking else 0.14) + 0.22 * max(0.0, 1.0 - h.confidence)
            corridor_hw = (0.85 if is_overtaking else 0.90) + 0.5 * min(2.2, max(0.4, h.sy)) + uncertainty_margin

            # Check predicted trajectory intersection over [0, 1.5] s
            closing = max(0.0, -h.vx_rel)
            gap = max(0.0, h.x - self.ego_front_bumper_m - 0.5 * max(0.4, h.sx))

            # Account for steering curvature shift at lookahead x (bicycle arc + pull-out intent)
            path_y = 0.5 * math.tan(steer_angle_rad) * (h.x ** 2) / 2.875 if abs(steer_angle_rad) > 0.02 else 0.0
            if is_overtaking and abs(steer_angle_rad) >= 0.25 and ego_speed_mps <= 4.5 and gap >= 0.5:
                path_y += math.copysign(1.05, steer_angle_rad)
            elif is_overtaking and abs(steer_angle_rad) >= 0.12 and ego_speed_mps <= 3.5 and gap >= 0.8:
                path_y += math.copysign(0.35, steer_angle_rad)
            elif abs(steer_angle_rad) >= 0.12 and ego_speed_mps <= 3.5 and gap >= 0.8:
                path_y += math.copysign(0.65, steer_angle_rad)
            in_corridor = abs(h.y - path_y) <= corridor_hw
            if not in_corridor and abs(h.vy_rel) > 0.2:
                for tp in (0.5, 1.0, 1.5):
                    yp = h.y + h.vy_rel * tp
                    xp = h.x + h.vx_rel * tp
                    if 0.0 <= xp <= 25.0 and abs(yp - path_y) <= corridor_hw:
                        in_corridor = True
                        break

            if not in_corridor:
                continue

            min_dist = min(min_dist, gap)
            ttc = gap / closing if closing > 0.4 else 99.0
            min_ttc = min(min_ttc, ttc)

            # Combined continuous risk metric from stopping-distance ratio & TTC
            dist_ratio = (d_stop_req + 2.0) / max(0.5, gap)
            ttc_risk = max(0.0, min(1.0, (2.2 - ttc) / 1.5)) if ttc < 2.2 else 0.0
            risk = max(0.0, min(1.0, 0.55 * min(1.0, dist_ratio * 0.7) + 0.45 * ttc_risk))

            if risk > max_risk:
                max_risk = risk

            close_in_path = abs(h.y - path_y) <= min(corridor_hw, 1.35 if is_overtaking else 1.55) or abs(steer_angle_rad) < 0.10
            risk_thresh = 0.60 if "pedestrian" in h.class_name else 0.65
            close_gap_thresh = 2.8 if "pedestrian" in h.class_name else 2.2
            if (risk >= risk_thresh and close_in_path) or (gap < close_gap_thresh and ego_speed_mps > 0.6 and close_in_path):
                active_ids.add(h.obj_id)
                self._hazard_hits[h.obj_id] = self._hazard_hits.get(h.obj_id, 0) + 1
                # Immediate override at ultra-close range (< 2.5m), else require >= min_confirm_frames
                if gap < 2.5 or self._hazard_hits[h.obj_id] >= self.min_confirm_frames:
                    confirmed_emergency = True
                    worst_reason = f"aeb_{h.class_name}_gap_{gap:.1f}m_ttc_{ttc:.1f}s"

        for tid in list(self._hazard_hits.keys()):
            if tid not in active_ids:
                del self._hazard_hits[tid]

        return SafetyAssessment(
            emergency_brake_active=confirmed_emergency,
            min_ttc_s=float(min_ttc),
            min_obstacle_distance_m=float(min_dist),
            collision_risk=float(max_risk),
            trigger_reason=worst_reason,
        )
