"""Pure geometry, crossing-progress, and out-of-sight pool helpers for TrafficDemoNode."""

import math
from dataclasses import dataclass
from typing import Optional, Sequence, Tuple


@dataclass
class CrossingStepResult:
    reached: bool
    dir_x: float
    dir_y: float
    speed_mps: float
    should_jump: bool
    new_progress_pos: Tuple[float, float]
    new_progress_sim_t: float


def compute_walk_direction(
    cur_xy: Tuple[float, float], target_xy: Tuple[float, float]
) -> Tuple[float, float, float]:
    """Return unit direction (ux, uy) and distance from cur_xy to target_xy."""
    dx = target_xy[0] - cur_xy[0]
    dy = target_xy[1] - cur_xy[1]
    dist = math.hypot(dx, dy)
    if dist < 1e-6:
        return 0.0, 0.0, 0.0
    return dx / dist, dy / dist, dist


def sidewalk_lateral_offset(
    road_xy: Tuple[float, float],
    road_right_xy: Tuple[float, float],
    candidate_xy: Tuple[float, float],
) -> float:
    """Signed lateral offset (m) of candidate_xy along road_right_xy (+right, -left)."""
    dx = candidate_xy[0] - road_xy[0]
    dy = candidate_xy[1] - road_xy[1]
    return dx * road_right_xy[0] + dy * road_right_xy[1]


def is_valid_sidewalk_pair(
    road_xy: Tuple[float, float],
    road_right_xy: Tuple[float, float],
    right_sw_xy: Optional[Tuple[float, float]],
    left_sw_xy: Optional[Tuple[float, float]],
    min_right_m: float = 2.0,
    min_left_m: float = 3.5,
) -> bool:
    """Return True if right and left sidewalk points lie on opposite sides of the road."""
    if right_sw_xy is None or left_sw_xy is None:
        return False
    r_lat = sidewalk_lateral_offset(road_xy, road_right_xy, right_sw_xy)
    l_lat = sidewalk_lateral_offset(road_xy, road_right_xy, left_sw_xy)
    return r_lat >= min_right_m and l_lat <= -min_left_m


def compute_crossing_step(
    cur_xy: Tuple[float, float],
    target_xy: Tuple[float, float],
    sim_t: float,
    last_progress_pos: Tuple[float, float],
    last_progress_sim_t: float,
    road_fwd_xy: Tuple[float, float],
    walk_speed_mps: float = 1.4,
    reach_thresh_m: float = 0.85,
    stuck_timeout_s: float = 1.5,
    min_progress_m: float = 0.15,
) -> CrossingStepResult:
    """Compute realistic crossing walk vector, arrival check, and curb-stuck recovery."""
    ux, uy, dist = compute_walk_direction(cur_xy, target_xy)
    if dist <= reach_thresh_m:
        return CrossingStepResult(
            reached=True,
            dir_x=ux,
            dir_y=uy,
            speed_mps=0.0,
            should_jump=False,
            new_progress_pos=cur_xy,
            new_progress_sim_t=sim_t,
        )

    moved = math.hypot(cur_xy[0] - last_progress_pos[0], cur_xy[1] - last_progress_pos[1])
    if moved >= min_progress_m:
        return CrossingStepResult(
            reached=False,
            dir_x=ux,
            dir_y=uy,
            speed_mps=walk_speed_mps,
            should_jump=False,
            new_progress_pos=cur_xy,
            new_progress_sim_t=sim_t,
        )

    if (sim_t - last_progress_sim_t) >= stuck_timeout_s:
        # Step over curb lip / sidestep slightly forward while keeping crossing heading.
        bx = 0.7 * ux + 0.3 * road_fwd_xy[0]
        by = 0.7 * uy + 0.3 * road_fwd_xy[1]
        bn = math.hypot(bx, by)
        if bn > 1e-6:
            bx /= bn
            by /= bn
        else:
            bx, by = ux, uy
        return CrossingStepResult(
            reached=False,
            dir_x=bx,
            dir_y=by,
            speed_mps=walk_speed_mps,
            should_jump=True,
            new_progress_pos=cur_xy,
            new_progress_sim_t=sim_t,
        )

    return CrossingStepResult(
        reached=False,
        dir_x=ux,
        dir_y=uy,
        speed_mps=walk_speed_mps,
        should_jump=False,
        new_progress_pos=last_progress_pos,
        new_progress_sim_t=last_progress_sim_t,
    )


def select_out_of_sight_actor_to_recycle(
    ego_xy: Tuple[float, float],
    ego_fwd_xy: Tuple[float, float],
    candidates: Sequence[Tuple[int, float, float, bool]],  # (idx, ax, ay, is_protected)
    min_recycle_dist_m: float = 90.0,
) -> Optional[int]:
    """Return index of an unprotected actor far out of ego sight (>= min_recycle_dist_m), preferring behind ego."""
    best_behind: Optional[Tuple[float, int]] = None
    best_any: Optional[Tuple[float, int]] = None

    for idx, ax, ay, is_protected in candidates:
        if is_protected:
            continue
        dx = ax - ego_xy[0]
        dy = ay - ego_xy[1]
        dist = math.hypot(dx, dy)
        if dist < min_recycle_dist_m:
            continue
        fwd_proj = dx * ego_fwd_xy[0] + dy * ego_fwd_xy[1]
        if fwd_proj < -15.0:
            if best_behind is None or dist > best_behind[0]:
                best_behind = (dist, idx)
        elif best_any is None or dist > best_any[0]:
            best_any = (dist, idx)

    if best_behind is not None:
        return best_behind[1]
    if best_any is not None:
        return best_any[1]
    return None


def select_out_of_sight_pedestrian_to_recycle(
    ego_xy: Tuple[float, float],
    ego_fwd_xy: Tuple[float, float],
    candidates: Sequence[Tuple[int, float, float, bool]],  # (idx, px, py, is_crossing)
    min_recycle_dist_m: float = 90.0,
) -> Optional[int]:
    """Backwards-compatible wrapper for recycling out-of-sight idle pedestrians."""
    return select_out_of_sight_actor_to_recycle(
        ego_xy, ego_fwd_xy, candidates, min_recycle_dist_m=min_recycle_dist_m
    )


def npc_yield_decision_for_pedestrians(
    npc_xy: Tuple[float, float],
    npc_fwd_xy: Tuple[float, float],
    pedestrian_xys: Sequence[Tuple[float, float]],
    yield_dist_m: float = 22.0,
    urgent_dist_m: float = 15.0,
    half_width_m: float = 2.25,
) -> Tuple[bool, bool]:
    """Return (must_yield, urgent_brake) if any road pedestrian is in front of the NPC's bumper."""
    must_yield = False
    urgent_brake = False
    for px, py in pedestrian_xys:
        dx = px - npc_xy[0]
        dy = py - npc_xy[1]
        fwd = dx * npc_fwd_xy[0] + dy * npc_fwd_xy[1]
        lat = abs(-dx * npc_fwd_xy[1] + dy * npc_fwd_xy[0])
        if 1.2 <= fwd <= yield_dist_m and lat <= half_width_m:
            must_yield = True
            if fwd <= urgent_dist_m and lat <= (half_width_m - 0.15):
                return True, True
    return must_yield, urgent_brake
