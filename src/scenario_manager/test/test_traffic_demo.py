import math

from scenario_manager.pedestrian_logic import (
    compute_crossing_step,
    compute_walk_direction,
    is_valid_sidewalk_pair,
    npc_yield_decision_for_pedestrians,
    select_out_of_sight_pedestrian_to_recycle,
)


def test_sidewalk_pair_validation():
    road_xy = (10.0, 20.0)
    right_xy = (0.0, 1.0)  # +Y is right
    assert is_valid_sidewalk_pair(road_xy, right_xy, (10.0, 23.5), (10.0, 14.5))
    # Reject same-side points
    assert not is_valid_sidewalk_pair(road_xy, right_xy, (10.0, 23.5), (10.0, 21.0))
    assert not is_valid_sidewalk_pair(road_xy, right_xy, None, (10.0, 14.5))


def test_crossing_step_walks_to_target_and_recovers_if_stuck():
    ux, uy, d = compute_walk_direction((0.0, 4.0), (0.0, -5.0))
    assert abs(ux) < 1e-6 and abs(uy + 1.0) < 1e-6 and abs(d - 9.0) < 1e-6

    # Normal progress
    res1 = compute_crossing_step(
        cur_xy=(0.0, 2.0),
        target_xy=(0.0, -5.0),
        sim_t=2.0,
        last_progress_pos=(0.0, 4.0),
        last_progress_sim_t=0.5,
        road_fwd_xy=(1.0, 0.0),
    )
    assert not res1.reached
    assert not res1.should_jump
    assert abs(res1.speed_mps - 1.4) < 1e-6
    assert res1.new_progress_pos == (0.0, 2.0)

    # Stuck for >= 1.5s sim time -> triggers jump + slight sidestep forward
    res_stuck = compute_crossing_step(
        cur_xy=(0.0, 2.02),
        target_xy=(0.0, -5.0),
        sim_t=4.0,
        last_progress_pos=(0.0, 2.0),
        last_progress_sim_t=2.0,
        road_fwd_xy=(1.0, 0.0),
    )
    assert not res_stuck.reached
    assert res_stuck.should_jump
    assert res_stuck.dir_x > 0.0
    assert abs(math.hypot(res_stuck.dir_x, res_stuck.dir_y) - 1.0) < 1e-5

    # Reached opposite sidewalk
    res_done = compute_crossing_step(
        cur_xy=(0.0, -4.5),
        target_xy=(0.0, -5.0),
        sim_t=7.0,
        last_progress_pos=(0.0, -3.0),
        last_progress_sim_t=6.0,
        road_fwd_xy=(1.0, 0.0),
    )
    assert res_done.reached
    assert res_done.speed_mps == 0.0


def test_recycle_only_far_out_of_sight_idle_pedestrians():
    ego_xy = (0.0, 0.0)
    ego_fwd = (1.0, 0.0)

    # Pedestrian close ahead or currently crossing must NEVER be recycled
    near_only = [
        (0, 20.0, 0.0, False),
        (1, 15.0, 2.0, True),
        (2, -40.0, 1.0, False),
    ]
    assert select_out_of_sight_pedestrian_to_recycle(ego_xy, ego_fwd, near_only, min_recycle_dist_m=90.0) is None

    # Far pedestrian behind ego is preferred over far ahead
    mixed = [
        (0, 120.0, 0.0, False),   # far ahead
        (1, -95.0, 2.0, False),   # far behind -> preferred!
        (2, -150.0, 0.0, True),   # crossing -> excluded!
    ]
    assert select_out_of_sight_pedestrian_to_recycle(ego_xy, ego_fwd, mixed, min_recycle_dist_m=90.0) == 1


def test_npc_yield_decision_for_pedestrians():
    # Pedestrian directly ahead of bumper at 7m or 12m -> both yield and urgent brake active
    y1, b1 = npc_yield_decision_for_pedestrians((0.0, 0.0), (1.0, 0.0), [(7.0, 0.8)])
    assert y1 and b1
    y2, b2 = npc_yield_decision_for_pedestrians((0.0, 0.0), (1.0, 0.0), [(12.0, -1.5)])
    assert y2 and b2
    # Approaching pedestrian further ahead at 17m -> gentle yield only
    y3, b3 = npc_yield_decision_for_pedestrians((0.0, 0.0), (1.0, 0.0), [(17.0, 1.5)])
    assert y3 and not b3
    # Pedestrian beside door (fwd < 1.2m), behind NPC, or on sidewalk (lat=2.5m) -> does not lock brakes
    y4, b4 = npc_yield_decision_for_pedestrians((0.0, 0.0), (1.0, 0.0), [(1.0, 1.5), (-3.0, 0.0), (8.0, 2.5)])
    assert not y4 and not b4
