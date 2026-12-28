from behavior_planning.fsm import (
    BehaviorFSM,
    PerceivedObject,
    STATE_EMERGENCY_BRAKING,
    STATE_LANE_FOLLOWING,
    STATE_OBSTACLE_AVOIDANCE,
    STATE_PEDESTRIAN_YIELDING,
    STATE_RECOVERY,
    STATE_STOPPING_FOR_RED_LIGHT,
    STATE_VEHICLE_FOLLOWING,
)


def test_fsm_priorities_and_states():
    fsm = BehaviorFSM(static_confirm_s=1.0)
    assert fsm.step(0.05, 5.0, True, True, []).state == STATE_LANE_FOLLOWING

    # Debounced red light
    red = PerceivedObject(1, "traffic_light_red", 0.9, 18.0, 0.2, 3.0, 0.5, 0.5, -5.0, 0.0, True)
    fsm.step(0.05, 5.0, True, True, [red])
    dec = fsm.step(0.05, 5.0, True, True, [red])
    assert dec.state == STATE_STOPPING_FOR_RED_LIGHT
    assert dec.stop_distance_m < 18.0

    # Pedestrian crossing triggers yield
    ped = PerceivedObject(2, "pedestrian", 0.9, 15.0, 0.5, 0.9, 0.7, 0.7, -5.0, 0.0, False)
    assert fsm.step(0.05, 5.0, True, True, [ped]).state == STATE_PEDESTRIAN_YIELDING

    # Moving lead car triggers following
    lead = PerceivedObject(3, "car", 0.9, 16.0, 0.0, 0.8, 4.2, 1.9, -1.0, 0.0, False)
    assert fsm.step(0.05, 6.0, True, True, [lead]).state == STATE_VEHICLE_FOLLOWING

    # Static obstacle held >= 1.0s with clear left lane triggers avoidance
    static_car = PerceivedObject(4, "car", 0.9, 15.0, 0.0, 0.8, 4.2, 1.9, 0.0, 0.0, True)
    for _ in range(25):
        dec_av = fsm.step(0.05, 0.0, True, True, [static_car])
    assert dec_av.state == STATE_OBSTACLE_AVOIDANCE
    assert dec_av.lane_change_direction == -1

    # Imminent hazard triggers emergency braking
    close_ped = PerceivedObject(5, "pedestrian", 0.9, 3.5, 0.0, 0.9, 0.7, 0.7, -6.0, 0.0, False)
    assert fsm.step(0.05, 6.0, True, True, [close_ped]).state == STATE_EMERGENCY_BRAKING


def test_fsm_overtakes_close_stopped_car_when_left_lane_clear_and_waits_for_oncoming():
    fsm = BehaviorFSM(static_confirm_s=1.0)
    # Stopped car at standstill gap (~4m): x = 8.4, sx = 4.2 -> gap = 8.4 - 2.3 - 2.1 = 4.0m
    stopped_car = PerceivedObject(10, "car", 0.95, 8.4, 0.0, 0.8, 4.2, 1.9, 0.0, 0.0, True)
    oncoming = PerceivedObject(11, "car", 0.95, 28.0, 3.4, 0.8, 4.2, 1.9, -7.0, 0.0, False)

    # With oncoming car in left lane, ego must wait behind stopped car
    for _ in range(25):
        dec_wait = fsm.step(0.05, 0.0, True, True, [stopped_car, oncoming])
    assert dec_wait.state == STATE_VEHICLE_FOLLOWING
    assert dec_wait.lane_change_direction == 0

    # Once oncoming car clears (or only far-sidewalk pedestrian at y=5.4 exists), ego passes on left
    far_ped = PerceivedObject(12, "pedestrian", 0.9, 15.0, 5.4, 0.9, 0.7, 0.7, 0.0, 0.0, True)
    dec_pass = fsm.step(0.05, 0.0, True, True, [stopped_car, far_ped])
    assert dec_pass.state == STATE_OBSTACLE_AVOIDANCE
    assert dec_pass.lane_change_direction == -1

    # While ego is alongside obstacle on its right (y = -3.0), avoidance holds until cleared
    beside_car = PerceivedObject(10, "car", 0.95, 1.5, -3.0, 0.8, 4.2, 1.9, -3.5, 0.0, True)
    dec_hold = fsm.step(0.05, 3.5, True, True, [beside_car])
    assert dec_hold.state == STATE_OBSTACLE_AVOIDANCE
    assert dec_hold.lane_change_direction == -1


def test_fsm_reverses_when_stuck_nose_to_nose_and_respects_rear_obstacle():
    fsm = BehaviorFSM(static_confirm_s=1.0)
    # Nose-to-nose oncoming car at gap = 1.5m (x = 5.9, sx = 4.2 -> 5.9 - 2.3 - 2.1 = 1.5m)
    nose_to_nose = PerceivedObject(20, "car", 0.95, 5.9, 0.0, 0.8, 4.2, 1.9, -1.5, 0.0, True)
    dec = None
    for _ in range(60):  # 3.0s at dt=0.05
        dec = fsm.step(0.05, 0.0, True, True, [nose_to_nose])
        if dec.state == STATE_RECOVERY and dec.target_speed_mps < 0.0:
            break
    assert dec is not None
    assert dec.state == STATE_RECOVERY
    assert dec.target_speed_mps < -1.0
    assert dec.reason == "reverse_back_to_lane"

    # Rear obstacle blocks further reversing
    rear_car = PerceivedObject(21, "obstacle", 0.7, -3.0, 0.0, 0.8, 2.0, 1.6, 0.0, 0.0, True)
    dec_stop = fsm.step(0.05, -1.5, True, True, [nose_to_nose, rear_car])
    assert dec_stop.target_speed_mps >= 0.0


def test_fsm_same_direction_right_pass_and_no_oncoming_crossover():
    # When in the inner forward lane (same_dir_left=False, same_dir_right=True), pass on right (+1)
    fsm_right = BehaviorFSM(static_confirm_s=1.0)
    stopped = PerceivedObject(30, "car", 0.95, 10.0, 0.0, 0.8, 4.2, 1.9, 0.0, 0.0, True)
    for _ in range(25):
        dec = fsm_right.step(
            0.05, 0.0, True, True, [stopped], same_dir_left=False, same_dir_right=True, allow_oncoming_pass=False
        )
    assert dec.state == STATE_OBSTACLE_AVOIDANCE
    assert dec.lane_change_direction == 1

    # On a 1-lane-each-way road (no same-dir adjacent lane), do not enter oncoming lane
    fsm_stay = BehaviorFSM(static_confirm_s=1.0)
    for _ in range(25):
        dec_stay = fsm_stay.step(
            0.05, 0.0, True, True, [stopped], same_dir_left=False, same_dir_right=False, allow_oncoming_pass=False
        )
    assert dec_stay.state == STATE_VEHICLE_FOLLOWING
    assert dec_stay.lane_change_direction == 0


def test_fsm_ignores_wide_bus_in_adjacent_lane():
    fsm = BehaviorFSM()
    # Wide bus (sy = 2.8m) in adjacent left lane at y = +3.0m (inner edge at +1.6m > 1.35m)
    adj_bus = PerceivedObject(40, "bus", 0.75, 10.0, 3.0, 1.5, 8.5, 2.8, -2.0, 0.0, False)
    dec = fsm.step(0.05, 6.0, True, True, [adj_bus])
    assert dec.state == STATE_LANE_FOLLOWING
    assert dec.target_speed_mps == 7.5


def test_fsm_reverse_recovers_to_safe_runway_then_immediately_overtakes():
    fsm = BehaviorFSM(static_confirm_s=1.0)
    # Blocked on both left and right initially while ego is pinned close (gap = 1.6m, x = 6.0)
    stuck_obs = PerceivedObject(50, "truck", 0.95, 6.0, 0.0, 0.9, 4.2, 2.1, 0.0, 0.0, True)
    blocker = PerceivedObject(51, "car", 0.95, 6.0, 3.5, 0.8, 4.2, 1.9, 0.0, 0.0, True)
    dec = None
    for _ in range(70):
        dec = fsm.step(0.05, 0.0, True, True, [stuck_obs, blocker], same_dir_left=True, same_dir_right=False)
        if dec.state == STATE_RECOVERY and dec.target_speed_mps < 0.0:
            break
    assert dec is not None and dec.state == STATE_RECOVERY

    # Once reversing achieves >= 5.5m gap (x = 10.2 -> gap = 5.8m), FSM holds 0 m/s briefly (never creeps back forward)
    backed_obs = PerceivedObject(50, "truck", 0.95, 10.2, 0.0, 0.9, 4.2, 2.1, 0.0, 0.0, True)
    dec_hold = fsm.step(0.05, -1.5, True, True, [backed_obs], same_dir_left=True, same_dir_right=False)
    assert dec_hold.target_speed_mps == 0.0
    assert dec_hold.stop_distance_m == 0.0

    # After the 1.0s settle cooldown, with left lane now clear, FSM immediately launches OBSTACLE_AVOIDANCE
    dec_pass = dec_hold
    for _ in range(25):
        dec_pass = fsm.step(0.05, 0.0, True, True, [backed_obs], same_dir_left=True, same_dir_right=False)
    assert dec_pass.state == STATE_OBSTACLE_AVOIDANCE
    assert dec_pass.lane_change_direction == -1


def test_fsm_ignores_outer_lane_car_on_left_curve():
    fsm = BehaviorFSM()
    # Left-curving trajectory centerline in base_link
    curve_path = [(float(i) * 1.5, 0.04 * (float(i) * 1.5) ** 2) for i in range(15)]
    # Stopped car in adjacent outer right lane (x = 4.2m, y = -1.75m, sy = 1.9m)
    outer_car = PerceivedObject(60, "car", 0.92, 4.2, -1.75, 0.8, 4.2, 1.9, 0.0, 0.0, True)
    dec = fsm.step(0.05, 5.0, True, True, [outer_car], same_dir_left=False, same_dir_right=True, path_xy=curve_path)
    assert dec.state == STATE_LANE_FOLLOWING
    assert dec.target_speed_mps == 7.5


def test_fsm_ignores_right_side_picket_fence_clusters():
    fsm = BehaviorFSM(static_confirm_s=1.0)
    fence1 = PerceivedObject(70, "obstacle", 0.65, 6.0, -2.5, 0.7, 6.0, 0.7, -5.0, 0.0, True)
    fence2 = PerceivedObject(71, "obstacle", 0.65, 3.0, -2.4, 0.7, 1.2, 0.6, -5.0, 0.0, True)
    stopped_lead = PerceivedObject(72, "car", 0.95, 12.0, 0.0, 0.8, 4.2, 1.9, 0.0, 0.0, True)
    for _ in range(25):
        dec = fsm.step(
            0.05, 0.0, True, True, [fence1, fence2, stopped_lead], same_dir_left=False, same_dir_right=True
        )
    assert dec.state == STATE_OBSTACLE_AVOIDANCE
    assert dec.lane_change_direction == 1


def test_fsm_resumes_immediately_when_lead_car_pulls_away_or_road_clears():
    fsm = BehaviorFSM(static_confirm_s=1.0)
    # 1. Close lead car (gap = 2.0m) starts accelerating away -> ego accelerates immediately (no stop_d=0 lock)
    pulling_away = PerceivedObject(80, "car", 0.95, 6.4, 0.0, 0.8, 4.2, 1.9, 2.0, 0.0, False)
    dec_go = fsm.step(0.05, 0.0, True, True, [pulling_away])
    assert dec_go.state == STATE_VEHICLE_FOLLOWING
    assert dec_go.target_speed_mps >= 1.5
    assert dec_go.stop_distance_m == -1.0

    # 2. If road clears during reverse recovery, FSM cancels reverse immediately and resumes cruise
    stuck = PerceivedObject(81, "car", 0.95, 5.8, 0.0, 0.8, 4.2, 1.9, 0.0, 0.0, True)
    for _ in range(60):
        d = fsm.step(0.05, 0.0, True, True, [stuck], same_dir_left=False, same_dir_right=False)
        if d.state == STATE_RECOVERY and d.target_speed_mps < 0.0:
            break
    dec_clear = fsm.step(0.05, -1.0, True, True, [], same_dir_left=False, same_dir_right=False)
    assert dec_clear.state == STATE_LANE_FOLLOWING
    assert dec_clear.target_speed_mps == 7.5


def test_fsm_ignores_curved_road_long_fence_wall_and_overtakes_ultra_close_car():
    # Long 14m roadside fence/wall cluster at (x=13.9, y=+4.1) near a left-turning path must NOT stall ego
    fsm = BehaviorFSM(static_confirm_s=1.0)
    left_turn = [(float(i) * 1.5, 0.025 * (float(i) * 1.5) ** 2) for i in range(16)]
    long_wall = PerceivedObject(90, "obstacle", 0.65, 13.9, 4.1, 0.9, 14.0, 1.3, -5.0, 0.0, True)
    dec_wall = fsm.step(0.05, 0.0, True, True, [long_wall], path_xy=left_turn)
    assert dec_wall.state == STATE_LANE_FOLLOWING
    assert dec_wall.target_speed_mps == 7.5

    # Ultra-close stopped car (gap = 0.4m, x = 4.8) still overtakes cleanly when oncoming lane is clear
    close_car = PerceivedObject(91, "car", 0.95, 4.8, 0.0, 0.8, 4.2, 1.9, 0.0, 0.0, True)
    for _ in range(25):
        dec_pass = fsm.step(
            0.05, 0.0, True, True, [close_car], same_dir_left=False, same_dir_right=False, allow_oncoming_pass=True
        )
    assert dec_pass.state == STATE_OBSTACLE_AVOIDANCE
    assert dec_pass.lane_change_direction == -1


def test_fsm_stops_for_stop_sign_then_proceeds():
    fsm = BehaviorFSM()
    sign_far = PerceivedObject(95, "stop_sign", 0.9, 12.0, -2.5, 2.0, 0.6, 0.6, -5.0, 0.0, True)
    dec_app = fsm.step(0.05, 5.0, True, True, [sign_far])
    assert dec_app.reason == "stop_sign_at_12.0m"
    assert dec_app.stop_distance_m > 0.0

    # At stop line (< 5.5m) with speed near 0, holds for 2.0s then releases on cooldown
    sign_near = PerceivedObject(95, "stop_sign", 0.9, 4.5, -2.5, 2.0, 0.6, 0.6, 0.0, 0.0, True)
    dec_hold = fsm.step(0.05, 0.0, True, True, [sign_near])
    assert dec_hold.reason == "stop_sign_hold"
    assert dec_hold.target_speed_mps == 0.0

    for _ in range(42):
        dec_go = fsm.step(0.05, 0.0, True, True, [sign_near])
    assert dec_go.state == STATE_LANE_FOLLOWING
    assert dec_go.target_speed_mps == 7.5


def test_fsm_respects_map_stop_line_signals_and_no_junction_overtaking():
    fsm = BehaviorFSM(static_confirm_s=1.0)
    stopped_car = PerceivedObject(99, "car", 0.95, 10.0, 0.0, 0.8, 4.2, 1.9, 0.0, 0.0, True)

    # Inside or approaching a junction, overtaking must be suppressed
    for _ in range(25):
        dec_junc = fsm.step(
            0.05, 0.0, True, True, [stopped_car], same_dir_left=True, in_or_near_junction=True
        )
    assert dec_junc.state == STATE_VEHICLE_FOLLOWING
    assert dec_junc.lane_change_direction == 0

    # OpenDRIVE map red stop line at 8.0m stops ego cleanly before stop line even without camera TL box
    dec_red = fsm.step(0.05, 5.0, True, True, [], map_red_stop_d=8.0)
    assert dec_red.state == STATE_STOPPING_FOR_RED_LIGHT
    assert abs(dec_red.stop_distance_m - 8.0) < 1e-6

    # Comfortable yellow light also stops before stop line
    dec_yel = fsm.step(0.05, 5.0, True, True, [], map_yellow_stop_d=9.0)
    assert dec_yel.state == STATE_STOPPING_FOR_RED_LIGHT

    # Green light ahead suppresses stray false-red camera detection
    false_red = PerceivedObject(100, "traffic_light_red", 0.8, 22.0, 3.8, 3.2, 0.5, 0.5, -5.0, 0.0, True)
    dec_grn = fsm.step(0.05, 6.0, True, True, [false_red], map_green_ahead=True)
    assert dec_grn.state != STATE_STOPPING_FOR_RED_LIGHT


def test_fsm_stops_for_crossing_npc_and_resumes_once_passed():
    fsm = BehaviorFSM()
    # Pedestrian crossing zebra crosswalk ahead -> ego yields & stops
    ped_in = PerceivedObject(110, "pedestrian", 0.9, 10.0, -0.5, 0.9, 0.6, 0.6, 0.0, 1.4, False)
    dec_yield = fsm.step(0.05, 4.0, True, True, [ped_in])
    assert dec_yield.state == STATE_PEDESTRIAN_YIELDING
    assert dec_yield.stop_distance_m >= 0.0

    # Once pedestrian clears ego's lane (+2.6m) and continues walking away (+1.4 m/s), ego resumes moving
    ped_passed = PerceivedObject(110, "pedestrian", 0.9, 10.0, 2.6, 0.9, 0.6, 0.6, 0.0, 1.4, False)
    dec_go = fsm.step(0.05, 0.0, True, True, [ped_passed])
    assert dec_go.state == STATE_LANE_FOLLOWING
    assert dec_go.target_speed_mps == 7.5

    # Cross-traffic vehicle crossing intersection in front -> ego yields, then resumes after passing
    cross_car = PerceivedObject(111, "car", 0.95, 11.0, 2.4, 0.8, 1.9, 4.2, 0.0, -3.5, False)
    dec_cross = fsm.step(0.05, 5.0, True, True, [cross_car], in_or_near_junction=True)
    assert dec_cross.state == STATE_VEHICLE_FOLLOWING
    cross_cleared = PerceivedObject(111, "car", 0.95, 11.0, -4.5, 0.8, 1.9, 4.2, 0.0, -3.5, False)
    dec_resume = fsm.step(0.05, 0.0, True, True, [cross_cleared], in_or_near_junction=True)
    assert dec_resume.state == STATE_LANE_FOLLOWING
    assert dec_resume.target_speed_mps == 7.5


def test_fsm_tapers_speed_approaching_red_light_and_stops_for_yellow():
    fsm = BehaviorFSM(tl_stop_margin_m=15.0)
    dec_app = fsm.step(0.05, 7.5, True, True, [], map_red_stop_d=6.0)
    assert dec_app.state == STATE_STOPPING_FOR_RED_LIGHT
    assert dec_app.target_speed_mps < 6.0

    # Even mid-range yellow (5.0m at 7.5 m/s) stops instead of running the stop line
    dec_yel = fsm.step(0.05, 7.5, True, True, [], map_yellow_stop_d=5.0)
    assert dec_yel.state == STATE_STOPPING_FOR_RED_LIGHT

    # Far gantry camera red light without map stop line holds near stop line
    gantry_red = PerceivedObject(120, "traffic_light_red", 0.9, 20.0, 0.0, 5.2, 0.5, 0.5, -5.0, 0.0, True)
    dec_cam = fsm.step(0.05, 5.0, True, True, [gantry_red])
    assert dec_cam.state == STATE_STOPPING_FOR_RED_LIGHT
    assert dec_cam.stop_distance_m <= 5.0

    # Right-turning path curving away from gantry still stops when red lights sit straight ahead
    right_turn = [(float(i) * 1.5, -0.04 * (float(i) * 1.5) ** 2) for i in range(16)]
    overhead_red = PerceivedObject(121, "traffic_light_red", 0.9, 18.0, 1.5, 5.2, 0.5, 0.5, -4.5, 0.0, True)
    fsm_turn = BehaviorFSM()
    fsm_turn.step(0.05, 4.5, True, True, [overhead_red], path_xy=right_turn)
    dec_turn = fsm_turn.step(0.05, 4.5, True, True, [overhead_red], path_xy=right_turn)
    assert dec_turn.state == STATE_STOPPING_FOR_RED_LIGHT


def test_fsm_ignores_seated_driver_inside_vehicle_cabin():
    fsm = BehaviorFSM()
    lead_car = PerceivedObject(130, "car", 0.95, 16.0, 0.0, 0.8, 4.2, 1.9, -1.0, 0.0, False)
    seated_driver = PerceivedObject(131, "pedestrian", 0.65, 16.2, 0.35, 1.1, 0.6, 0.6, -1.0, 0.0, False)
    dec = fsm.step(0.05, 6.0, True, True, [lead_car, seated_driver])
    assert dec.state == STATE_VEHICLE_FOLLOWING
