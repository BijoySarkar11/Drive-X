from safety_supervisor.supervisor import HazardInput, SafetySupervisor


def test_supervisor_ignores_single_frame_glitch_at_medium_range_and_trips_on_confirmed_hazard():
    sup = SafetySupervisor(min_confirm_frames=2)
    h = HazardInput(1, "car", 0.9, x=8.0, y=0.0, sx=4.0, sy=1.8, vx_rel=-8.0, vy_rel=0.0)
    r1 = sup.evaluate(ego_speed_mps=8.0, steer_angle_rad=0.0, hazards=[h])
    assert not r1.emergency_brake_active

    r2 = sup.evaluate(ego_speed_mps=8.0, steer_angle_rad=0.0, hazards=[h])
    assert r2.emergency_brake_active
    assert r2.collision_risk >= 0.72


def test_supervisor_reverse_ignores_forward_hazard_and_guards_rear():
    sup = SafetySupervisor(min_confirm_frames=2)
    front_h = HazardInput(1, "car", 0.9, x=4.0, y=0.0, sx=4.2, sy=1.9, vx_rel=-2.0, vy_rel=0.0)
    r_rev = sup.evaluate(ego_speed_mps=-1.5, steer_angle_rad=0.0, hazards=[front_h], is_reverse=True)
    assert not r_rev.emergency_brake_active

    rear_h = HazardInput(2, "obstacle", 0.8, x=-4.0, y=0.0, sx=2.0, sy=1.8, vx_rel=1.5, vy_rel=0.0)
    r_rear = sup.evaluate(ego_speed_mps=-1.5, steer_angle_rad=0.0, hazards=[front_h, rear_h], is_reverse=True)
    assert r_rear.emergency_brake_active


def test_supervisor_ignores_wide_bus_in_adjacent_lane():
    sup = SafetySupervisor(min_confirm_frames=2)
    adj_bus = HazardInput(3, "bus", 0.7, x=6.0, y=3.0, sx=8.5, sy=2.8, vx_rel=-4.0, vy_rel=0.0)
    r1 = sup.evaluate(ego_speed_mps=6.0, steer_angle_rad=0.0, hazards=[adj_bus])
    r2 = sup.evaluate(ego_speed_mps=6.0, steer_angle_rad=0.0, hazards=[adj_bus])
    assert not r1.emergency_brake_active
    assert not r2.emergency_brake_active


def test_supervisor_allows_pull_out_around_stopped_left_truck():
    sup = SafetySupervisor(min_confirm_frames=2)
    # Stopped truck at x=5.5, y=+1.1 (gap=1.15m) while ego is steering right (-0.35 rad) to pass in right lane
    truck = HazardInput(4, "truck", 0.9, x=5.5, y=1.1, sx=4.0, sy=2.0, vx_rel=-1.5, vy_rel=0.0)
    r1 = sup.evaluate(ego_speed_mps=1.5, steer_angle_rad=-0.35, hazards=[truck])
    r2 = sup.evaluate(ego_speed_mps=1.5, steer_angle_rad=-0.35, hazards=[truck])
    assert not r1.emergency_brake_active
    assert not r2.emergency_brake_active


def test_supervisor_allows_close_overtake_pull_out_when_actively_passing():
    sup = SafetySupervisor(min_confirm_frames=2)
    # Close stopped car at x=5.0, y=0.0 (gap=0.55m) while overtaking mode is active and steering right
    close_car = HazardInput(5, "car", 0.92, x=5.0, y=0.0, sx=4.2, sy=1.9, vx_rel=-1.2, vy_rel=0.0)
    r1 = sup.evaluate(ego_speed_mps=1.2, steer_angle_rad=-0.35, hazards=[close_car], is_overtaking=True)
    r2 = sup.evaluate(ego_speed_mps=1.2, steer_angle_rad=-0.35, hazards=[close_car], is_overtaking=True)
    assert not r1.emergency_brake_active
    assert not r2.emergency_brake_active


def test_supervisor_prevents_rear_end_on_stopped_taxi_after_curve():
    sup = SafetySupervisor(min_confirm_frames=2)
    # Stopped taxi ~7.5m gap ahead while ego approaches at 7.0 m/s out of curve
    taxi = HazardInput(6, "car", 0.9, x=11.8, y=0.1, sx=4.2, sy=1.9, vx_rel=-7.0, vy_rel=0.0)
    sup.evaluate(ego_speed_mps=7.0, steer_angle_rad=0.04, hazards=[taxi])
    r2 = sup.evaluate(ego_speed_mps=7.0, steer_angle_rad=0.04, hazards=[taxi])
    assert r2.emergency_brake_active
    assert r2.collision_risk >= 0.65
