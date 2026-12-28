"""Repeatable CARLA 0.9.16 scenario definitions for Phase 8 validation."""

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import carla


@dataclass
class ScenarioSpec:
    name: str
    description: str
    duration_s: float
    spawn_index: int = 0
    weather_preset: Optional[str] = None


SCENARIOS: Dict[str, ScenarioSpec] = {
    "urban_lane_following": ScenarioSpec(
        "urban_lane_following", "Clear urban lane following around Town01.", 18.0, spawn_index=0
    ),
    "adaptive_cruise_control": ScenarioSpec(
        "adaptive_cruise_control", "Lead vehicle changes speed; ego follows safely.", 22.0, spawn_index=0
    ),
    "pedestrian_crossing": ScenarioSpec(
        "pedestrian_crossing", "Pedestrian crosses ego path; ego yields and resumes.", 20.0, spawn_index=0
    ),
    "traffic_light": ScenarioSpec(
        "traffic_light", "Traffic light cycles Red -> Green ahead of ego.", 22.0, spawn_index=3
    ),
    "static_obstacle": ScenarioSpec(
        "static_obstacle", "Parked vehicle blocks ego lane; ego avoids or stops.", 22.0, spawn_index=0
    ),
    "lane_changing": ScenarioSpec(
        "lane_changing", "Slow lead car with clear left lane; ego changes lane.", 22.0, spawn_index=0
    ),
    "emergency_braking": ScenarioSpec(
        "emergency_braking", "Sudden obstacle enters close ahead; AEB overrides control.", 14.0, spawn_index=0
    ),
    "adverse_weather": ScenarioSpec(
        "adverse_weather", "Urban driving under heavy rain and reduced visibility.", 18.0, spawn_index=0, weather_preset="HardRainSunset"
    ),
}


def find_ego(world: carla.World, role_name: str = "ego_vehicle") -> Optional[carla.Vehicle]:
    for a in world.get_actors().filter("vehicle.*"):
        if a.attributes.get("role_name") == role_name:
            return a
    return None


def setup_scenario_actors(
    world: carla.World, ego: carla.Vehicle, spec: ScenarioSpec
) -> Tuple[List[carla.Actor], Optional[carla.TrafficLight]]:
    """Place ego, weather, traffic lights, and scenario actors deterministically."""
    carla_map = world.get_map()
    bp_lib = world.get_blueprint_library()
    spawn_points = carla_map.get_spawn_points()
    sp = spawn_points[spec.spawn_index % len(spawn_points)]

    ego.set_target_velocity(carla.Vector3D(0.0, 0.0, 0.0))
    ego.set_target_angular_velocity(carla.Vector3D(0.0, 0.0, 0.0))
    ego.set_transform(sp)

    # Set weather
    if spec.weather_preset and hasattr(carla.WeatherParameters, spec.weather_preset):
        world.set_weather(getattr(carla.WeatherParameters, spec.weather_preset))
    else:
        world.set_weather(carla.WeatherParameters.ClearNoon)

    spawned: List[carla.Actor] = []
    controlled_tl: Optional[carla.TrafficLight] = None

    ego_wp = carla_map.get_waypoint(sp.location, project_to_road=True)
    if ego_wp is None:
        return spawned, controlled_tl

    def wp_ahead(dist_m: float) -> carla.Waypoint:
        cur = ego_wp
        traveled = 0.0
        while traveled < dist_m:
            nxt = cur.next(2.0)
            if not nxt:
                break
            cur = nxt[0]
            traveled += 2.0
        return cur

    if spec.name in ("adaptive_cruise_control", "lane_changing"):
        target_wp = wp_ahead(22.0)
        v_bp = bp_lib.filter("vehicle.audi.a2")[0]
        tf = carla.Transform(target_wp.transform.location + carla.Location(z=0.4), target_wp.transform.rotation)
        npc = world.try_spawn_actor(v_bp, tf)
        if npc is not None:
            spawned.append(npc)

    elif spec.name == "static_obstacle":
        target_wp = wp_ahead(26.0)
        v_bp = bp_lib.filter("vehicle.audi.a2")[0]
        tf = carla.Transform(target_wp.transform.location + carla.Location(z=0.4), target_wp.transform.rotation)
        npc = world.try_spawn_actor(v_bp, tf)
        if npc is not None:
            spawned.append(npc)

    elif spec.name == "pedestrian_crossing":
        target_wp = wp_ahead(22.0)
        right_vec = target_wp.transform.get_right_vector()
        ped_bp = bp_lib.filter("walker.pedestrian.*")[0]
        ped_loc = target_wp.transform.location - right_vec * 3.0 + carla.Location(z=0.6)
        ped_yaw = (target_wp.transform.rotation.yaw + 90.0) % 360.0
        ped = world.try_spawn_actor(ped_bp, carla.Transform(ped_loc, carla.Rotation(yaw=ped_yaw)))
        if ped is not None:
            spawned.append(ped)

    elif spec.name == "traffic_light":
        # Find nearest traffic light ahead and force it RED initially
        fwd = sp.get_forward_vector()
        best_tl = None
        best_d = 90.0
        for tl in world.get_actors().filter("traffic.traffic_light*"):
            delta = tl.get_transform().location - sp.location
            proj = delta.x * fwd.x + delta.y * fwd.y
            lat = abs(-delta.x * fwd.y + delta.y * fwd.x)
            if 10.0 < proj < best_d and lat < 8.0:
                best_d = proj
                best_tl = tl
        if best_tl is not None:
            best_tl.freeze(True)
            best_tl.set_state(carla.TrafficLightState.Red)
            controlled_tl = best_tl

    return spawned, controlled_tl
