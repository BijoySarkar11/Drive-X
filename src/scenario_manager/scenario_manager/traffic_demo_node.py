"""Spawns realistic NPC vehicles, cross-traffic, and sidewalk/crossing pedestrians in Town01."""

import math
import random
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import carla
import rclpy
from rclpy.node import Node

from scenario_manager.pedestrian_logic import (
    compute_crossing_step,
    compute_walk_direction,
    is_valid_sidewalk_pair,
    npc_yield_decision_for_pedestrians,
    select_out_of_sight_actor_to_recycle,
)


@dataclass
class _PedestrianEntry:
    walker: carla.Actor
    state: str = "sidewalk_walking"  # crossing | sidewalk_walking
    target_loc: Optional[carla.Location] = None
    sidewalk_wp: Optional[carla.Waypoint] = None
    walk_forward: bool = True
    road_fwd_xy: Tuple[float, float] = (1.0, 0.0)
    start_sim_t: float = 0.0
    last_progress_pos: Tuple[float, float] = (0.0, 0.0)
    last_progress_sim_t: float = 0.0
    walk_speed_mps: float = 1.35
    spawn_sim_t: float = 0.0


class TrafficDemoNode(Node):
    """Populates Town01 with dense NPC vehicles, cross-traffic, and persistent pedestrians."""

    def __init__(self) -> None:
        super().__init__("traffic_demo_node")
        self.declare_parameter("host", "localhost")
        self.declare_parameter("port", 2000)
        self.declare_parameter("num_vehicles", 48)
        self.declare_parameter("num_pedestrians", 20)
        self.declare_parameter("tm_port", 8000)
        self.declare_parameter("intervention_interval_s", 6.5)
        self.declare_parameter("pedestrian_cross_distance_m", 28.0)
        self.declare_parameter("min_recycle_distance_m", 45.0)
        self._relocate_mode = 0
        self._crosswalk_xy: List[Tuple[float, float]] = []

        self._client = carla.Client(
            str(self.get_parameter("host").value),
            int(self.get_parameter("port").value),
        )
        self._client.set_timeout(15.0)
        self._world: Optional[carla.World] = None
        self._ego: Optional[carla.Vehicle] = None
        self._npc_vehicles: List[carla.Actor] = []
        self._npc_drivers: Dict[int, carla.Actor] = {}
        self._npc_driver_ids: set = set()
        self._post_curve_green_tls: List[carla.TrafficLight] = []
        self._post_curve_red_tls: List[carla.TrafficLight] = []
        self._last_tuned_tl_id: Optional[int] = None
        self._pending_relocations: List[Tuple[carla.Actor, carla.Transform, float, float, bool]] = []
        self._pedestrians: List[_PedestrianEntry] = []
        self._paused_vehicles: Dict[int, float] = {}  # actor_id -> resume_sim_t
        self._npc_base_speed_diff: Dict[int, float] = {}
        self._npc_yield_stopped: set = set()
        self._npc_hard_braked: set = set()
        self._crosser_active = False
        self._last_intervention_sim_t = 0.0
        self._last_traffic_check_sim_t = 0.0
        self._next_event_type = 1  # start with zebra crossing pedestrian, then alternate with lead vehicle
        self._relocate_oncoming_next = False
        self._spawned = False

        self.create_timer(0.05, self._on_timer)
        self.get_logger().info("traffic_demo_node waiting for ego_vehicle...")

    def _find_ego(self, world: carla.World) -> Optional[carla.Vehicle]:
        for a in world.get_actors().filter("vehicle.*"):
            if a.attributes.get("role_name") == "ego_vehicle":
                return a
        return None

    def _get_sim_time(self) -> float:
        return float(self._world.get_snapshot().timestamp.elapsed_seconds)

    def _destroy_pedestrian_entry(self, entry: _PedestrianEntry) -> None:
        try:
            if entry.walker.is_alive:
                entry.walker.destroy()
        except Exception:
            pass

    def _cleanup_stale_npcs(self, world: carla.World) -> None:
        """Remove leftover autopilot/walker actors from previous crashed runs (never ego)."""
        for ctrl in world.get_actors().filter("controller.ai.walker"):
            try:
                ctrl.stop()
                ctrl.destroy()
            except Exception:
                pass
        for ped in world.get_actors().filter("walker.pedestrian.*"):
            try:
                ped.destroy()
            except Exception:
                pass
        for veh in world.get_actors().filter("vehicle.*"):
            if veh.attributes.get("role_name") == "autopilot":
                try:
                    veh.destroy()
                except Exception:
                    pass

    def _four_wheel_blueprints(self, bp_lib: carla.BlueprintLibrary) -> List[carla.ActorBlueprint]:
        excluded = ("fusorosa", "firetruck", "ambulance", "carlacola", "t2")
        cars = [
            bp for bp in bp_lib.filter("vehicle.*")
            if bp.has_attribute("number_of_wheels")
            and bp.get_attribute("number_of_wheels").as_int() == 4
            and not any(ex in bp.id for ex in excluded)
        ]
        return cars or [
            bp for bp in bp_lib.filter("vehicle.*")
            if bp.has_attribute("number_of_wheels") and bp.get_attribute("number_of_wheels").as_int() == 4
        ]

    def _configure_npc_tm(
        self, tm: carla.TrafficManager, veh: carla.Actor, speed_diff: float, auto_lc: bool
    ) -> None:
        """Enforce strict traffic-signal and stop-sign obedience while ignoring cabin driver walkers."""
        self._npc_base_speed_diff[veh.id] = float(speed_diff)
        try:
            tm.vehicle_percentage_speed_difference(veh, float(speed_diff))
            tm.auto_lane_change(veh, False)
            tm.ignore_lights_percentage(veh, 0.0)
            tm.ignore_signs_percentage(veh, 0.0)
            # Ignore walkers inside TM because every NPC carries a non-colliding seated npc_driver walker;
            # real road/crosswalk pedestrians are enforced directly via _enforce_npc_safety().
            tm.ignore_walkers_percentage(veh, 100.0)
            tm.ignore_vehicles_percentage(veh, 0.0)
            tm.distance_to_leading_vehicle(veh, 7.5)
        except Exception:
            pass

    def _spawn_vehicle_batch(
        self, spawn_points: List[carla.Transform], tm: carla.TrafficManager
    ) -> List[carla.Actor]:
        world = self._world
        blueprints = self._four_wheel_blueprints(world.get_blueprint_library())
        if not blueprints or not spawn_points:
            return []
        batch = []
        for sp in spawn_points:
            bp = random.choice(blueprints)
            bp.set_attribute("role_name", "autopilot")
            if bp.has_attribute("color"):
                bp.set_attribute("color", random.choice(bp.get_attribute("color").recommended_values))
            batch.append(
                carla.command.SpawnActor(bp, sp).then(
                    carla.command.SetAutopilot(carla.command.FutureActor, True, tm.get_port())
                )
            )
        responses = self._client.apply_batch_sync(batch, False)
        ids = [r.actor_id for r in responses if not r.error]
        actors = list(world.get_actors(ids))
        for veh in actors:
            self._configure_npc_tm(
                tm, veh, random.choice([30.0, 38.0, 45.0, 52.0]), auto_lc=True
            )
        return actors

    def _spawn_traffic(self) -> None:
        world = self._world
        self._cleanup_stale_npcs(world)

        tm = self._client.get_trafficmanager(int(self.get_parameter("tm_port").value))
        try:
            tm.set_global_distance_to_leading_vehicle(5.5)
        except Exception:
            pass
        # TrafficManager synchronous mode is owned by carla_bridge_node (which calls world.tick()).

        carla_map = world.get_map()
        ego_loc = self._ego.get_transform().location

        # Place initial slower lead & oncoming vehicles ahead on ego's forward road
        lead_pts: List[carla.Transform] = []
        oncoming_pts: List[carla.Transform] = []
        ego_wp = carla_map.get_waypoint(ego_loc, project_to_road=True)
        if ego_wp is not None:
            cur = ego_wp
            traveled = 0.0
            targets = [27.0, 62.0, 84.0]
            t_idx = 0
            while traveled < 115.0 and t_idx < len(targets):
                nxt = cur.next(2.0)
                if not nxt:
                    break
                cur = nxt[0]
                traveled += 2.0
                if traveled >= targets[t_idx] and not cur.is_junction:
                    lead_pts.append(
                        carla.Transform(cur.transform.location + carla.Location(z=0.35), cur.transform.rotation)
                    )
                    if len(oncoming_pts) < 2 and traveled >= 70.0:
                        hop = cur
                        for _ in range(4):
                            lw = hop.get_left_lane()
                            if lw is None:
                                break
                            if lw.lane_type == carla.LaneType.Driving and lw.lane_id * cur.lane_id < 0:
                                oncoming_pts.append(
                                    carla.Transform(
                                        lw.transform.location + carla.Location(z=0.35), lw.transform.rotation
                                    )
                                )
                                break
                            hop = lw
                    t_idx += 1

        all_pts = [
            sp for sp in carla_map.get_spawn_points()
            if sp.location.distance(ego_loc) > 24.0
            and all(sp.location.distance(lp.location) > 10.0 for lp in lead_pts + oncoming_pts)
        ]
        ego_fwd = self._ego.get_transform().get_forward_vector()
        fwd_pts = [
            sp for sp in all_pts
            if sp.location.distance(ego_loc) <= 160.0
            and ((sp.location.x - ego_loc.x) * ego_fwd.x + (sp.location.y - ego_loc.y) * ego_fwd.y) >= 15.0
        ]
        near_pts = [sp for sp in all_pts if sp.location.distance(ego_loc) <= 160.0 and sp not in fwd_pts]
        far_pts = [sp for sp in all_pts if sp.location.distance(ego_loc) > 160.0]
        random.shuffle(fwd_pts)
        random.shuffle(near_pts)
        random.shuffle(far_pts)

        num_v = int(self.get_parameter("num_vehicles").value)
        lead_actors = self._spawn_vehicle_batch(lead_pts, tm)
        for veh in lead_actors:
            self._configure_npc_tm(
                tm, veh, random.choice([25.0, 32.0, 38.0]), auto_lc=True
            )
        oncoming_actors = self._spawn_vehicle_batch(oncoming_pts, tm)
        rest_pts = (fwd_pts + near_pts + far_pts)[: max(0, num_v - len(lead_actors) - len(oncoming_actors))]
        self._npc_vehicles = lead_actors + oncoming_actors + self._spawn_vehicle_batch(rest_pts, tm)
        self._spawn_npc_drivers(world)
        self._spawn_ambient_pedestrians(world, ego_loc)
        try:
            pts = list(carla_map.get_crosswalks())
            cw_pts: List[Tuple[float, float]] = [(loc.x, loc.y) for loc in pts]
            for i in range(len(pts) - 1):
                dx = pts[i + 1].x - pts[i].x
                dy = pts[i + 1].y - pts[i].y
                if math.hypot(dx, dy) <= 26.0:
                    for frac in (0.25, 0.5, 0.75):
                        cw_pts.append((pts[i].x + frac * dx, pts[i].y + frac * dy))
            self._crosswalk_xy = cw_pts
        except Exception:
            self._crosswalk_xy = []

        sim_t = self._get_sim_time()
        self._setup_post_curve_green_signal(world, carla_map)
        self._spawned = True
        self._last_intervention_sim_t = sim_t - 8.0
        self._startup_sim_t = sim_t
        self._last_traffic_check_sim_t = sim_t
        town_name = world.get_map().name.split("/")[-1]
        self.get_logger().info(
            f"Spawned {len(self._npc_vehicles)} NPC vehicles ({len(self._npc_drivers)} with seated drivers) "
            f"and {len(self._pedestrians)} sidewalk pedestrians in {town_name}."
        )

    def _spawn_npc_drivers(self, world: carla.World) -> None:
        """Seat a non-colliding human driver inside each NPC vehicle (never inside ego)."""
        bp_lib = world.get_blueprint_library()
        ped_bps = [
            bp for bp in bp_lib.filter("walker.pedestrian.*")
            if all(k not in bp.id for k in ("0009", "0010", "0011", "0012", "0013", "0014"))
        ] or list(bp_lib.filter("walker.pedestrian.*"))
        if not ped_bps or not self._npc_vehicles:
            return

        batch = []
        veh_list: List[carla.Actor] = []
        for veh in self._npc_vehicles:
            if not veh.is_alive:
                continue
            bp = random.choice(ped_bps)
            if bp.has_attribute("is_invincible"):
                bp.set_attribute("is_invincible", "true")
            if bp.has_attribute("role_name"):
                bp.set_attribute("role_name", f"npc_driver:{veh.id}")
            vtf = veh.get_transform()
            batch.append(
                carla.command.SpawnActor(
                    bp, carla.Transform(vtf.location + carla.Location(z=5.0), vtf.rotation)
                )
            )
            veh_list.append(veh)

        if not batch:
            return
        responses = self._client.apply_batch_sync(batch, False)
        ids = [r.actor_id for r in responses if not r.error]
        walkers = {w.id: w for w in world.get_actors(ids)}
        seat_cmds = []
        for veh, r in zip(veh_list, responses):
            if r.error:
                continue
            wk = walkers.get(r.actor_id)
            if wk is None:
                continue
            try:
                wk.set_collisions(False)
                wk.set_enable_gravity(False)
                wk.set_simulate_physics(False)
                bones = wk.get_bones()
                new_bones = []
                for bt in bones.bone_transforms:
                    loc = bt.relative.location
                    rot = bt.relative.rotation
                    if "thigh__" in bt.name:
                        rot = carla.Rotation(pitch=rot.pitch, yaw=rot.yaw + 90.0, roll=rot.roll)
                    elif "leg__" in bt.name:
                        rot = carla.Rotation(pitch=rot.pitch, yaw=rot.yaw - 90.0, roll=rot.roll)
                    elif "arm__" in bt.name:
                        rot = carla.Rotation(pitch=rot.pitch, yaw=rot.yaw + 45.0, roll=rot.roll)
                    new_bones.append((bt.name, carla.Transform(loc, rot)))
                wk.set_bones(carla.WalkerBoneControlIn(new_bones))
                wk.blend_pose(1.0)
                vtf = veh.get_transform()
                fn, rn, un = vtf.get_forward_vector(), vtf.get_right_vector(), vtf.get_up_vector()
                drv_loc = vtf.location + fn * 0.05 - rn * 0.35 + un * 0.14
                seat_cmds.append(
                    carla.command.ApplyTransform(wk.id, carla.Transform(drv_loc, vtf.rotation))
                )
                self._npc_drivers[veh.id] = wk
                self._npc_driver_ids.add(wk.id)
            except Exception:
                try:
                    wk.destroy()
                except Exception:
                    pass
        if seat_cmds:
            try:
                self._client.apply_batch(seat_cmds)
            except Exception:
                pass

    def _spawn_ambient_pedestrians(self, world: carla.World, ego_loc: carla.Location) -> None:
        """Spawn pedestrians directly on OpenDRIVE Sidewalk waypoints (pure Waypoint+WalkerControl)."""
        num_p = max(0, int(self.get_parameter("num_pedestrians").value))
        if num_p == 0:
            return
        carla_map = world.get_map()
        bp_lib = world.get_blueprint_library()
        ped_bps = [
            bp for bp in bp_lib.filter("walker.pedestrian.*")
            if int(bp.id.split(".")[-1]) <= 25
        ] or list(bp_lib.filter("walker.pedestrian.*"))
        if not ped_bps:
            return

        spawn_pts = list(carla_map.get_spawn_points())
        spawn_pts.sort(key=lambda sp: sp.location.distance(ego_loc))
        near_road = [sp for sp in spawn_pts if 20.0 <= sp.location.distance(ego_loc) <= 130.0]
        far_road = [sp for sp in spawn_pts if sp.location.distance(ego_loc) > 130.0]
        random.shuffle(near_road)
        random.shuffle(far_road)

        sw_waypoints: List[carla.Waypoint] = []
        # Mix nearby and distant sidewalks so crossings can reuse far out-of-sight pedestrians
        half = max(1, num_p // 2)
        for sp in near_road[:half] + far_road + near_road[half:]:
            if len(sw_waypoints) >= num_p:
                break
            sw = carla_map.get_waypoint(sp.location, project_to_road=True, lane_type=carla.LaneType.Sidewalk)
            if sw is None:
                continue
            loc = sw.transform.location
            if loc.distance(ego_loc) < 20.0:
                continue
            if any(loc.distance(prev.transform.location) < 6.0 for prev in sw_waypoints):
                continue
            sw_waypoints.append(sw)

        for sw in sw_waypoints:
            bp = random.choice(ped_bps)
            if bp.has_attribute("is_invincible"):
                bp.set_attribute("is_invincible", "false")
            tf = carla.Transform(
                sw.transform.location + carla.Location(z=1.0),
                carla.Rotation(yaw=sw.transform.rotation.yaw),
            )
            walker = world.try_spawn_actor(bp, tf)
            if walker is None:
                continue
            walk_fwd = random.choice([True, False])
            nxt = sw.next(2.5) if walk_fwd else sw.previous(2.5)
            next_wp = nxt[0] if nxt else sw
            self._pedestrians.append(
                _PedestrianEntry(
                    walker=walker,
                    state="sidewalk_walking",
                    sidewalk_wp=next_wp,
                    walk_forward=walk_fwd,
                    walk_speed_mps=random.uniform(1.1, 1.5),
                    spawn_sim_t=self._get_sim_time(),
                )
            )

    def _find_crossing_sidewalks(
        self, carla_map: carla.Map, road_wp: carla.Waypoint
    ) -> Optional[Tuple[carla.Waypoint, carla.Waypoint]]:
        """Locate matching right-side and left-side Sidewalk waypoints across the road."""
        right_sw: Optional[carla.Waypoint] = None
        hop = road_wp
        for _ in range(6):
            nxt_r = hop.get_right_lane()
            if nxt_r is None:
                break
            if nxt_r.lane_type == carla.LaneType.Sidewalk:
                right_sw = nxt_r
                break
            hop = nxt_r

        left_sw: Optional[carla.Waypoint] = None
        hop = road_wp
        for _ in range(8):
            if hop.lane_id * road_wp.lane_id < 0:
                nxt_l = hop.get_right_lane()
            else:
                nxt_l = hop.get_left_lane()
            if nxt_l is None:
                break
            if nxt_l.lane_type == carla.LaneType.Sidewalk:
                left_sw = nxt_l
                break
            hop = nxt_l

        cur_loc = road_wp.transform.location
        right_vec = road_wp.transform.get_right_vector()
        if right_sw is None:
            for d_off in range(2, 15):
                cand = carla_map.get_waypoint(
                    cur_loc + right_vec * float(d_off), project_to_road=False, lane_type=carla.LaneType.Sidewalk
                )
                if cand is not None:
                    right_sw = cand
                    break
            if right_sw is None:
                right_sw = carla_map.get_waypoint(
                    cur_loc + right_vec * 5.0, project_to_road=True, lane_type=carla.LaneType.Sidewalk
                )
        if left_sw is None:
            for d_off in range(3, 25):
                cand = carla_map.get_waypoint(
                    cur_loc - right_vec * float(d_off), project_to_road=False, lane_type=carla.LaneType.Sidewalk
                )
                if cand is not None:
                    left_sw = cand
                    break
            if left_sw is None:
                left_sw = carla_map.get_waypoint(
                    cur_loc - right_vec * 14.0, project_to_road=True, lane_type=carla.LaneType.Sidewalk
                )

        if right_sw is None or left_sw is None:
            return None

        rloc = right_sw.transform.location
        lloc = left_sw.transform.location
        if abs(rloc.z - cur_loc.z) > 1.5 or abs(lloc.z - cur_loc.z) > 1.5:
            return None

        if not is_valid_sidewalk_pair(
            (cur_loc.x, cur_loc.y),
            (right_vec.x, right_vec.y),
            (rloc.x, rloc.y),
            (lloc.x, lloc.y),
            min_right_m=1.2,
            min_left_m=1.5,
        ):
            return None
        return right_sw, left_sw

    def _is_clear_of_vehicles(self, loc: carla.Location, min_dist_m: float = 5.0) -> bool:
        if self._ego is not None and self._ego.is_alive:
            if self._ego.get_location().distance(loc) < min_dist_m:
                return False
        for veh in self._npc_vehicles:
            try:
                if veh.is_alive and veh.get_location().distance(loc) < min_dist_m:
                    return False
            except Exception:
                continue
        return True

    def _is_crosswalk_safe_for_pedestrian(self, loc: carla.Location) -> bool:
        """Keep pedestrians >=20m from ego and out of fast oncoming/approaching NPC paths."""
        if self._ego is not None and self._ego.is_alive:
            if self._ego.get_location().distance(loc) < 16.0:
                return False
        for veh in self._npc_vehicles:
            try:
                if not veh.is_alive:
                    continue
                vloc = veh.get_location()
                dist = vloc.distance(loc)
                vfwd = veh.get_transform().get_forward_vector()
                dx_l, dy_l = loc.x - vloc.x, loc.y - vloc.y
                fwd_to_loc = dx_l * vfwd.x + dy_l * vfwd.y
                lat_to_loc = abs(-dx_l * vfwd.y + dy_l * vfwd.x)
                if dist < 4.5 or (dist < 8.5 and fwd_to_loc > -1.0):
                    return False
                if dist < 19.0:
                    vel = veh.get_velocity()
                    spd = math.hypot(vel.x, vel.y)
                    if spd > 1.0 and fwd_to_loc > -1.0 and lat_to_loc <= 3.5:
                        return False
            except Exception:
                continue
        return True

    def _select_reusable_pedestrian(self) -> Optional[_PedestrianEntry]:
        """Pick an existing idle pedestrian far out of ego sight (never spawn/destroy mid-run)."""
        if not self._pedestrians:
            self._ped_diag = "peds=0"
            return None
        ego_tf = self._ego.get_transform()
        ego_loc = ego_tf.location
        ego_fwd = ego_tf.get_forward_vector()
        min_dist = float(self.get_parameter("min_recycle_distance_m").value)

        candidates: List[Tuple[int, float, float, bool]] = []
        best_behind: Optional[Tuple[float, int]] = None
        max_d = 0.0
        for idx, entry in enumerate(self._pedestrians):
            if not entry.walker.is_alive or entry.state == "crossing":
                continue
            loc = entry.walker.get_location()
            dx, dy = loc.x - ego_loc.x, loc.y - ego_loc.y
            d = math.hypot(dx, dy)
            fwd = dx * ego_fwd.x + dy * ego_fwd.y
            max_d = max(max_d, d)
            if fwd < -18.0 and d >= 25.0:
                if best_behind is None or d > best_behind[0]:
                    best_behind = (d, idx)
            candidates.append((idx, loc.x, loc.y, False))

        vic_idx = select_out_of_sight_actor_to_recycle(
            (ego_loc.x, ego_loc.y),
            (ego_fwd.x, ego_fwd.y),
            candidates,
            min_recycle_dist_m=min_dist,
        )
        if vic_idx is not None:
            return self._pedestrians[vic_idx]
        if best_behind is not None:
            return self._pedestrians[best_behind[1]]
        self._ped_diag = f"peds={len(self._pedestrians)} alive={len(candidates)} max_d={max_d:.1f}m need={min_dist:.0f}m"
        return None

    def _is_zebra_crossing_wp(self, wp: carla.Waypoint) -> bool:
        """Return True if wp is right on an OpenDRIVE crosswalk or junction boundary zebra crossing."""
        wloc = wp.transform.location
        for cx, cy in self._crosswalk_xy:
            if math.hypot(wloc.x - cx, wloc.y - cy) <= 5.5:
                return True
        if not wp.is_junction:
            nxt = wp.next(3.0)
            prv = wp.previous(3.0)
            if (nxt and nxt[0].is_junction) or (prv and prv[0].is_junction):
                return True
        return False

    def _trigger_pedestrian_crossing(self, sim_t: float, ego_speed: float = 2.0) -> bool:
        world = self._world
        ego_tf = self._ego.get_transform()
        carla_map = world.get_map()
        wp = carla_map.get_waypoint(ego_tf.location, project_to_road=True)
        if wp is None:
            return False

        entry = self._select_reusable_pedestrian()
        if entry is None or not entry.walker.is_alive:
            if (sim_t - getattr(self, "_last_ped_skip_t", 0.0)) >= 5.0:
                self._last_ped_skip_t = sim_t
                self.get_logger().info(f"[PedSkip] {getattr(self, '_ped_diag', 'no_entry')}")
            return False

        dist_ahead = float(self.get_parameter("pedestrian_cross_distance_m").value)
        min_d = 21.0 if ego_speed <= 2.5 else max(21.0, 18.0 + 1.2 * ego_speed)
        cur = wp
        traveled = 0.0
        zebra_pick = None
        selected = None
        fallback = None
        while traveled < 78.0:
            nxt = cur.next(2.0)
            if not nxt:
                break
            cur = nxt[0]
            traveled += 2.0
            if traveled < min_d or cur.is_junction:
                continue
            sidewalks = self._find_crossing_sidewalks(carla_map, cur)
            if sidewalks is None:
                continue
            right_sw, left_sw = sidewalks
            start_loc = right_sw.transform.location + carla.Location(z=1.0)
            target_loc = left_sw.transform.location
            corridor_clear = True
            for frac in (0.0, 0.25, 0.5, 0.75, 1.0):
                probe = carla.Location(
                    x=start_loc.x + frac * (target_loc.x - start_loc.x),
                    y=start_loc.y + frac * (target_loc.y - start_loc.y),
                    z=cur.transform.location.z,
                )
                if not self._is_crosswalk_safe_for_pedestrian(probe):
                    corridor_clear = False
                    break
            if not corridor_clear:
                continue
            is_zebra = self._is_zebra_crossing_wp(cur)
            cand_tuple = (cur, right_sw, left_sw, start_loc, target_loc, traveled, is_zebra)
            if is_zebra and min_d <= traveled <= 72.0:
                if zebra_pick is None or abs(traveled - dist_ahead) < abs(zebra_pick[5] - dist_ahead):
                    zebra_pick = cand_tuple
            nxt_p = cur.next(4.0)
            if nxt_p and not nxt_p[0].is_junction:
                if traveled >= dist_ahead and selected is None:
                    selected = cand_tuple
                elif fallback is None and traveled >= min_d:
                    fallback = cand_tuple

        picked = zebra_pick or selected or fallback
        if picked is None:
            if (sim_t - getattr(self, "_last_ped_skip_t", 0.0)) >= 5.0:
                self._last_ped_skip_t = sim_t
                self.get_logger().info(f"[PedSkip] no valid crosswalk/sidewalk pair in [{min_d:.0f}..78]m (speed={ego_speed:.1f})")
            return False
        cur, right_sw, left_sw, start_loc, target_loc, actual_d, is_zebra = picked

        ux, uy, _ = compute_walk_direction((start_loc.x, start_loc.y), (target_loc.x, target_loc.y))
        cross_yaw = math.degrees(math.atan2(uy, ux)) % 360.0
        entry.walker.set_transform(carla.Transform(start_loc, carla.Rotation(yaw=cross_yaw)))
        entry.state = "crossing"
        entry.target_loc = target_loc
        entry.sidewalk_wp = left_sw
        entry.walk_forward = random.choice([True, False])
        cur_fwd = cur.transform.get_forward_vector()
        entry.road_fwd_xy = (cur_fwd.x, cur_fwd.y)
        entry.start_sim_t = sim_t
        entry.last_progress_pos = (start_loc.x, start_loc.y)
        entry.last_progress_sim_t = sim_t
        entry.walk_speed_mps = 1.4

        self._crosser_active = True
        self._last_intervention_sim_t = sim_t
        kind = "zebra crossing" if is_zebra else "sidewalk"
        self.get_logger().info(f"Pedestrian stepping onto {kind} ~{actual_d:.0f} m ahead of ego.")
        return True

    def _trigger_vehicle_interaction(self, sim_t: float) -> bool:
        """Temporarily pause an existing NPC vehicle ahead so ego decides to pass in the adjacent lane."""
        ego_tf = self._ego.get_transform()
        ego_loc = ego_tf.location
        ego_fwd = ego_tf.get_forward_vector()
        tm = self._client.get_trafficmanager(int(self.get_parameter("tm_port").value))

        carla_map = self._world.get_map()
        best_lead: Optional[Tuple[float, carla.Actor]] = None
        for veh in self._npc_vehicles:
            if not veh.is_alive or veh.id in self._paused_vehicles:
                continue
            vloc = veh.get_location()
            dx = vloc.x - ego_loc.x
            dy = vloc.y - ego_loc.y
            fwd = dx * ego_fwd.x + dy * ego_fwd.y
            lat = abs(-dx * ego_fwd.y + dy * ego_fwd.x)
            if 18.0 <= fwd <= 62.0 and lat <= 3.6:
                v_wp = carla_map.get_waypoint(vloc, project_to_road=False)
                if v_wp is not None and v_wp.is_junction:
                    continue
                vfwd = veh.get_transform().get_forward_vector()
                tailgated = any(
                    other.id != veh.id
                    and other.is_alive
                    and 0.5 <= ((vloc.x - other.get_location().x) * vfwd.x + (vloc.y - other.get_location().y) * vfwd.y) <= 14.0
                    and abs(-(vloc.x - other.get_location().x) * vfwd.y + (vloc.y - other.get_location().y) * vfwd.x) <= 2.0
                    for other in self._npc_vehicles + ([self._ego] if self._ego is not None else [])
                )
                if tailgated:
                    continue
                if best_lead is None or fwd < best_lead[0]:
                    best_lead = (fwd, veh)

        if best_lead is not None:
            fwd_dist, veh = best_lead
            # Avoid holding a lead car right at a green intersection or right at simulation start
            if (sim_t - getattr(self, "_startup_sim_t", sim_t)) < 12.0:
                return False
            if veh.is_at_traffic_light():
                return False
            tm.vehicle_percentage_speed_difference(veh, 100.0)
            self._paused_vehicles[veh.id] = sim_t + 7.5
            self._last_intervention_sim_t = sim_t
            self.get_logger().info(
                f"Lead NPC car stopping ~{fwd_dist:.0f} m ahead (ego can follow or pass in adjacent lane)."
            )
            return True
        return False

    def _flush_pending_relocations(self, sim_t: float) -> None:
        if not self._pending_relocations:
            return
        tm = self._client.get_trafficmanager(int(self.get_parameter("tm_port").value))
        tm_port = tm.get_port()
        remaining: List[Tuple[carla.Actor, carla.Transform, float, float, bool]] = []
        for veh, tf, exec_t, speed_diff, auto_lc in self._pending_relocations:
            if not veh.is_alive:
                continue
            if sim_t >= exec_t:
                try:
                    veh.set_target_velocity(carla.Vector3D(0.0, 0.0, 0.0))
                    veh.set_transform(tf)
                    fwd = tf.get_forward_vector()
                    veh.set_target_velocity(carla.Vector3D(fwd.x * 4.0, fwd.y * 4.0, 0.0))
                    veh.set_autopilot(True, tm_port)
                    self._configure_npc_tm(tm, veh, speed_diff, auto_lc)
                    wk = self._npc_drivers.get(veh.id)
                    if wk is not None and wk.is_alive:
                        fn, rn, un = tf.get_forward_vector(), tf.get_right_vector(), tf.get_up_vector()
                        wk.set_transform(carla.Transform(tf.location + fn * 0.05 - rn * 0.35 + un * 0.14, tf.rotation))
                except Exception:
                    pass
            else:
                remaining.append((veh, tf, exec_t, speed_diff, auto_lc))
        self._pending_relocations = remaining

    def _keep_traffic_in_front(self, sim_t: float) -> None:
        """Ensure slower lead, oncoming, and cross-traffic vehicles regularly appear far down road ahead of ego."""
        if (sim_t - self._last_traffic_check_sim_t) < 1.2 or self._pending_relocations:
            return
        self._last_traffic_check_sim_t = sim_t

        carla_map = self._world.get_map()
        ego_tf = self._ego.get_transform()
        ego_loc = ego_tf.location
        ego_fwd = ego_tf.get_forward_vector()
        ego_wp = carla_map.get_waypoint(ego_loc, project_to_road=True)

        ahead_road = 0
        same_lane_ahead = 0
        busy_ids = {v.id for v, _, _, _, _ in self._pending_relocations}
        candidates: List[Tuple[int, float, float, bool]] = []
        for idx, veh in enumerate(self._npc_vehicles):
            if not veh.is_alive:
                continue
            loc = veh.get_location()
            dx, dy = loc.x - ego_loc.x, loc.y - ego_loc.y
            fwd = dx * ego_fwd.x + dy * ego_fwd.y
            lat = abs(-dx * ego_fwd.y + dy * ego_fwd.x)
            dist = math.hypot(dx, dy)
            if 6.0 <= dist <= 75.0 and fwd >= 4.0 and lat <= 12.0:
                v_wp = carla_map.get_waypoint(loc, project_to_road=False)
                if ego_wp is not None and v_wp is not None and v_wp.road_id == ego_wp.road_id:
                    ahead_road += 1
                    if v_wp.lane_id == ego_wp.lane_id and dist <= 65.0:
                        same_lane_ahead += 1
                elif lat <= 8.0:
                    ahead_road += 1
                    if lat <= 1.65 and dist <= 65.0:
                        same_lane_ahead += 1
            is_busy = (veh.id in self._paused_vehicles) or (veh.id in busy_ids)
            candidates.append((idx, loc.x, loc.y, is_busy))

        if same_lane_ahead >= 2 and ahead_road >= 5:
            return

        vic_idx = select_out_of_sight_actor_to_recycle(
            (ego_loc.x, ego_loc.y),
            (ego_fwd.x, ego_fwd.y),
            candidates,
            min_recycle_dist_m=120.0,
        )
        if vic_idx is None or ego_wp is None:
            return

        # Place relocated NPCs >= 82 m ahead down the road so they enter view naturally without pop-ins
        mode = self._relocate_mode % 3
        self._relocate_mode += 1
        if same_lane_ahead == 0:
            mode = 0

        min_d = 90.0 if mode == 1 else 82.0
        cur = ego_wp
        traveled = 0.0
        chosen_wp: Optional[carla.Waypoint] = None
        upcoming_junc_wp: Optional[carla.Waypoint] = None
        while traveled < 135.0:
            nxt = cur.next(2.0)
            if not nxt:
                break
            cur = nxt[0]
            traveled += 2.0
            if upcoming_junc_wp is None and 35.0 <= traveled <= 95.0 and cur.is_junction:
                upcoming_junc_wp = cur
            if traveled >= min_d and not cur.is_junction and ego_loc.distance(cur.transform.location) >= 82.0:
                chosen_wp = cur
                break
        if chosen_wp is None:
            return

        spawn_wp = chosen_wp
        speed_diff = random.choice([45.0, 55.0])
        auto_lc = False
        if mode == 1:
            # Opposing-lane oncoming vehicle driving toward ego
            hop = chosen_wp
            for _ in range(4):
                lw = hop.get_left_lane()
                if lw is None:
                    break
                if lw.lane_type == carla.LaneType.Driving and lw.lane_id * chosen_wp.lane_id < 0:
                    spawn_wp = lw
                    speed_diff = 30.0
                    auto_lc = True
                    break
                hop = lw
        elif mode == 2 and upcoming_junc_wp is not None:
            # Cross-traffic vehicle approaching an upcoming junction >= 82 m from ego
            junc = upcoming_junc_wp.get_junction()
            if junc is not None:
                for entry_wp, _ in junc.get_waypoints(carla.LaneType.Driving):
                    back = entry_wp.previous(38.0)
                    if back and ego_loc.distance(back[0].transform.location) >= 82.0:
                        if back[0].road_id != ego_wp.road_id:
                            spawn_wp = back[0]
                            speed_diff = 30.0
                            auto_lc = False
                            break

        tf = carla.Transform(spawn_wp.transform.location + carla.Location(z=0.35), spawn_wp.transform.rotation)
        if ego_loc.distance(tf.location) < 82.0 or not self._is_clear_of_vehicles(tf.location, min_dist_m=12.0):
            return

        veh = self._npc_vehicles[vic_idx]
        tm_port = int(self.get_parameter("tm_port").value)
        try:
            veh.set_autopilot(False, tm_port)
            self._pending_relocations.append((veh, tf, sim_t + 0.4, speed_diff, auto_lc))
        except Exception:
            pass

    def _update_paused_vehicles(self, sim_t: float) -> None:
        if not self._paused_vehicles:
            return
        tm = self._client.get_trafficmanager(int(self.get_parameter("tm_port").value))
        to_resume = [vid for vid, resume_t in self._paused_vehicles.items() if sim_t >= resume_t]
        for vid in to_resume:
            self._paused_vehicles.pop(vid, None)
            for veh in self._npc_vehicles:
                if veh.is_alive and veh.id == vid:
                    try:
                        tm.vehicle_percentage_speed_difference(
                            veh, self._npc_base_speed_diff.get(veh.id, 25.0)
                        )
                    except Exception:
                        pass
                    break

    def _setup_post_curve_green_signal(self, world: carla.World, carla_map: carla.Map) -> None:
        """Keep ONLY the post-curve intersection approach light green so cross-traffic holds."""
        self._post_curve_green_tls = []
        self._post_curve_red_tls = []
        if self._ego is None or not self._ego.is_alive:
            return
        cur = carla_map.get_waypoint(self._ego.get_location(), lane_type=carla.LaneType.Driving)
        if cur is None:
            return

        seen_first_junc = False
        in_junc = bool(cur.is_junction)
        target_tl = None
        for step_idx in range(1, 75):
            nxts = cur.next(3.0)
            if not nxts:
                break
            if len(nxts) == 1:
                cur = nxts[0]
            else:
                cf = cur.transform.get_forward_vector()
                cur = max(
                    nxts,
                    key=lambda w: cf.x * w.transform.get_forward_vector().x
                    + cf.y * w.transform.get_forward_vector().y,
                )
            if cur.is_junction:
                in_junc = True
            elif in_junc:
                in_junc = False
                seen_first_junc = True

            if seen_first_junc and step_idx * 3.0 >= 90.0:
                tls = world.get_traffic_lights_from_waypoint(cur, 18.0)
                if tls:
                    target_tl = tls[0]
                    break

        if target_tl is None:
            return

        tf = target_tl.get_transform().get_forward_vector()
        for peer in target_tl.get_group_traffic_lights():
            pf = peer.get_transform().get_forward_vector()
            dot = tf.x * pf.x + tf.y * pf.y
            if peer.id == target_tl.id or dot >= 0.70:
                self._post_curve_green_tls.append(peer)
            else:
                self._post_curve_red_tls.append(peer)

        self._apply_post_curve_signal_override(initial=True)
        # Keep cross-street phases brief (~4.5s) while giving ego's active approach 14.0s green
        # so red waits stay short (~19.5s) and ego always clears the intersection cleanly on green.
        protected_ids = {tl.id for tl in self._post_curve_green_tls + self._post_curve_red_tls}
        for tl in world.get_actors().filter("traffic.traffic_light"):
            if tl.id in protected_ids:
                continue
            try:
                tl.set_green_time(4.5)
                tl.set_yellow_time(2.0)
                tl.set_red_time(1.5)
            except Exception:
                pass
        self._last_tuned_tl_id = None
        self.get_logger().info(
            f"Locked post-curve signal tl_id={target_tl.id} ALWAYS GREEN "
            f"(green_peers={len(self._post_curve_green_tls)}, red_peers={len(self._post_curve_red_tls)}); "
            "other signals use 14.0s ego green / 4.5s cross-street phases."
        )

    def _tune_upcoming_signal_cycle(self, carla_map: carla.Map, ego_loc: carla.Location) -> None:
        """Give ego's upcoming intersection light a 14.0s green window while keeping red waits short."""
        protected_ids = {tl.id for tl in self._post_curve_green_tls + self._post_curve_red_tls}
        wp = carla_map.get_waypoint(ego_loc, project_to_road=True)
        if wp is None or wp.is_junction:
            return
        for tl in self._world.get_traffic_lights_from_waypoint(wp, 65.0):
            if tl.id in protected_ids:
                continue
            if tl.id == self._last_tuned_tl_id:
                return
            try:
                for peer in tl.get_group_traffic_lights():
                    if peer.id in protected_ids:
                        continue
                    if peer.id == tl.id:
                        peer.set_green_time(14.0)
                        peer.set_yellow_time(2.5)
                        peer.set_red_time(0.5)
                    else:
                        peer.set_green_time(4.5)
                        peer.set_yellow_time(2.0)
                        peer.set_red_time(1.5)
                self._last_tuned_tl_id = tl.id
            except Exception:
                pass
            return

    def _apply_post_curve_signal_override(self, initial: bool = False) -> None:
        for tl in self._post_curve_green_tls:
            if not tl.is_alive:
                continue
            try:
                if initial:
                    tl.set_green_time(9999.0)
                if tl.get_state() != carla.TrafficLightState.Green:
                    tl.set_state(carla.TrafficLightState.Green)
            except Exception:
                pass
        for tl in self._post_curve_red_tls:
            if not tl.is_alive:
                continue
            try:
                if initial:
                    tl.set_red_time(9999.0)
                if tl.get_state() != carla.TrafficLightState.Red:
                    tl.set_state(carla.TrafficLightState.Red)
            except Exception:
                pass

    def _enforce_npc_safety(self) -> None:
        """Actively brake NPC vehicles for red/yellow traffic signals and pedestrians ahead."""
        if self._ego is None or not self._ego.is_alive:
            return
        self._apply_post_curve_signal_override(initial=False)
        ego_loc = self._ego.get_location()
        carla_map = self._world.get_map()
        self._tune_upcoming_signal_cycle(carla_map, ego_loc)
        ped_xys: List[Tuple[float, float]] = []
        seen_ped_ids = set()
        for entry in self._pedestrians:
            if not entry.walker.is_alive:
                continue
            seen_ped_ids.add(entry.walker.id)
            ploc = entry.walker.get_location()
            if entry.state == "crossing":
                ped_xys.append((ploc.x, ploc.y))
                if entry.target_loc is not None:
                    ux, uy, d_rem = compute_walk_direction((ploc.x, ploc.y), (entry.target_loc.x, entry.target_loc.y))
                    if d_rem > 0.3:
                        spd = float(entry.walk_speed_mps)
                        for pt in (0.7, 1.4, 2.1, 2.8):
                            step_d = min(d_rem, spd * pt)
                            ped_xys.append((ploc.x + ux * step_d, ploc.y + uy * step_d))
            else:
                wp_ped = carla_map.get_waypoint(ploc, project_to_road=True, lane_type=carla.LaneType.Driving)
                if wp_ped is not None and ploc.distance(wp_ped.transform.location) <= (0.5 * wp_ped.lane_width + 1.2):
                    ped_xys.append((ploc.x, ploc.y))
        for w_actor in self._world.get_actors().filter("walker.pedestrian.*"):
            if (
                w_actor.id in seen_ped_ids
                or w_actor.id in self._npc_driver_ids
                or str(w_actor.attributes.get("role_name", "")).startswith("npc_driver")
                or not w_actor.is_alive
            ):
                continue
            wloc = w_actor.get_location()
            wp_drv = carla_map.get_waypoint(wloc, project_to_road=True, lane_type=carla.LaneType.Driving)
            if wp_drv is not None and wloc.distance(wp_drv.transform.location) <= (0.5 * wp_drv.lane_width + 1.2):
                ped_xys.append((wloc.x, wloc.y))

        tm = self._client.get_trafficmanager(int(self.get_parameter("tm_port").value))
        tm_port = tm.get_port()
        busy_ids = {v.id for v, _, _, _, _ in self._pending_relocations}
        all_veh_states: List[Tuple[int, float, float, float, float]] = []
        for av in self._world.get_actors().filter("vehicle.*"):
            if not av.is_alive:
                continue
            aloc = av.get_location()
            avel = av.get_velocity()
            all_veh_states.append((av.id, aloc.x, aloc.y, avel.x, avel.y))

        for veh in self._npc_vehicles:
            if not veh.is_alive or veh.id in self._paused_vehicles or veh.id in busy_ids:
                continue
            vtf = veh.get_transform()
            vloc = vtf.location
            vfwd = vtf.get_forward_vector()
            vvel = veh.get_velocity()
            vspd = math.hypot(vvel.x, vvel.y)
            must_yield, urgent_brake = npc_yield_decision_for_pedestrians(
                (vloc.x, vloc.y),
                (vfwd.x, vfwd.y),
                ped_xys,
                yield_dist_m=24.0,
                urgent_dist_m=17.0,
                half_width_m=2.20,
            )
            if must_yield and vspd > 7.0:
                urgent_brake = True

            # Prevent NPC rear-end collisions into stopped/slower vehicles ahead across all NPCs
            if not urgent_brake:
                for oid, ox, oy, ovx, ovy in all_veh_states:
                    if oid == veh.id:
                        continue
                    dx_o = ox - vloc.x
                    dy_o = oy - vloc.y
                    fwd_o = dx_o * vfwd.x + dy_o * vfwd.y
                    lat_o = abs(-dx_o * vfwd.y + dy_o * vfwd.x)
                    if 0.5 <= fwd_o <= 17.5 and lat_o <= 1.85:
                        ospd_fwd = ovx * vfwd.x + ovy * vfwd.y
                        closing_o = (vvel.x * vfwd.x + vvel.y * vfwd.y) - ospd_fwd
                        if fwd_o <= 9.5 or (closing_o > 1.2 and fwd_o <= 16.0):
                            must_yield = True
                            if fwd_o <= 8.2 or closing_o > 2.2:
                                urgent_brake = True
                                break

            # Enforce red / stoppable yellow traffic lights so NPCs never run signals
            if not must_yield and veh.is_at_traffic_light():
                tl_state = veh.get_traffic_light_state()
                if tl_state == carla.TrafficLightState.Red:
                    wp = carla_map.get_waypoint(vloc, project_to_road=False)
                    if wp is None or not wp.is_junction:
                        must_yield = True
                        if vspd > 0.6:
                            urgent_brake = True
                elif tl_state == carla.TrafficLightState.Yellow:
                    if vspd < 8.5:
                        wp = carla_map.get_waypoint(vloc, project_to_road=False)
                        if wp is None or not wp.is_junction:
                            must_yield = True
                            if vspd > 1.2:
                                urgent_brake = True

            if urgent_brake or (must_yield and vspd > 1.5):
                if veh.id not in self._npc_hard_braked:
                    veh.set_autopilot(False, tm_port)
                    self._npc_hard_braked.add(veh.id)
                brake_amt = 1.0 if urgent_brake else 0.75
                veh.apply_control(carla.VehicleControl(throttle=0.0, brake=brake_amt, hand_brake=False))
                self._npc_yield_stopped.add(veh.id)
            elif must_yield:
                if veh.id in self._npc_hard_braked:
                    veh.set_autopilot(True, tm_port)
                    self._npc_hard_braked.discard(veh.id)
                try:
                    tm.vehicle_percentage_speed_difference(veh, 100.0)
                except Exception:
                    pass
                self._npc_yield_stopped.add(veh.id)
            elif veh.id in self._npc_yield_stopped:
                if veh.id in self._npc_hard_braked:
                    veh.set_autopilot(True, tm_port)
                    self._npc_hard_braked.discard(veh.id)
                try:
                    tm.vehicle_percentage_speed_difference(
                        veh, self._npc_base_speed_diff.get(veh.id, 25.0)
                    )
                except Exception:
                    pass
                self._npc_yield_stopped.discard(veh.id)

    def _transition_to_sidewalk_walk(self, entry: _PedestrianEntry, sim_t: float) -> None:
        """Keep pedestrian walking naturally along sidewalks after crossing (never destroy)."""
        entry.state = "sidewalk_walking"
        if entry.sidewalk_wp is not None:
            nxt = entry.sidewalk_wp.next(2.5) if entry.walk_forward else entry.sidewalk_wp.previous(2.5)
            if nxt:
                entry.sidewalk_wp = nxt[0]
        self._crosser_active = False
        self._last_intervention_sim_t = sim_t
        self.get_logger().info("Pedestrian crossed onto opposite sidewalk and continues walking.")

    def _update_pedestrians(self, sim_t: float) -> None:
        alive_entries: List[_PedestrianEntry] = []
        for entry in self._pedestrians:
            if not entry.walker.is_alive:
                if (sim_t - entry.spawn_sim_t) < 2.5:
                    alive_entries.append(entry)
                elif entry.state == "crossing":
                    self._crosser_active = False
                continue

            if entry.state == "crossing":
                loc = entry.walker.get_location()
                tgt = entry.target_loc
                step = compute_crossing_step(
                    cur_xy=(loc.x, loc.y),
                    target_xy=(tgt.x, tgt.y),
                    sim_t=sim_t,
                    last_progress_pos=entry.last_progress_pos,
                    last_progress_sim_t=entry.last_progress_sim_t,
                    road_fwd_xy=entry.road_fwd_xy,
                    walk_speed_mps=entry.walk_speed_mps,
                )
                entry.last_progress_pos = step.new_progress_pos
                entry.last_progress_sim_t = step.new_progress_sim_t

                if step.reached or (sim_t - entry.start_sim_t) > 20.0:
                    self._transition_to_sidewalk_walk(entry, sim_t)
                else:
                    ctrl = carla.WalkerControl()
                    ctrl.direction = carla.Vector3D(x=step.dir_x, y=step.dir_y, z=0.0)
                    ctrl.speed = step.speed_mps
                    ctrl.jump = step.should_jump or ((sim_t - entry.start_sim_t) > 18.0)
                    entry.walker.apply_control(ctrl)

            elif entry.state == "sidewalk_walking":
                if entry.sidewalk_wp is not None:
                    loc = entry.walker.get_location()
                    wp_loc = entry.sidewalk_wp.transform.location
                    if math.hypot(wp_loc.x - loc.x, wp_loc.y - loc.y) < 1.5:
                        nxt = (
                            entry.sidewalk_wp.next(2.5)
                            if entry.walk_forward
                            else entry.sidewalk_wp.previous(2.5)
                        )
                        if nxt:
                            nl = nxt[0].transform.location
                            drv_chk = self._world.get_map().get_waypoint(
                                nl, project_to_road=True, lane_type=carla.LaneType.Driving
                            )
                            near_road = (
                                nxt[0].is_junction
                                or (drv_chk is not None and nl.distance(drv_chk.transform.location) < (0.5 * drv_chk.lane_width + 0.5))
                            )
                            if near_road:
                                nxt = []
                        if not nxt:
                            entry.walk_forward = not entry.walk_forward
                            nxt = (
                                entry.sidewalk_wp.next(2.5)
                                if entry.walk_forward
                                else entry.sidewalk_wp.previous(2.5)
                            )
                        if nxt:
                            entry.sidewalk_wp = nxt[0]
                            wp_loc = entry.sidewalk_wp.transform.location
                    ux, uy, dist = compute_walk_direction((loc.x, loc.y), (wp_loc.x, wp_loc.y))
                    if dist > 0.1:
                        ctrl = carla.WalkerControl()
                        ctrl.direction = carla.Vector3D(x=ux, y=uy, z=0.0)
                        ctrl.speed = entry.walk_speed_mps
                        entry.walker.apply_control(ctrl)

            alive_entries.append(entry)

        self._pedestrians = alive_entries

    def _on_timer(self) -> None:
        try:
            if not self._spawned:
                self._world = self._client.get_world()
                if not self._world.get_settings().synchronous_mode:
                    return
                self._world.wait_for_tick(2.0)
                self._ego = self._find_ego(self._world)
                if self._ego is None:
                    return
                self._spawn_traffic()
                return
            if self._ego is None or not self._ego.is_alive:
                self._world = self._client.get_world()
                self._world.wait_for_tick(2.0)
                self._ego = self._find_ego(self._world)
                return

            sim_t = self._get_sim_time()
            self._flush_pending_relocations(sim_t)
            self._update_paused_vehicles(sim_t)
            self._update_pedestrians(sim_t)
            self._enforce_npc_safety()
            self._keep_traffic_in_front(sim_t)

            if self._crosser_active:
                return

            interval = float(self.get_parameter("intervention_interval_s").value)
            if (sim_t - self._last_intervention_sim_t) >= interval:
                v = self._ego.get_velocity()
                speed = math.hypot(v.x, v.y)
                if speed > 0.6:
                    if self._next_event_type == 0:
                        if self._trigger_vehicle_interaction(sim_t):
                            self._next_event_type = 1
                        elif self._trigger_pedestrian_crossing(sim_t, speed):
                            self._next_event_type = 0
                    else:
                        if self._trigger_pedestrian_crossing(sim_t, speed):
                            self._next_event_type = 0
                        elif self._trigger_vehicle_interaction(sim_t):
                            self._next_event_type = 1
                else:
                    # While stopped at an intersection/red light, trigger pedestrians on the zebra crossing ahead
                    if not self._trigger_pedestrian_crossing(sim_t, speed):
                        self._last_intervention_sim_t = sim_t - interval + 3.0
        except Exception as exc:
            self.get_logger().warn(f"traffic_demo tick warning: {exc}")

    def cleanup(self) -> None:
        self._crosser_active = False
        self._post_curve_green_tls.clear()
        self._post_curve_red_tls.clear()
        self._paused_vehicles.clear()
        self._pending_relocations.clear()
        self._npc_base_speed_diff.clear()
        self._npc_yield_stopped.clear()
        self._npc_hard_braked.clear()
        for entry in self._pedestrians:
            self._destroy_pedestrian_entry(entry)
        self._pedestrians.clear()
        try:
            cmds_drv = [carla.command.DestroyActor(w.id) for w in self._npc_drivers.values() if w.is_alive]
            if cmds_drv:
                self._client.apply_batch(cmds_drv)
        except Exception:
            pass
        self._npc_drivers.clear()
        self._npc_driver_ids.clear()

        tm_port = int(self.get_parameter("tm_port").value)
        try:
            cmds_off = [
                carla.command.SetAutopilot(a.id, False, tm_port)
                for a in self._npc_vehicles
                if a.is_alive
            ]
            if cmds_off:
                self._client.apply_batch(cmds_off)
        except Exception:
            pass
        try:
            cmds_del = [carla.command.DestroyActor(a.id) for a in self._npc_vehicles if a.is_alive]
            if cmds_del:
                self._client.apply_batch(cmds_del)
        except Exception:
            pass
        self._npc_vehicles.clear()


def main(args=None) -> None:
    rclpy.init(args=args)
    node = TrafficDemoNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.cleanup()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
