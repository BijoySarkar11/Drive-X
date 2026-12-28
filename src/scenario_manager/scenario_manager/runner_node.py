"""Scenario runner + online quantitative metric collector (Phase 8 & 9)."""

import argparse
import csv
import math
import os
import subprocess
import time
from typing import Dict, List, Optional

import carla
import psutil
import rclpy
from autonomous_interfaces.msg import BehaviorState, SafetyStatus, TrackedObjectArray
from derived_object_msgs.msg import ObjectArray
from nav_msgs.msg import Odometry
from rclpy.node import Node

from scenario_manager.report import compute_summary_metrics, generate_plots_and_report
from scenario_manager.scenarios import SCENARIOS, find_ego, setup_scenario_actors


def _gpu_util_percent() -> float:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"],
            text=True,
            timeout=1.0,
        ).strip()
        return float(out.splitlines()[0]) if out else 0.0
    except Exception:
        return 0.0


class MetricCollectorNode(Node):
    def __init__(self) -> None:
        super().__init__("scenario_metric_collector")
        self.odom: Optional[Odometry] = None
        self.behavior: Optional[BehaviorState] = None
        self.safety: Optional[SafetyStatus] = None
        self.perceived: Optional[TrackedObjectArray] = None
        self.gt: Optional[ObjectArray] = None
        self.det_times: List[float] = []

        self.create_subscription(Odometry, "/localization/pose", self._on_odom, 20)
        self.create_subscription(BehaviorState, "/planning/behavior", self._on_beh, 10)
        self.create_subscription(SafetyStatus, "/vehicle/safety_status", self._on_saf, 10)
        self.create_subscription(TrackedObjectArray, "/perception/object_states", self._on_perc, 10)
        self.create_subscription(ObjectArray, "/eval/ground_truth_actors", self._on_gt, 10)

    def _on_odom(self, msg: Odometry) -> None:
        self.odom = msg

    def _on_beh(self, msg: BehaviorState) -> None:
        self.behavior = msg

    def _on_saf(self, msg: SafetyStatus) -> None:
        self.safety = msg

    def _on_perc(self, msg: TrackedObjectArray) -> None:
        self.perceived = msg
        self.det_times.append(time.time())

    def _on_gt(self, msg: ObjectArray) -> None:
        self.gt = msg


def run_scenarios(out_dir: str, selected: List[str]) -> None:
    os.makedirs(out_dir, exist_ok=True)
    client = carla.Client("localhost", 2000)
    client.set_timeout(15.0)
    world = client.get_world()
    bp_lib = world.get_blueprint_library()

    ego = None
    for _ in range(40):
        ego = find_ego(world)
        if ego is not None:
            break
        time.sleep(0.5)
    if ego is None:
        raise RuntimeError("No ego_vehicle found in CARLA within 20s. Start full_autonomy.launch.py first.")

    rclpy.init()
    node = MetricCollectorNode()

    collisions = [0]
    lane_invasions = [0]
    col_sensor = world.spawn_actor(bp_lib.find("sensor.other.collision"), carla.Transform(), attach_to=ego)
    lane_sensor = world.spawn_actor(bp_lib.find("sensor.other.lane_invasion"), carla.Transform(), attach_to=ego)
    col_sensor.listen(lambda _: collisions.__setitem__(0, collisions[0] + 1))
    lane_sensor.listen(lambda _: lane_invasions.__setitem__(0, lane_invasions[0] + 1))

    summary_rows: List[Dict[str, object]] = []
    try:
        for name in selected:
            spec = SCENARIOS[name]
            print(f"[ScenarioRunner] Running '{name}': {spec.description}")
            collisions[0] = 0
            lane_invasions[0] = 0
            node.det_times.clear()

            spawned, tl = setup_scenario_actors(world, ego, spec)
            trace_path = os.path.join(out_dir, f"{name}_trace.csv")

            aeb_spawned = False
            start_t = time.time()
            last_xy = None
            dist_traveled = 0.0

            with open(trace_path, "w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow([
                    "elapsed_s", "ego_x", "ego_y", "speed_mps", "behavior_state",
                    "aeb_active", "min_ttc_s", "min_dist_m", "dist_mae_m",
                    "collisions", "lane_invasions", "cpu_pct", "mem_mb", "gpu_pct",
                ])

                while (time.time() - start_t) < spec.duration_s:
                    rclpy.spin_once(node, timeout_sec=0.05)
                    elapsed = time.time() - start_t

                    # Dynamic scenario events
                    if name == "adaptive_cruise_control" and spawned:
                        npc = spawned[0]
                        fwd = npc.get_transform().get_forward_vector()
                        v_tgt = 4.5 if elapsed < 10.0 else 2.2
                        npc.set_target_velocity(carla.Vector3D(fwd.x * v_tgt, fwd.y * v_tgt, 0.0))
                    elif name == "lane_changing" and spawned:
                        npc = spawned[0]
                        fwd = npc.get_transform().get_forward_vector()
                        npc.set_target_velocity(carla.Vector3D(fwd.x * 2.2, fwd.y * 2.2, 0.0))
                    elif name == "pedestrian_crossing" and spawned:
                        ped = spawned[0]
                        ctrl = carla.WalkerControl()
                        ctrl.direction = ped.get_transform().get_forward_vector()
                        ctrl.speed = 1.4 if 2.0 < elapsed < 10.0 else 0.0
                        ped.apply_control(ctrl)
                    elif name == "traffic_light" and tl is not None:
                        tl.set_state(carla.TrafficLightState.Red if elapsed < 8.0 else carla.TrafficLightState.Green)
                    elif name == "emergency_braking" and (not aeb_spawned) and elapsed > 4.0:
                        aeb_spawned = True
                        t_ego = ego.get_transform()
                        fwd = t_ego.get_forward_vector()
                        v_bp = bp_lib.filter("vehicle.audi.a2")[0]
                        obs_loc = t_ego.location + fwd * 12.0 + carla.Location(z=0.4)
                        obs = world.try_spawn_actor(v_bp, carla.Transform(obs_loc, t_ego.rotation))
                        if obs is not None:
                            spawned.append(obs)

                    ex = node.odom.pose.pose.position.x if node.odom else 0.0
                    ey = node.odom.pose.pose.position.y if node.odom else 0.0
                    spd = node.odom.twist.twist.linear.x if node.odom else 0.0
                    if last_xy is not None:
                        dist_traveled += math.hypot(ex - last_xy[0], ey - last_xy[1])
                    last_xy = (ex, ey)

                    beh = node.behavior.state_name if node.behavior else "NONE"
                    aeb = int(node.safety.emergency_brake_active) if node.safety else 0
                    ttc = node.safety.min_ttc_s if node.safety else 99.0
                    mdist = node.safety.min_obstacle_distance_m if node.safety else 99.0

                    # Distance MAE against /eval/ground_truth_actors (evaluation only!)
                    mae = ""
                    if node.perceived and node.gt and node.perceived.objects and node.gt.objects:
                        errs = []
                        for po in node.perceived.objects:
                            if "traffic_light" in po.class_name:
                                continue
                            best_gt = min(
                                math.hypot(g.pose.position.x - ex, g.pose.position.y - ey)
                                for g in node.gt.objects
                            )
                            errs.append(abs(po.distance - best_gt))
                        if errs:
                            mae = f"{sum(errs) / len(errs):.3f}"

                    writer.writerow([
                        f"{elapsed:.2f}", f"{ex:.2f}", f"{ey:.2f}", f"{spd:.2f}", beh,
                        aeb, f"{ttc:.2f}", f"{mdist:.2f}", mae,
                        collisions[0], lane_invasions[0],
                        f"{psutil.cpu_percent():.1f}",
                        f"{psutil.virtual_memory().used / (1024**2):.0f}",
                        f"{_gpu_util_percent():.1f}",
                    ])
                    time.sleep(0.05)

            for a in spawned:
                try:
                    a.destroy()
                except Exception:
                    pass
            if tl is not None:
                tl.freeze(False)

            fps = (len(node.det_times) / max(1e-3, node.det_times[-1] - node.det_times[0])) if len(node.det_times) > 1 else 0.0
            summary_rows.append(compute_summary_metrics(name, trace_path, dist_traveled, fps))
            print(f"  -> {summary_rows[-1]}")

        generate_plots_and_report(out_dir, summary_rows)
        print(f"[ScenarioRunner] Report & plots written to {out_dir}")
    finally:
        col_sensor.destroy()
        lane_sensor.destroy()
        node.destroy_node()
        rclpy.shutdown()


def main(args=None) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=os.path.join(os.getcwd(), "results"))
    parser.add_argument("--scenarios", default=",".join(SCENARIOS.keys()))
    parsed, _ = parser.parse_known_args()
    selected = [s.strip() for s in parsed.scenarios.split(",") if s.strip() in SCENARIOS]
    run_scenarios(parsed.out, selected)


if __name__ == "__main__":
    main()
