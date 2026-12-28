<div align="center">

# Drive-X

**Distributed Robotics Intelligence for Vehicle Autonomy**

<sub>ROS 2 Jazzy · CARLA 0.9.16 · 13 Modular Packages</sub>

[![ROS 2 Jazzy](https://img.shields.io/badge/ROS_2-Jazzy-22314E?style=flat-square&logo=ros&logoColor=white)](https://docs.ros.org/en/jazzy/)
[![CARLA 0.9.16](https://img.shields.io/badge/CARLA-0.9.16-FF6F00?style=flat-square)](https://github.com/carla-simulator/carla/releases/tag/0.9.16)
[![Ubuntu 24.04](https://img.shields.io/badge/Ubuntu-24.04_LTS-E95420?style=flat-square&logo=ubuntu&logoColor=white)](https://ubuntu.com/)
[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![YOLO11n](https://img.shields.io/badge/Detection-YOLO11n-00B8D9?style=flat-square)](https://docs.ultralytics.com/)
[![Tests](https://img.shields.io/badge/Unit_Tests-57_passing-2EA043?style=flat-square)](#unit-tests)
[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-blue?style=flat-square)](LICENSE)

[Overview](#overview) · [Architecture](#system-architecture) · [Features](#key-features) · [Packages](#packages) · [Evaluation](#evaluation-scenarios) · [Installation](#installation--build) · [Quick Start](#quick-start)

</div>

---

## Overview

**Drive-X** (*Distributed Robotics Intelligence for Vehicle Autonomy*) is an end-to-end urban autonomous driving simulation stack built across **13 ROS 2 Jazzy packages** running synchronously with **CARLA 0.9.16** at **20 Hz**.

It implements the complete autonomy loop — **multi-sensor simulation, deep-learning object detection, multi-object tracking, camera–LiDAR–radar fusion, EKF localization, finite-state behavior planning, trajectory generation, Pure Pursuit + PID control, an independent AEB safety supervisor, dynamic traffic simulation, and quantitative scenario evaluation** — while keeping ground-truth simulator state strictly isolated from the autonomy pipeline.

---

## Key Features

- **Full Closed-Loop Autonomy (20 Hz Sync):** Deterministic sense → perceive → track → fuse → localize → decide → plan → control → supervise pipeline (`fixed_delta_seconds: 0.05`).
- **Strict Ground-Truth Isolation:** Every perception, planning, control, and safety node reads only simulated sensor streams. Ground-truth actor states live exclusively on `/eval/ground_truth_actors` for offline/online evaluation.
- **Multi-Sensor Perception & Fusion:** Front and rear YOLO11n detection + HSV traffic-light state classification, two-stage ByteTrack 2D tracking, OpenCV BEV polynomial lane estimation, Open3D RANSAC + DBSCAN LiDAR clustering, depth back-projection, and surround radar.
- **10-State Urban Behavior Planner:** Handles lane following, adaptive cruise, intersections, red/yellow traffic signals, stop signs, crosswalk pedestrian yielding, static obstacle avoidance, autonomous overtaking (without crossing oncoming centerlines), emergency braking, and recovery.
- **Independent Safety Supervisor (AEB):** Evaluates time-to-collision (TTC) and stopping distance separately from the planner and overrides `/vehicle/control` via `/vehicle/cmd_final` whenever imminent danger is detected.
- **Realistic Traffic & Crosswalk Simulation:** `traffic_demo_node` spawns NPC vehicles and pedestrians with out-of-sight actor recycling (no in-view pop-ins) and periodic vehicle/pedestrian interaction events.
- **Automated Evaluation Suite:** Runs 8 repeatable scenarios, exports CSV traces and summary metrics (distance, speed, TTC, collisions, lane invasions, distance MAE, FPS, CPU/GPU load), and generates performance plots.
- **Ready-to-Use RViz2 Layout:** Third-person heading-aligned camera (`full_autonomy.rviz`) visualizing the ego vehicle, planned trajectory, fused 3D detections, point clouds, and debug views.

---

## System Architecture

```mermaid
flowchart TB
    CARLA["CARLA 0.9.16 Simulator<br/>(20 Hz sync · Town05_Opt)"]
    TD["scenario_manager<br/>(traffic_demo_node)"]

    CARLA -->|"Front/Rear RGB, Depth,<br/>LiDAR, 3× Radar, GNSS, IMU, Odom"| CI["carla_interface<br/>(carla_bridge_node)"]
    TD -.->|"NPC Traffic & Crosswalks"| CARLA

    CI -->|"Front/Rear Image + CameraInfo"| OD["object_detection<br/>(YOLO11n + HSV TL)"]
    CI -->|"Front Image"| LD["lane_detection<br/>(OpenCV BEV)"]
    CI -->|"PointCloud2"| SP["sensor_processing<br/>(Open3D RANSAC + DBSCAN)"]
    CI -->|"IMU + GNSS + Odom"| LOC["localization<br/>(2D EKF)"]

    OD -->|"Detection2DArray"| OT["object_tracking<br/>(ByteTrack 2D)"]
    OT -->|"TrackedObjectArray (2D)"| SF["sensor_fusion<br/>(Depth + LiDAR 3D + Vel)"]
    CI -->|"Depth + CameraInfo"| SF
    SP -->|"Detection3DArray"| SF

    SF -->|"/perception/object_states"| BP["behavior_planning<br/>(10-State FSM)"]
    LD -->|"/perception/lane"| BP
    CI -->|"/vehicle/odometry"| BP
    LOC -->|"/localization/pose"| BP

    BP -->|"/planning/behavior"| TP["trajectory_planning<br/>(Waypoints + Speed Profile)"]
    SF --> TP
    CI -->|"/vehicle/odometry"| TP

    TP -->|"/planning/trajectory"| VC["vehicle_control<br/>(Pure Pursuit + PID)"]
    VC -->|"/vehicle/control"| SS["safety_supervisor<br/>(Multi-Criteria AEB)"]
    SF --> SS
    LOC --> SS

    SS -->|"/vehicle/cmd_final"| CI
    CI -.->|"/eval/ground_truth_actors<br/>(eval only)"| EV["scenario_manager<br/>(run_scenarios)"]
```

---

## Behavior Planner (10-State FSM)

| ID | State | Description |
| :-: | :--- | :--- |
| `0` | `INITIALIZING` | Waiting for required localization and perception streams |
| `1` | `LANE_FOLLOWING` | Nominal cruising along the active lane |
| `2` | `VEHICLE_FOLLOWING` | Matching speed and maintaining safe headway behind a lead vehicle |
| `3` | `APPROACHING_INTERSECTION` | Slowing and evaluating rules entering an intersection |
| `4` | `STOPPING_FOR_RED_LIGHT` | Stopping cleanly for red/yellow signals and stop signs |
| `5` | `PEDESTRIAN_YIELDING` | Yielding until crossing pedestrians clear the path |
| `6` | `OBSTACLE_AVOIDANCE` | Steering around static/blocking obstacles within safe bounds |
| `7` | `LANE_CHANGING` | Overtaking slower or stopped vehicles via a clear same-direction lane |
| `8` | `EMERGENCY_BRAKING` | Hard braking triggered by critical collision risk |
| `9` | `RECOVERY` | Safe standstill recovery and re-entry after braking or deadlock |

---

## Sensor Suite

Configured in [`src/carla_interface/config/carla_interface.yaml`](src/carla_interface/config/carla_interface.yaml) on a `vehicle.tesla.model3` (`base_link` frame: `x` forward, `y` right, `z` up in CARLA):

| Sensor | Configuration | Pose `(x, y, z)` m |
| :--- | :--- | :--- |
| **Front RGB Camera** | 640×480, 90° FOV, pitch `-5°` | `(1.6, 0.0, 1.45)` |
| **Front Depth Camera** | 640×480, 90° FOV, pitch `-5°` | `(1.6, 0.0, 1.45)` |
| **Rear RGB Camera** | 480×360, 105° FOV, pitch `-5°`, yaw `180°` | `(-2.1, 0.0, 1.45)` |
| **64-Channel LiDAR** | 320,000 pts/s, 20 Hz, 80 m range, FOV `-32°` to `+10°` | `(0.0, 0.0, 2.1)` |
| **Rear Radar** | 110°×25° FOV, 35 m range, 4,000 pts/s, yaw `180°` | `(-2.2, 0.0, 0.75)` |
| **Left Radar** | 110°×25° FOV, 25 m range, 3,500 pts/s, yaw `-90°` | `(0.0, -0.95, 0.75)` |
| **Right Radar** | 110°×25° FOV, 25 m range, 3,500 pts/s, yaw `+90°` | `(0.0, 0.95, 0.75)` |
| **GNSS** | Geographic fix | `(0.0, 0.0, 2.0)` |
| **IMU** | Accelerometer & gyroscope | `(0.0, 0.0, 1.0)` |

---

## Packages

| Package | Responsibility |
| :--- | :--- |
| [`autonomous_interfaces`](src/autonomous_interfaces) | Custom ROS 2 messages (`BehaviorState`, `LaneState`, `SafetyStatus`, `TrackedObject`, `TrackedObjectArray`, `Trajectory`, `TrajectoryPoint`) |
| [`carla_interface`](src/carla_interface) | Native CARLA 0.9.16 synchronous bridge, sensor spawner, TF2 broadcaster, and `/eval/ground_truth_actors` isolation |
| [`object_detection`](src/object_detection) | YOLO11n front/rear detector + HSV traffic-light state classifier |
| [`lane_detection`](src/lane_detection) | OpenCV Bird's-Eye View (BEV) sliding-window polynomial lane detector |
| [`sensor_processing`](src/sensor_processing) | Open3D RANSAC ground plane removal + DBSCAN 3D obstacle clustering |
| [`object_tracking`](src/object_tracking) | Two-stage ByteTrack 2D multi-object tracker |
| [`sensor_fusion`](src/sensor_fusion) | Depth back-projection, LiDAR 3D association, and relative velocity estimation |
| [`localization`](src/localization) | 2D Extended Kalman Filter (EKF) fusing odometry, IMU, and GNSS |
| [`behavior_planning`](src/behavior_planning) | 10-state urban driving finite-state machine (FSM) |
| [`trajectory_planning`](src/trajectory_planning) | CARLA waypoint routing (rolling + A* `/goal_pose`), cosine avoidance shaping, collision checking, and curvature speed profiling |
| [`vehicle_control`](src/vehicle_control) | Dynamic-lookahead Pure Pursuit steering, PID speed/brake controller, and `manual_teleop` |
| [`safety_supervisor`](src/safety_supervisor) | Independent multi-criteria TTC & stopping-distance AEB override (`/vehicle/cmd_final`) |
| [`scenario_manager`](src/scenario_manager) | Dynamic NPC/pedestrian traffic generator (`traffic_demo_node`) + 8 repeatable evaluation scenarios (`run_scenarios`) |

---

## Evaluation Scenarios

Defined in [`src/scenario_manager/scenario_manager/scenarios.py`](src/scenario_manager/scenario_manager/scenarios.py). Outputs (`*_trace.csv`, `summary.csv`, `scenario_performance.png`) are written to `./results/`.

| Scenario | Duration | Weather | Objective |
| :--- | :-: | :--- | :--- |
| `urban_lane_following` | 18 s | `ClearNoon` | Clear urban lane following |
| `adaptive_cruise_control` | 22 s | `ClearNoon` | Lead vehicle changes speed; ego maintains safe following |
| `pedestrian_crossing` | 20 s | `ClearNoon` | Pedestrian crosses ego path; ego yields and resumes |
| `traffic_light` | 22 s | `ClearNoon` | Traffic light cycles Red → Green ahead of ego |
| `static_obstacle` | 22 s | `ClearNoon` | Parked vehicle blocks ego lane; ego avoids or stops |
| `lane_changing` | 22 s | `ClearNoon` | Slow lead vehicle with clear left lane; ego overtakes |
| `emergency_braking` | 14 s | `ClearNoon` | Sudden obstacle enters close ahead; AEB overrides control |
| `adverse_weather` | 18 s | `HardRainSunset` | Urban driving under heavy rain and reduced visibility |

---

## Key ROS 2 Topics

<details>
<summary><strong>Click to expand the full ROS 2 topic reference</strong></summary>

<br>

| Topic | Message Type | Publisher |
| :--- | :--- | :--- |
| `/camera/rgb/image` | `sensor_msgs/Image` | `carla_interface` |
| `/camera/depth/image` | `sensor_msgs/Image` | `carla_interface` |
| `/camera/rear/image` | `sensor_msgs/Image` | `carla_interface` |
| `/lidar/points` | `sensor_msgs/PointCloud2` | `carla_interface` |
| `/radar/surround_points` | `sensor_msgs/PointCloud2` | `carla_interface` |
| `/gnss/fix`, `/imu/data` | `NavSatFix`, `Imu` | `carla_interface` |
| `/vehicle/odometry` | `nav_msgs/Odometry` | `carla_interface` |
| `/perception/detections` | `vision_msgs/Detection2DArray` | `object_detection` |
| `/perception/rear_detections` | `vision_msgs/Detection2DArray` | `object_detection` |
| `/perception/lane` | `autonomous_interfaces/LaneState` | `lane_detection` |
| `/perception/lidar_obstacles` | `vision_msgs/Detection3DArray` | `sensor_processing` |
| `/perception/tracked_objects` | `autonomous_interfaces/TrackedObjectArray` | `object_tracking` |
| `/perception/object_states` | `autonomous_interfaces/TrackedObjectArray` | `sensor_fusion` |
| `/localization/pose` | `nav_msgs/Odometry` | `localization` |
| `/planning/behavior` | `autonomous_interfaces/BehaviorState` | `behavior_planning` |
| `/planning/trajectory` | `autonomous_interfaces/Trajectory` | `trajectory_planning` |
| `/vehicle/control` | `ackermann_msgs/AckermannDriveStamped` | `vehicle_control` |
| `/vehicle/safety_status` | `autonomous_interfaces/SafetyStatus` | `safety_supervisor` |
| `/vehicle/cmd_final` | `ackermann_msgs/AckermannDriveStamped` | `safety_supervisor` |
| `/eval/ground_truth_actors` | `derived_object_msgs/ObjectArray` | `carla_interface` *(eval only)* |

</details>

---

## Prerequisites

- **OS:** Ubuntu 24.04 LTS
- **ROS 2:** [ROS 2 Jazzy Jalisco](https://docs.ros.org/en/jazzy/Installation.html) (`colcon`, `rviz2`, `cv_bridge`, `ackermann_msgs`, `derived_object_msgs`, `vision_msgs`, `tf2_ros`)
- **Simulator:** [CARLA 0.9.16](https://github.com/carla-simulator/carla/releases/tag/0.9.16) (downloaded separately — not bundled in this repository)
- **Python 3.12 packages:** `carla` (0.9.16), `torch`, `ultralytics`, `opencv-python`, `numpy`, `scipy`, `open3d`, `pandas`, `matplotlib`, `psutil`
- **GPU (recommended):** NVIDIA GPU with CUDA (runs comfortably on 8 GB VRAM with `-quality-level=Low -nosound`)

---

## Installation & Build

### 1. Clone the repository

```bash
git clone https://github.com/BijoySarkar11/Drive-X.git
cd Drive-X
```

### 2. Set `CARLA_ROOT`

Extract CARLA 0.9.16 anywhere on your machine (typically `~/CARLA_0.9.16`) and point `CARLA_ROOT` to it:

```bash
export CARLA_ROOT=~/CARLA_0.9.16
# Optional: add this line to ~/.bashrc to persist across terminals
```

### 3. Activate your Python virtual environment (if using one)

```bash
source ~/ad_venv/bin/activate
```

### 4. Build the workspace

```bash
source /opt/ros/jazzy/setup.bash
colcon build --symlink-install
source install/setup.bash
```

> [!NOTE]
> `yolo11n.pt` is ignored by Git. Ultralytics downloads it automatically on first run, or you can place it at `models/yolo11n.pt`.

---

## Quick Start

### Terminal 1 — Start CARLA 0.9.16

```bash
"$CARLA_ROOT/CarlaUE4.sh" -quality-level=Low -nosound
```

> [!TIP]
> Add `-RenderOffScreen` for headless evaluation runs, and keep `-quality-level=Low -nosound` when sharing an 8 GB GPU with YOLO11n CUDA and RViz2.

### Terminal 2 — Launch Full Autonomy Stack + RViz2

```bash
cd Drive-X
source /opt/ros/jazzy/setup.bash
source ~/ad_venv/bin/activate   # if using a venv
source install/setup.bash

ros2 launch trajectory_planning full_autonomy.launch.py
```

By default, this launches all autonomy nodes in `Town05_Opt` with 48 NPC vehicles, 20 pedestrians, and RViz2.

### Terminal 3 (Optional) — Run Evaluation Scenarios

```bash
cd Drive-X
source /opt/ros/jazzy/setup.bash
source ~/ad_venv/bin/activate   # if using a venv
source install/setup.bash

ros2 run scenario_manager run_scenarios \
  --out ./results \
  --scenarios urban_lane_following,static_obstacle,pedestrian_crossing,traffic_light,emergency_braking
```

Omit `--scenarios` to run all 8 scenarios.

### Additional Modes

```bash
# CARLA sensor bridge only (with RViz2)
ros2 launch carla_interface carla_interface.launch.py

# Manual keyboard teleoperation (W/A/S/D, Space brake, Q quit)
ros2 run vehicle_control manual_teleop
```

### Launch Arguments

| Argument | Default | Description |
| :--- | :---: | :--- |
| `use_rviz` | `true` | Launch RViz2 with `full_autonomy.rviz` |
| `town` | `Town05_Opt` | CARLA map name (e.g. `Town01`, `Town05_Opt`) |
| `follow_spectator` | `true` | Keep the CARLA spectator camera following the ego vehicle |
| `enable_traffic` | `true` | Spawn NPC traffic and crossing pedestrians via `traffic_demo_node` |
| `num_vehicles` | `48` | NPC vehicle count when `enable_traffic:=true` |
| `num_pedestrians` | `20` | Pedestrian count when `enable_traffic:=true` |

Example:

```bash
ros2 launch trajectory_planning full_autonomy.launch.py \
  town:=Town01 use_rviz:=false num_vehicles:=20 num_pedestrians:=10
```

### Unit Tests

Run all **57 unit tests** without starting CARLA:

```bash
source /opt/ros/jazzy/setup.bash
source ~/ad_venv/bin/activate   # if using a venv
source install/setup.bash
python3 -m pytest src/*/test/ -v
```

> [!IMPORTANT]
> - **CARLA on another disk?** Set `export CARLA_ROOT=/path/to/CARLA_0.9.16` (or symlink it to `~/CARLA_0.9.16`).
> - **Custom model path?** Override `model_path` in [`src/object_detection/config/object_detection.yaml`](src/object_detection/config/object_detection.yaml).
> - **Evaluation helper script:** [`run_evaluation.sh`](run_evaluation.sh) automates startup, scenario execution, and cleanup — update the path variables at the top of the script to match your local environment before running it.

---

## License

Released under the [Apache License 2.0](LICENSE).
