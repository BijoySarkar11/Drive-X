#!/usr/bin/env bash
set -euo pipefail

WS="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PARENT_DIR="$(dirname "$WS")"
LOG_DIR="${TMPDIR:-/tmp}/drive_x_eval"

# Resolve CARLA_ROOT from environment or common locations
if [ -z "${CARLA_ROOT:-}" ]; then
  for candidate in "$HOME/CARLA_0.9.16" "$PARENT_DIR/CARLA_0.9.16" "/opt/carla"; do
    if [ -x "$candidate/CarlaUE4.sh" ]; then
      CARLA_ROOT="$candidate"
      break
    fi
  done
fi

if [ -z "${CARLA_ROOT:-}" ] || [ ! -x "$CARLA_ROOT/CarlaUE4.sh" ]; then
  echo "Error: CARLA 0.9.16 not found. Set CARLA_ROOT=/path/to/CARLA_0.9.16 and re-run." >&2
  exit 1
fi

# Resolve optional Python virtualenv
VENV="${VIRTUAL_ENV:-}"
if [ -z "$VENV" ]; then
  for candidate in "$WS/.venv" "$HOME/ad_venv" "$PARENT_DIR/ad_venv"; do
    if [ -f "$candidate/bin/activate" ]; then
      VENV="$candidate"
      break
    fi
  done
fi

CARLA_FLAGS="-RenderOffScreen -quality-level=Low -nosound"
USE_RVIZ="false"
PASS_ARGS=()

for arg in "$@"; do
  if [ "$arg" = "--gui" ]; then
    CARLA_FLAGS="-quality-level=Low -nosound"
    USE_RVIZ="true"
  else
    PASS_ARGS+=("$arg")
  fi
done

set +u
source /opt/ros/jazzy/setup.bash
if [ -n "$VENV" ] && [ -f "$VENV/bin/activate" ]; then
  source "$VENV/bin/activate"
  for sp in "$VENV"/lib/python*/site-packages; do
    [ -d "$sp" ] && export PYTHONPATH="$sp:${PYTHONPATH:-}"
  done
fi
source "$WS/install/setup.bash"
set -u

mkdir -p "$WS/results" "$LOG_DIR"

echo "[1/4] Starting CARLA 0.9.16 from $CARLA_ROOT..."
"$CARLA_ROOT/CarlaUE4.sh" $CARLA_FLAGS > "$LOG_DIR/carla_eval.log" 2>&1 &

cleanup() {
  echo "[Cleanup] Stopping ROS nodes and CARLA..."
  [ -n "${LAUNCH_PID:-}" ] && kill -INT "$LAUNCH_PID" 2>/dev/null || true
  sleep 2
  pkill -f CarlaUE4 2>/dev/null || true
}
trap cleanup EXIT

for i in $(seq 1 30); do
  if python3 -c 'import carla; c=carla.Client("localhost", 2000); c.set_timeout(2.0); c.get_world()' 2>/dev/null; then
    echo "[2/4] CARLA ready (${i}s). Launching full autonomy stack..."
    break
  fi
  sleep 1
done

ros2 launch trajectory_planning full_autonomy.launch.py use_rviz:="$USE_RVIZ" follow_spectator:=true enable_traffic:=false > "$LOG_DIR/launch_eval.log" 2>&1 &
LAUNCH_PID=$!

timeout 40 bash -c 'until ros2 topic echo --once /vehicle/odometry >/dev/null 2>&1; do sleep 1; done'
echo "[3/4] Autonomy stack streaming. Running scenarios..."

ros2 run scenario_manager run_scenarios --out "$WS/results" "${PASS_ARGS[@]}"
echo "[4/4] Done! Summary:"
cat "$WS/results/summary.csv"
