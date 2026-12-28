"""CSV metric aggregation and Matplotlib report generation (Phase 9)."""

import os
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def compute_summary_metrics(
    scenario_name: str, trace_csv_path: str, distance_m: float, perception_fps: float
) -> Dict[str, object]:
    df = pd.read_csv(trace_csv_path)
    if df.empty:
        return {"scenario": scenario_name, "collisions": 0, "avg_speed_mps": 0.0}

    mae_series = pd.to_numeric(df["dist_mae_m"], errors="coerce").dropna()
    return {
        "scenario": scenario_name,
        "distance_m": round(float(distance_m), 2),
        "avg_speed_mps": round(float(df["speed_mps"].mean()), 2),
        "max_speed_mps": round(float(df["speed_mps"].max()), 2),
        "min_obstacle_dist_m": round(float(df["min_dist_m"].min()), 2),
        "aeb_events": int((df["aeb_active"].diff() == 1).sum()),
        "collisions": int(df["collisions"].max()),
        "lane_departures": int(df["lane_invasions"].max()),
        "distance_mae_m": round(float(mae_series.mean()), 3) if not mae_series.empty else None,
        "perception_fps": round(float(perception_fps), 1),
        "avg_cpu_pct": round(float(df["cpu_pct"].mean()), 1),
        "avg_gpu_pct": round(float(df["gpu_pct"].mean()), 1),
    }


def generate_plots_and_report(out_dir: str, rows: List[Dict[str, object]]) -> None:
    os.makedirs(out_dir, exist_ok=True)
    summary_df = pd.DataFrame(rows)
    summary_csv = os.path.join(out_dir, "summary.csv")
    summary_df.to_csv(summary_csv, index=False)

    if summary_df.empty:
        return

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    names = summary_df["scenario"].tolist()

    axes[0].bar(names, summary_df["avg_speed_mps"], color="#2e86de")
    axes[0].set_title("Average Speed (m/s)")
    axes[0].tick_params(axis="x", rotation=40)

    axes[1].bar(names, summary_df["distance_m"], color="#10ac84")
    axes[1].set_title("Distance Traveled (m)")
    axes[1].tick_params(axis="x", rotation=40)

    axes[2].bar(names, summary_df["collisions"], color="#ee5253")
    axes[2].set_title("Collisions")
    axes[2].tick_params(axis="x", rotation=40)

    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "scenario_performance.png"), dpi=150)
    plt.close(fig)
