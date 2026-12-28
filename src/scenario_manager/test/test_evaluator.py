import os
import tempfile
from scenario_manager.report import compute_summary_metrics, generate_plots_and_report


def test_summary_metrics_and_plot_generation():
    with tempfile.TemporaryDirectory() as tmp:
        trace = os.path.join(tmp, "demo_trace.csv")
        with open(trace, "w") as f:
            f.write(
                "elapsed_s,ego_x,ego_y,speed_mps,behavior_state,aeb_active,min_ttc_s,min_dist_m,dist_mae_m,collisions,lane_invasions,cpu_pct,mem_mb,gpu_pct\n"
                "0.1,0,0,5.0,LANE_FOLLOWING,0,99.0,99.0,0.45,0,0,25.0,4000,15.0\n"
                "0.2,0.5,0,0.0,EMERGENCY_BRAKING,1,1.1,2.2,0.35,0,0,26.0,4010,16.0\n"
            )
        row = compute_summary_metrics("demo", trace, distance_m=12.5, perception_fps=19.2)
        assert row["collisions"] == 0
        assert row["aeb_events"] == 1
        assert abs(row["distance_mae_m"] - 0.40) < 1e-6

        generate_plots_and_report(tmp, [row])
        assert os.path.exists(os.path.join(tmp, "summary.csv"))
        assert os.path.exists(os.path.join(tmp, "scenario_performance.png"))
