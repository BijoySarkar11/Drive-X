import cv2
import numpy as np
from lane_detection.lane_pipeline import LaneDetectorPipeline


def test_lane_pipeline_detects_synthetic_lane():
    pipe = LaneDetectorPipeline()
    # Paint two clean lane markings in BEV and project back into camera view so geometry matches.
    bev = np.zeros((pipe.bev_h, pipe.bev_w, 3), dtype=np.uint8)
    cv2.line(bev, (int(pipe.bev_w * 0.25), 0), (int(pipe.bev_w * 0.25), pipe.bev_h - 1), (255, 255, 255), 8)
    cv2.line(bev, (int(pipe.bev_w * 0.75), 0), (int(pipe.bev_w * 0.75), pipe.bev_h - 1), (255, 255, 255), 8)
    cam = cv2.warpPerspective(bev, pipe.M_inv, (pipe.img_w, pipe.img_h))

    res = pipe.process(cam, draw_debug=True)
    assert res.detected
    assert res.left_detected and res.right_detected
    assert abs(res.lateral_offset_m) < 0.25
    assert abs(res.lane_width_m - 3.5) < 0.4
