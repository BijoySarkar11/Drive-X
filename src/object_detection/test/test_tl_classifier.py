import numpy as np
from object_detection.tl_classifier import classify_traffic_light_bgr


def test_classify_red_yellow_green():
    red_img = np.zeros((30, 15, 3), dtype=np.uint8)
    red_img[5:12, 4:11] = (0, 0, 255)
    assert classify_traffic_light_bgr(red_img)[0] == "red"

    yellow_img = np.zeros((30, 15, 3), dtype=np.uint8)
    yellow_img[12:19, 4:11] = (0, 230, 255)
    assert classify_traffic_light_bgr(yellow_img)[0] == "yellow"

    green_img = np.zeros((30, 15, 3), dtype=np.uint8)
    green_img[19:26, 4:11] = (0, 255, 0)
    assert classify_traffic_light_bgr(green_img)[0] == "green"

    dark_img = np.zeros((30, 15, 3), dtype=np.uint8)
    assert classify_traffic_light_bgr(dark_img)[0] == "unknown"
