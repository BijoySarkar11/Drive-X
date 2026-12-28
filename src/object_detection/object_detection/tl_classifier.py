"""Traffic light state classification from BGR bounding-box crops using HSV."""

from typing import Tuple
import cv2
import numpy as np


def classify_traffic_light_bgr(crop_bgr: np.ndarray) -> Tuple[str, float]:
    """Return (state, score) in {'red', 'yellow', 'green', 'unknown'}."""
    if crop_bgr is None or crop_bgr.size == 0 or crop_bgr.shape[0] < 6 or crop_bgr.shape[1] < 4:
        return "unknown", 0.0

    hsv = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2HSV)

    # Lower saturation bound catches bright sunlit CARLA signal bulbs without dropping core hue
    red1 = cv2.inRange(hsv, np.array([0, 70, 110]), np.array([11, 255, 255]))
    red2 = cv2.inRange(hsv, np.array([165, 70, 110]), np.array([180, 255, 255]))
    red_mask = cv2.bitwise_or(red1, red2)

    yellow_mask = cv2.inRange(hsv, np.array([12, 55, 130]), np.array([38, 255, 255]))
    green_mask = cv2.inRange(hsv, np.array([40, 60, 100]), np.array([98, 255, 255]))

    total = float(crop_bgr.shape[0] * crop_bgr.shape[1])
    scores = {
        "red": float(np.count_nonzero(red_mask)) / total,
        "yellow": float(np.count_nonzero(yellow_mask)) / total,
        "green": float(np.count_nonzero(green_mask)) / total,
    }
    best_state = max(scores, key=scores.get)
    best_score = scores[best_state]
    if best_score < 0.015:
        return "unknown", best_score
    return best_state, best_score
