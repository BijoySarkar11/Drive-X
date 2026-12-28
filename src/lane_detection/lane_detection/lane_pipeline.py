"""OpenCV Bird's-Eye View + sliding-window polynomial lane detector."""

from dataclasses import dataclass
from typing import List, Optional, Tuple

import cv2
import numpy as np


@dataclass
class LaneResult:
    detected: bool
    left_detected: bool
    right_detected: bool
    left_coeffs: List[float]
    right_coeffs: List[float]
    center_coeffs: List[float]
    lateral_offset_m: float
    heading_error_rad: float
    curvature: float
    lane_width_m: float
    confidence: float
    debug_bgr: Optional[np.ndarray] = None


class LaneDetectorPipeline:
    """Estimates lane boundaries, center, lateral offset, and curvature in base_link."""

    def __init__(
        self,
        img_w: int = 640,
        img_h: int = 480,
        bev_w: int = 320,
        bev_h: int = 320,
        x_near_m: float = 4.0,
        x_far_m: float = 28.0,
        lane_width_m: float = 3.5,
    ) -> None:
        self.img_w = img_w
        self.img_h = img_h
        self.bev_w = bev_w
        self.bev_h = bev_h
        self.x_near_m = x_near_m
        self.x_far_m = x_far_m
        self.default_lane_width_m = lane_width_m

        # Perspective trapezoid tuned for CARLA 640x480 90-deg FOV front camera (z=1.45, pitch=-5deg).
        src = np.float32([
            [img_w * 0.40, img_h * 0.57],
            [img_w * 0.60, img_h * 0.57],
            [img_w * 0.90, img_h * 0.92],
            [img_w * 0.10, img_h * 0.92],
        ])
        dst = np.float32([
            [bev_w * 0.25, 0.0],
            [bev_w * 0.75, 0.0],
            [bev_w * 0.75, float(bev_h)],
            [bev_w * 0.25, float(bev_h)],
        ])
        self.M = cv2.getPerspectiveTransform(src, dst)
        self.M_inv = cv2.getPerspectiveTransform(dst, src)

        self.xm_per_pix = (x_far_m - x_near_m) / float(bev_h)   # longitudinal (forward) m/px
        self.ym_per_pix = lane_width_m / (bev_w * 0.5)          # lateral (left/right) m/px

    def _threshold_lanes(self, bev_bgr: np.ndarray) -> np.ndarray:
        hls = cv2.cvtColor(bev_bgr, cv2.COLOR_BGR2HLS)
        l_ch = hls[:, :, 1]
        s_ch = hls[:, :, 2]

        white_mask = (l_ch >= 185).astype(np.uint8)
        yellow_mask = ((s_ch >= 90) & (l_ch >= 110)).astype(np.uint8)

        sobelx = np.abs(cv2.Sobel(l_ch, cv2.CV_64F, 1, 0, ksize=3))
        max_s = max(1.0, float(np.max(sobelx)))
        scaled = (255.0 * sobelx / max_s).astype(np.uint8)
        grad_mask = ((scaled >= 35) & (scaled <= 255)).astype(np.uint8)

        return np.where((white_mask == 1) | (yellow_mask == 1) | (grad_mask == 1), 1, 0).astype(np.uint8)

    def _sliding_window(self, binary: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        h, w = binary.shape
        hist = np.sum(binary[h // 2 :, :], axis=0)
        mid = w // 2
        leftx_base = int(np.argmax(hist[:mid])) if np.max(hist[:mid]) > 15 else -1
        rightx_base = int(np.argmax(hist[mid:]) + mid) if np.max(hist[mid:]) > 15 else -1

        nwindows = 9
        win_h = h // nwindows
        margin = max(24, w // 10)
        minpix = 20

        nonzero = binary.nonzero()
        nonzeroy = np.array(nonzero[0])
        nonzerox = np.array(nonzero[1])

        left_inds = []
        right_inds = []
        leftx_cur = leftx_base
        rightx_cur = rightx_base

        for win in range(nwindows):
            y_lo = h - (win + 1) * win_h
            y_hi = h - win * win_h
            if leftx_cur >= 0:
                good_l = (
                    (nonzeroy >= y_lo) & (nonzeroy < y_hi)
                    & (nonzerox >= leftx_cur - margin) & (nonzerox < leftx_cur + margin)
                ).nonzero()[0]
                left_inds.append(good_l)
                if len(good_l) > minpix:
                    leftx_cur = int(np.mean(nonzerox[good_l]))
            if rightx_cur >= 0:
                good_r = (
                    (nonzeroy >= y_lo) & (nonzeroy < y_hi)
                    & (nonzerox >= rightx_cur - margin) & (nonzerox < rightx_cur + margin)
                ).nonzero()[0]
                right_inds.append(good_r)
                if len(good_r) > minpix:
                    rightx_cur = int(np.mean(nonzerox[good_r]))

        li = np.concatenate(left_inds) if left_inds else np.array([], dtype=int)
        ri = np.concatenate(right_inds) if right_inds else np.array([], dtype=int)
        return nonzerox[li], nonzeroy[li], nonzerox[ri], nonzeroy[ri]

    def process(self, bgr: np.ndarray, draw_debug: bool = True) -> LaneResult:
        if bgr.shape[1] != self.img_w or bgr.shape[0] != self.img_h:
            bgr = cv2.resize(bgr, (self.img_w, self.img_h))

        bev = cv2.warpPerspective(bgr, self.M, (self.bev_w, self.bev_h))
        binary = self._threshold_lanes(bev)
        lx, ly, rx, ry = self._sliding_window(binary)

        left_ok = len(lx) >= 60 and len(np.unique(ly)) >= 4
        right_ok = len(rx) >= 60 and len(np.unique(ry)) >= 4

        def to_world(px_x: np.ndarray, px_y: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
            # Forward x_m increases upward in BEV; lateral y_m (+left) increases leftward in BEV.
            x_m = self.x_near_m + (self.bev_h - px_y) * self.xm_per_pix
            y_m = (self.bev_w * 0.5 - px_x) * self.ym_per_pix
            return x_m, y_m

        left_coeffs = [0.0, 0.0, self.default_lane_width_m * 0.5]
        right_coeffs = [0.0, 0.0, -self.default_lane_width_m * 0.5]

        if left_ok:
            wx, wy = to_world(lx, ly)
            left_coeffs = [float(c) for c in np.polyfit(wx, wy, 2)]
        if right_ok:
            wx, wy = to_world(rx, ry)
            right_coeffs = [float(c) for c in np.polyfit(wx, wy, 2)]

        detected = left_ok or right_ok
        if left_ok and right_ok:
            center_coeffs = [0.5 * (left_coeffs[i] + right_coeffs[i]) for i in range(3)]
            lane_width = abs(left_coeffs[2] - right_coeffs[2])
            if lane_width < 2.2 or lane_width > 5.5:
                lane_width = self.default_lane_width_m
            conf = 1.0
        elif left_ok:
            center_coeffs = [left_coeffs[0], left_coeffs[1], left_coeffs[2] - self.default_lane_width_m * 0.5]
            lane_width = self.default_lane_width_m
            conf = 0.6
        elif right_ok:
            center_coeffs = [right_coeffs[0], right_coeffs[1], right_coeffs[2] + self.default_lane_width_m * 0.5]
            lane_width = self.default_lane_width_m
            conf = 0.6
        else:
            center_coeffs = [0.0, 0.0, 0.0]
            lane_width = self.default_lane_width_m
            conf = 0.0

        a, b, c = center_coeffs
        lateral_offset = float(-c)  # ego is at y=0; if lane center is at y=+0.3, ego is -0.3m right
        heading_error = float(np.arctan(b))
        curvature = float((2.0 * a) / ((1.0 + b * b) ** 1.5))

        dbg = None
        if draw_debug:
            dbg = bgr.copy()
            overlay = np.zeros_like(bev)
            xs_m = np.linspace(self.x_near_m, self.x_far_m, 40)
            if detected:
                yl = np.polyval(left_coeffs if left_ok else [center_coeffs[0], center_coeffs[1], center_coeffs[2] + lane_width * 0.5], xs_m)
                yr = np.polyval(right_coeffs if right_ok else [center_coeffs[0], center_coeffs[1], center_coeffs[2] - lane_width * 0.5], xs_m)
                py = self.bev_h - (xs_m - self.x_near_m) / self.xm_per_pix
                px_l = self.bev_w * 0.5 - yl / self.ym_per_pix
                px_r = self.bev_w * 0.5 - yr / self.ym_per_pix
                pts_l = np.vstack([px_l, py]).T
                pts_r = np.flipud(np.vstack([px_r, py]).T)
                poly = np.int32(np.vstack([pts_l, pts_r]))
                cv2.fillPoly(overlay, [poly], (0, 200, 80))
                warped_back = cv2.warpPerspective(overlay, self.M_inv, (self.img_w, self.img_h))
                dbg = cv2.addWeighted(dbg, 1.0, warped_back, 0.35, 0.0)
            cv2.putText(
                dbg,
                f"Lane det={detected} offset={lateral_offset:+.2f}m curv={curvature:+.4f}",
                (12, 28),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 180) if detected else (0, 0, 255),
                2,
                cv2.LINE_AA,
            )

        return LaneResult(
            detected=detected,
            left_detected=left_ok,
            right_detected=right_ok,
            left_coeffs=left_coeffs,
            right_coeffs=right_coeffs,
            center_coeffs=center_coeffs,
            lateral_offset_m=lateral_offset,
            heading_error_rad=heading_error,
            curvature=curvature,
            lane_width_m=float(lane_width),
            confidence=conf,
            debug_bgr=dbg,
        )
