"""Two-stage ByteTrack-style 2D multi-object tracker using IoU + Hungarian matching."""

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
from scipy.optimize import linear_sum_assignment


def iou_matrix(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    """Compute pairwise IoU between Nx4 and Mx4 [x1, y1, x2, y2] arrays."""
    if len(boxes_a) == 0 or len(boxes_b) == 0:
        return np.zeros((len(boxes_a), len(boxes_b)), dtype=np.float32)

    ax1, ay1, ax2, ay2 = boxes_a[:, 0:1], boxes_a[:, 1:2], boxes_a[:, 2:3], boxes_a[:, 3:4]
    bx1, by1, bx2, by2 = boxes_b[:, 0], boxes_b[:, 1], boxes_b[:, 2], boxes_b[:, 3]

    ix1 = np.maximum(ax1, bx1)
    iy1 = np.maximum(ay1, by1)
    ix2 = np.minimum(ax2, bx2)
    iy2 = np.minimum(ay2, by2)

    iw = np.maximum(0.0, ix2 - ix1)
    ih = np.maximum(0.0, iy2 - iy1)
    inter = iw * ih

    area_a = np.maximum(1.0, (ax2 - ax1) * (ay2 - ay1))
    area_b = np.maximum(1.0, (bx2 - bx1) * (by2 - by1))
    return inter / (area_a + area_b - inter + 1e-6)


@dataclass
class Track2D:
    track_id: int
    box: np.ndarray  # [x1, y1, x2, y2]
    vel: np.ndarray  # [dx, dy] per frame
    class_name: str
    score: float
    age: int = 1
    hits: int = 1
    misses: int = 0

    def predict(self) -> None:
        self.box = self.box + np.array([self.vel[0], self.vel[1], self.vel[0], self.vel[1]], dtype=np.float32)
        self.age += 1
        self.misses += 1

    def update(self, new_box: np.ndarray, class_name: str, score: float) -> None:
        old_cx = 0.5 * (self.box[0] + self.box[2])
        old_cy = 0.5 * (self.box[1] + self.box[3])
        new_cx = 0.5 * (new_box[0] + new_box[2])
        new_cy = 0.5 * (new_box[1] + new_box[3])
        self.vel = 0.6 * self.vel + 0.4 * np.array([new_cx - old_cx, new_cy - old_cy], dtype=np.float32)
        self.box = new_box.astype(np.float32, copy=True)
        self.class_name = class_name
        self.score = float(score)
        self.hits += 1
        self.misses = 0


class ByteTrack2D:
    """Two-stage (high-conf then low-conf) IoU multi-object tracker."""

    def __init__(
        self,
        high_thresh: float = 0.45,
        low_thresh: float = 0.20,
        iou_thresh: float = 0.25,
        max_age: int = 15,
    ) -> None:
        self.high_thresh = high_thresh
        self.low_thresh = low_thresh
        self.iou_thresh = iou_thresh
        self.max_age = max_age
        self._next_id = 1
        self._tracks: Dict[int, Track2D] = {}

    def _match(
        self, track_ids: List[int], det_indices: List[int], det_boxes: np.ndarray
    ) -> Tuple[List[Tuple[int, int]], List[int], List[int]]:
        if not track_ids or not det_indices:
            return [], track_ids, det_indices

        t_boxes = np.stack([self._tracks[tid].box for tid in track_ids], axis=0)
        d_boxes = det_boxes[det_indices]
        ious = iou_matrix(t_boxes, d_boxes)
        row_ind, col_ind = linear_sum_assignment(1.0 - ious)

        matched: List[Tuple[int, int]] = []
        unmatched_t = set(range(len(track_ids)))
        unmatched_d = set(range(len(det_indices)))
        for r, c in zip(row_ind, col_ind):
            if ious[r, c] >= self.iou_thresh:
                matched.append((track_ids[r], det_indices[c]))
                unmatched_t.discard(r)
                unmatched_d.discard(c)

        return (
            matched,
            [track_ids[r] for r in sorted(unmatched_t)],
            [det_indices[c] for c in sorted(unmatched_d)],
        )

    def update(self, detections: List[Tuple[float, float, float, float, float, str]]) -> List[Track2D]:
        """Update tracks with list of (x1, y1, x2, y2, score, class_name)."""
        for trk in self._tracks.values():
            trk.predict()

        if not detections:
            dead = [tid for tid, t in self._tracks.items() if t.misses > self.max_age]
            for tid in dead:
                del self._tracks[tid]
            return [t for t in self._tracks.values() if t.misses == 0]

        det_boxes = np.array([d[:4] for d in detections], dtype=np.float32)
        high_idx = [i for i, d in enumerate(detections) if d[4] >= self.high_thresh]
        low_idx = [i for i, d in enumerate(detections) if self.low_thresh <= d[4] < self.high_thresh]

        all_tids = list(self._tracks.keys())
        matched1, rem_tids, rem_high = self._match(all_tids, high_idx, det_boxes)
        for tid, di in matched1:
            self._tracks[tid].update(det_boxes[di], detections[di][5], detections[di][4])

        # Stage 2: recover occluded tracks using low-confidence detections
        matched2, _, _ = self._match(rem_tids, low_idx, det_boxes)
        for tid, di in matched2:
            self._tracks[tid].update(det_boxes[di], detections[di][5], detections[di][4])

        # Spawn new tracks from unmatched high-confidence detections
        for di in rem_high:
            tid = self._next_id
            self._next_id += 1
            self._tracks[tid] = Track2D(
                track_id=tid,
                box=det_boxes[di].copy(),
                vel=np.zeros(2, dtype=np.float32),
                class_name=detections[di][5],
                score=detections[di][4],
            )

        dead = [tid for tid, t in self._tracks.items() if t.misses > self.max_age]
        for tid in dead:
            del self._tracks[tid]

        return [t for t in self._tracks.values() if t.misses == 0]
