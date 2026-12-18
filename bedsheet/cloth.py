"""How much large moving cloth there is, from plain frame differencing.

Waving an empty hand and shaking a sheet look similar to a pose model: the
wrists move the same way. A held sheet also puts a big moving patch of fabric
in the frame, and that is what this measures.

Output: moving area between and below the hands, as a share of the body box.
Cheap on CPU: everything runs on a small grayscale copy of the frame.
"""
from __future__ import annotations

import cv2
import numpy as np


class ClothMotion:
    def __init__(self, work_width: int = 160, diff_thresh: int = 12):
        self.w = work_width
        self.thr = diff_thresh
        self._prev = None

    def update(self, frame_bgr: np.ndarray, landmarks: dict | None) -> float:
        h, w = frame_bgr.shape[:2]
        scale = self.w / float(w)
        small = cv2.resize(frame_bgr, (self.w, max(1, int(round(h * scale)))), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        prev, self._prev = self._prev, gray
        if prev is None or prev.shape != gray.shape or not landmarks:
            return 0.0

        pts = [(x * scale, y * scale) for (x, y, v) in landmarks.values() if v >= 0.5]
        if len(pts) < 4:
            return 0.0
        xs, ys = [p[0] for p in pts], [p[1] for p in pts]
        pad = 0.35 * (max(xs) - min(xs) + 1)
        x0 = int(max(0, min(xs) - pad)); x1 = int(min(gray.shape[1], max(xs) + pad))
        y0 = int(max(0, min(ys) - pad)); y1 = int(min(gray.shape[0], max(ys) + pad * 1.5))
        if x1 - x0 < 4 or y1 - y0 < 4:
            return 0.0

        diff = cv2.absdiff(gray[y0:y1, x0:x1], prev[y0:y1, x0:x1])
        _, mask = cv2.threshold(diff, self.thr, 255, cv2.THRESH_BINARY)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        return float(cv2.countNonZero(mask)) / float(mask.size)
