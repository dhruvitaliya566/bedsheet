"""Bed-sheet cleaning motion analysis from pose landmarks.

Pure numpy. No camera, no MediaPipe import here, so it can be unit tested and
re-run offline over a saved CSV of features (see tune.py).

Actions recognised now
----------------------
UNFOLD : hands start close together and spread apart (opening the sheet)
SHAKE  : both wrists rise and fall together, hands wide apart (dusting the sheet)
OTHER  : a person is visible but doing neither
NO_PERSON : no usable pose

Everything is measured in SHOULDER WIDTHS, so the numbers do not change when the
worker stands nearer to or further from the camera. That is what makes a webcam
test transfer to a CCTV camera later.

The thresholds in Params are STARTING POINTS. Tune them on your own recordings.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, asdict

import numpy as np

SHAKE, UNFOLD, OTHER, NO_PERSON = "SHAKE", "UNFOLD", "OTHER", "NO_PERSON"


@dataclass
class Params:
    window_s: float = 2.0          # length of the analysis window in seconds
    min_valid_frac: float = 0.6    # share of frames in the window that need a usable pose
    min_visibility: float = 0.5    # a landmark below this is treated as missing

    # shake
    shake_min_hz: float = 1.0      # slowest repeat rate counted as a shake
    shake_max_hz: float = 5.0      # fastest
    shake_min_amp: float = 0.45    # wrist rise and fall, peak to peak, in shoulder widths
    shake_min_sync: float = 0.40   # how closely the two wrists move together (-1..1)
    shake_min_apart: float = 0.90  # hands held apart by the sheet, in shoulder widths
    shake_fire: float = 0.80       # score needed to call it a shake

    # unfold
    unfold_start_max: float = 0.90  # hands start this close together ...
    unfold_end_min: float = 1.60    # ... and finish this far apart
    unfold_fire: float = 0.80

    # cloth (optional, from cloth.py; 0 disables the check)
    min_cloth: float = 0.0          # moving cloth area required, as a share of the body box

    def copy(self, **kw) -> "Params":
        d = asdict(self)
        d.update(kw)
        return Params(**d)


def features(landmarks: dict | None, t: float, p: Params, cloth: float = 0.0) -> dict:
    """One frame of raw numbers. landmarks: {'left_wrist': (x, y, visibility), ...} in pixels."""
    row = {"t": round(float(t), 3), "ly": "", "ry": "", "apart": "", "cloth": round(float(cloth), 4)}
    if not landmarks:
        return row

    def pt(name):
        v = landmarks.get(name)
        return (float(v[0]), float(v[1])) if v is not None and float(v[2]) >= p.min_visibility else None

    lw, rw = pt("left_wrist"), pt("right_wrist")
    ls, rs = pt("left_shoulder"), pt("right_shoulder")
    if not (lw and rw and ls and rs):
        return row
    sw = float(np.hypot(ls[0] - rs[0], ls[1] - rs[1]))
    if sw <= 1e-6:
        return row
    mid_y = (ls[1] + rs[1]) / 2.0
    # y grows downwards in an image; negate so "up" is positive, which reads better in plots
    row["ly"] = round(-(lw[1] - mid_y) / sw, 4)
    row["ry"] = round(-(rw[1] - mid_y) / sw, 4)
    row["apart"] = round(float(np.hypot(lw[0] - rw[0], lw[1] - rw[1])) / sw, 4)
    return row


class SheetMotionAnalyzer:
    """Feed it one frame at a time; it labels the last `window_s` seconds."""

    def __init__(self, params: Params | None = None):
        self.p = params or Params()
        self.buf: deque[dict] = deque()

    def push_landmarks(self, t: float, landmarks: dict | None, cloth: float = 0.0) -> dict:
        return self.push(features(landmarks, t, self.p, cloth))

    def push(self, row: dict) -> dict:
        """row comes from features() or from a saved CSV line."""
        self.buf.append(row)
        t = float(row["t"])
        while self.buf and t - float(self.buf[0]["t"]) > self.p.window_s:
            self.buf.popleft()
        return self._classify(t)

    # ------------------------------------------------------------------
    def _classify(self, t: float) -> dict:
        p = self.p
        rows = [r for r in self.buf if r.get("ly") not in ("", None)]
        out = {"t": round(t, 3), "label": NO_PERSON, "shake_score": 0.0, "unfold_score": 0.0,
               "freq_hz": 0.0, "amp": 0.0, "sync": 0.0, "apart": 0.0, "cloth": 0.0,
               "valid_frac": round(len(rows) / max(1, len(self.buf)), 2)}
        if not rows:
            return out

        apart = np.array([float(r["apart"]) for r in rows])
        cloth = np.array([float(r.get("cloth") or 0.0) for r in rows])
        out["apart"] = round(float(apart[-1]), 3)
        out["cloth"] = round(float(np.median(cloth)), 4)
        out["label"] = OTHER

        span = float(self.buf[-1]["t"]) - float(self.buf[0]["t"])
        if len(rows) < 8 or span < p.window_s * 0.6 or out["valid_frac"] < p.min_valid_frac:
            return out

        ts = np.array([float(r["t"]) for r in rows])
        ly = np.array([float(r["ly"]) for r in rows])
        ry = np.array([float(r["ry"]) for r in rows])

        amp = float(min(np.ptp(ly), np.ptp(ry)))
        lyd, ryd = ly - ly.mean(), ry - ry.mean()
        denom = float(np.linalg.norm(lyd) * np.linalg.norm(ryd))
        sync = float(np.dot(lyd, ryd) / denom) if denom > 1e-9 else 0.0
        freq = _repeat_rate(ts, (lyd + ryd) / 2.0, floor=p.shake_min_amp * 0.5)
        out.update(amp=round(amp, 3), sync=round(sync, 3), freq_hz=round(freq, 2))

        # --- shake: all four conditions have to hold, so the weakest one decides the score
        in_band = p.shake_min_hz <= freq <= p.shake_max_hz
        c_amp = min(1.0, amp / p.shake_min_amp)
        c_sync = min(1.0, max(0.0, sync) / p.shake_min_sync)
        c_apart = min(1.0, float(np.median(apart)) / p.shake_min_apart)
        c_cloth = 1.0 if p.min_cloth <= 0 else min(1.0, out["cloth"] / p.min_cloth)
        shake = min(c_amp, c_sync, c_apart, c_cloth) if in_band else 0.0

        # --- unfold: hands go from together to apart inside the window
        k = max(1, len(apart) // 4)
        first, last = float(np.median(apart[:k])), float(np.median(apart[-k:]))
        unfold = 0.0
        if first <= p.unfold_start_max * 1.15 and last >= p.unfold_end_min * 0.85:
            unfold = min(1.0, max(0.0, (last - first) / max(1e-6, p.unfold_end_min - p.unfold_start_max)))

        out["shake_score"], out["unfold_score"] = round(shake, 3), round(unfold, 3)
        if shake >= p.shake_fire:
            out["label"] = SHAKE
        elif unfold >= p.unfold_fire:
            out["label"] = UNFOLD
        return out


def _repeat_rate(ts: np.ndarray, sig: np.ndarray, floor: float) -> float:
    """Repeats per second, counted from sign changes with a dead band so jitter does not count."""
    if float(np.ptp(sig)) < floor:
        return 0.0
    hyst, state, cross = floor / 2.0, 0, []
    for t, v in zip(ts, sig):
        if v > hyst and state <= 0:
            if state == -1:
                cross.append(float(t))
            state = 1
        elif v < -hyst and state >= 0:
            if state == 1:
                cross.append(float(t))
            state = -1
    if len(cross) < 2 or cross[-1] <= cross[0]:
        return 0.0
    return (len(cross) - 1) / (2.0 * (cross[-1] - cross[0]))   # each crossing is half a cycle


def segments(rows: list[dict], min_len_s: float = 0.5, gap_s: float = 0.6) -> list[dict]:
    """Merge neighbouring frames with the same SHAKE/UNFOLD label into events."""
    out, cur = [], None
    for r in rows:
        lab, t = r["label"], float(r["t"])
        if lab in (SHAKE, UNFOLD):
            if cur and cur["label"] == lab and t - cur["end"] < gap_s:
                cur["end"] = t
            else:
                if cur:
                    out.append(cur)
                cur = {"label": lab, "start": t, "end": t}
        elif cur and t - cur["end"] >= gap_s:
            out.append(cur)
            cur = None
    if cur:
        out.append(cur)
    return [dict(s, duration=round(s["end"] - s["start"], 2))
            for s in out if s["end"] - s["start"] >= min_len_s]


def analyze_rows(raw_rows: list[dict], params: Params | None = None) -> list[dict]:
    """Re-run the labelling over saved raw features. Used by tune.py."""
    an = SheetMotionAnalyzer(params)
    return [an.push(r) for r in raw_rows]
