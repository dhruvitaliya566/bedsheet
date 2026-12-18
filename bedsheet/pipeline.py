"""Run the detector over any frame source (webcam, video file, CCTV RTSP stream)."""
from __future__ import annotations

import csv
import time
from pathlib import Path

import cv2

from .cloth import ClothMotion
from .motion import Params, SheetMotionAnalyzer, features, segments

COLOR = {"SHAKE": (40, 150, 255), "UNFOLD": (60, 200, 90),
         "OTHER": (200, 200, 200), "NO_PERSON": (130, 130, 130)}
PAIRS = [("left_shoulder", "right_shoulder"), ("left_shoulder", "left_elbow"), ("left_elbow", "left_wrist"),
         ("right_shoulder", "right_elbow"), ("right_elbow", "right_wrist"),
         ("left_shoulder", "left_hip"), ("right_shoulder", "right_hip"), ("left_hip", "right_hip")]
RAW_COLS = ["t", "ly", "ry", "apart", "cloth"]
OUT_COLS = ["t", "label", "shake_score", "unfold_score", "freq_hz", "amp", "sync", "apart", "cloth", "valid_frac"]


def open_source(source):
    """source: 0/1/... for a webcam, a file path, or an rtsp:// URL for CCTV."""
    src = int(source) if str(source).isdigit() else str(source)
    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        raise SystemExit(f"Could not open the video source: {source}")
    return cap, isinstance(src, str) and not str(src).startswith("rtsp")


def draw(frame, lms, r, fps_text=""):
    h, w = frame.shape[:2]
    if lms:
        for a, b in PAIRS:
            pa, pb = lms.get(a), lms.get(b)
            if pa and pb and pa[2] >= 0.5 and pb[2] >= 0.5:
                cv2.line(frame, (int(pa[0]), int(pa[1])), (int(pb[0]), int(pb[1])), (90, 90, 90), 2, cv2.LINE_AA)
        for k, (x, y, v) in lms.items():
            if v >= 0.5:
                cv2.circle(frame, (int(x), int(y)), 6 if "wrist" in k else 3,
                           (0, 230, 255) if "wrist" in k else (150, 220, 150), -1, cv2.LINE_AA)
    c = COLOR.get(r["label"], (200, 200, 200))
    cv2.rectangle(frame, (0, 0), (w, 56), (18, 18, 18), -1)
    cv2.putText(frame, f"{r['label']}   shake {r['shake_score']:.2f}   unfold {r['unfold_score']:.2f}",
                (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, c, 2, cv2.LINE_AA)
    cv2.putText(frame, f"{r['freq_hz']:.1f} Hz  amp {r['amp']:.2f}  sync {r['sync']:+.2f}  "
                       f"apart {r['apart']:.2f}  cloth {r['cloth']:.3f}  {fps_text}",
                (10, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (225, 225, 225), 1, cv2.LINE_AA)
    return frame


def process(source=0, model="models/pose_landmarker_lite.task", out_dir="out", name=None,
            width=640, seconds=0.0, save_video=False, show=False, params: Params | None = None,
            progress=True):
    """Returns (raw_rows, labelled_rows, events, paths)."""
    from .pose import PoseReader

    cap, is_file = open_source(source)
    fps = cap.get(cv2.CAP_PROP_FPS) or 0
    if not (1 <= fps <= 240):
        fps = 30.0
    name = name or ((Path(str(source)).stem if is_file else "webcam") + time.strftime("_%Y%m%d_%H%M%S"))
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    pose, cloth = PoseReader(model, infer_width=width), ClothMotion()
    an = SheetMotionAnalyzer(params)
    p = an.p
    raw, labelled, writer, n, t0, ms = [], [], None, 0, time.time(), 0.0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            t = (n / fps) if is_file else (time.time() - t0)
            if seconds and t > seconds:
                break
            h, w = frame.shape[:2]
            if w > width:
                frame = cv2.resize(frame, (width, int(round(h * width / w))), interpolation=cv2.INTER_AREA)
            t1 = time.perf_counter()
            lms = pose(frame, t)
            ms = (time.perf_counter() - t1) * 1000 if n == 0 else 0.9 * ms + 0.1 * (time.perf_counter() - t1) * 1000
            c = cloth.update(frame, lms)
            row = features(lms, t, p, c)
            r = an.push(row)
            raw.append(row)
            labelled.append(r)
            if save_video or show:
                vis = draw(frame, lms, r, f"{ms:.0f} ms/frame")
                if save_video:
                    if writer is None:
                        writer = cv2.VideoWriter(str(out / f"{name}_annotated.mp4"),
                                                 cv2.VideoWriter_fourcc(*"mp4v"), fps, (vis.shape[1], vis.shape[0]))
                    writer.write(vis)
                if show:
                    cv2.imshow("bed-sheet R&D  (q to quit)", vis)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break
            n += 1
            if progress and n % 100 == 0:
                print(f"  {n} frames, {t:.1f}s, {ms:.0f} ms/frame", flush=True)
    finally:
        cap.release()
        pose.close()
        if writer is not None:
            writer.release()
        if show:
            cv2.destroyAllWindows()

    if not labelled:
        raise SystemExit("No frames were read from the source.")
    ev = segments(labelled)
    paths = {"raw": out / f"{name}_raw.csv", "signals": out / f"{name}_signals.csv",
             "events": out / f"{name}_events.csv"}
    if save_video:
        paths["video"] = out / f"{name}_annotated.mp4"
    _csv(paths["raw"], RAW_COLS, raw)
    _csv(paths["signals"], OUT_COLS, labelled)
    _csv(paths["events"], ["label", "start", "end", "duration"], ev)
    report(labelled, ev, ms, paths)
    return raw, labelled, ev, paths


def _csv(path, cols, rows):
    with open(path, "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        wr.writeheader()
        wr.writerows(rows)


def report(labelled, events, ms, paths=None):
    seen = sum(1 for r in labelled if r["label"] != "NO_PERSON") / len(labelled)
    print(f"\n{len(labelled)} frames, {labelled[-1]['t']:.1f}s, pose found in {seen:.0%} of frames, "
          f"~{ms:.0f} ms/frame on CPU")
    print(f"Events: {len(events)}")
    for e in events:
        print(f"   {e['label']:7s} {e['start']:6.1f}s -> {e['end']:6.1f}s   ({e['duration']}s)")
    if not events:
        print("   none. Check *_signals.csv: amp/sync/apart show which condition failed.")
    if paths:
        print("\nFiles:")
        for k, v in paths.items():
            print(f"   {k:8s} {v}")
