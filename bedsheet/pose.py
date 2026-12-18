"""MediaPipe pose landmarker, CPU, video mode. Only the points this project needs."""
from __future__ import annotations

from pathlib import Path

import cv2

INDEX = {"left_shoulder": 11, "right_shoulder": 12, "left_elbow": 13, "right_elbow": 14,
         "left_wrist": 15, "right_wrist": 16, "left_hip": 23, "right_hip": 24}

MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
             "pose_landmarker_lite/float16/latest/pose_landmarker_lite.task")

HELP = (f"Pose model not found. Run:  python download_model.py\nor download {MODEL_URL}\n"
        "and save it as models/pose_landmarker_lite.task")

LIBS_HELP = ("MediaPipe could not load a system graphics library.\n"
             "On Linux / Colab / Codespaces run once:\n"
             "  sudo apt-get update && sudo apt-get install -y libegl1 libgles2 libgl1 libglib2.0-0\n"
             "and use headless OpenCV:\n"
             "  pip uninstall -y opencv-python opencv-contrib-python && pip install opencv-contrib-python-headless")


class PoseReader:
    def __init__(self, model_path: str | Path, infer_width: int = 640):
        model_path = Path(model_path)
        if not model_path.exists() or model_path.stat().st_size < 100_000:
            raise FileNotFoundError(HELP)
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions, vision
        self._mp = mp
        try:
            self._lm = vision.PoseLandmarker.create_from_options(vision.PoseLandmarkerOptions(
                base_options=BaseOptions(model_asset_path=str(model_path)),
                running_mode=vision.RunningMode.VIDEO, num_poses=1))
        except Exception as e:
            if any(s in str(e) for s in ("libEGL", "libGLES", "libGL.so", "libglib")):
                raise RuntimeError(f"{LIBS_HELP}\n\nOriginal error: {e}") from e
            raise
        self.infer_width = infer_width
        self._last_ms = -1

    def __call__(self, frame_bgr, t: float) -> dict | None:
        """Returns {'left_wrist': (x, y, visibility), ...} in pixels of the frame given, or None."""
        h, w = frame_bgr.shape[:2]
        img = frame_bgr
        sx = 1.0
        if w > self.infer_width:
            sx = self.infer_width / float(w)
            img = cv2.resize(frame_bgr, (self.infer_width, int(round(h * sx))), interpolation=cv2.INTER_AREA)
        ms = max(int(t * 1000), self._last_ms + 1)
        self._last_ms = ms
        res = self._lm.detect_for_video(
            self._mp.Image(image_format=self._mp.ImageFormat.SRGB,
                           data=cv2.cvtColor(img, cv2.COLOR_BGR2RGB)), ms)
        if not res.pose_landmarks:
            return None
        L = res.pose_landmarks[0]
        return {k: (L[i].x * w, L[i].y * h, float(L[i].visibility or 0.0)) for k, i in INDEX.items()}

    def close(self):
        try:
            self._lm.close()
        except Exception:
            pass
