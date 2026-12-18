"""Run the bed-sheet detector over a recorded clip.

  python run_video.py clip.mp4
  python run_video.py clip.mp4 --no-video      # skip the annotated mp4 (faster)
"""
import argparse

from bedsheet.pipeline import process

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("video")
ap.add_argument("--model", default="models/pose_landmarker_lite.task")
ap.add_argument("--out", default="out")
ap.add_argument("--width", type=int, default=640)
ap.add_argument("--no-video", action="store_true", help="do not write the annotated mp4")
a = ap.parse_args()

process(source=a.video, model=a.model, out_dir=a.out, width=a.width, save_video=not a.no_video)
