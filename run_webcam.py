"""Run the bed-sheet detector on a live webcam (stands in for CCTV for now).

  python run_webcam.py                      # live window, q to quit
  python run_webcam.py --seconds 30         # stop after 30s
  python run_webcam.py --source rtsp://user:pass@192.168.1.50:554/stream1    # a real CCTV camera

Stand 1.5-2.5 m from the bed with both arms in view.
"""
import argparse

from bedsheet.pipeline import process

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--source", default="0", help="webcam index, or an rtsp:// URL for CCTV")
ap.add_argument("--model", default="models/pose_landmarker_lite.task")
ap.add_argument("--out", default="out")
ap.add_argument("--width", type=int, default=640)
ap.add_argument("--seconds", type=float, default=0, help="0 = until you press q")
ap.add_argument("--no-show", action="store_true", help="no window (servers, Codespaces)")
ap.add_argument("--save-video", action="store_true")
a = ap.parse_args()

process(source=a.source, model=a.model, out_dir=a.out, width=a.width, seconds=a.seconds,
        show=not a.no_show, save_video=a.save_video, progress=a.no_show)
