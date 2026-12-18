"""Download the MediaPipe pose model into models/ (about 5.5 MB). Not needed if the file is already there."""
import urllib.request
from pathlib import Path

URL = ("https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
       "pose_landmarker_lite/float16/latest/pose_landmarker_lite.task")
dest = Path(__file__).parent / "models" / "pose_landmarker_lite.task"
dest.parent.mkdir(parents=True, exist_ok=True)
if dest.exists() and dest.stat().st_size > 100_000:
    print(f"Already here: {dest} ({dest.stat().st_size/1e6:.1f} MB)")
else:
    print(f"Downloading {URL}")
    urllib.request.urlretrieve(URL, dest)
    print(f"Saved {dest} ({dest.stat().st_size/1e6:.1f} MB)")
