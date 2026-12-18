# Bed-sheet cleaning detection (R&D)

Detects two actions in video, on CPU, with no training data:

| Label | What it means | How it is decided |
|---|---|---|
| `UNFOLD` | the worker opens the sheet out | hands start close together and end far apart |
| `SHAKE` | the worker shakes dust off the sheet | both wrists rise and fall **together**, 1-5 times a second, hands held apart |
| `OTHER` | a person is visible, doing neither | |
| `NO_PERSON` | no usable pose in the frame | |

Everything is measured in **shoulder widths**, so standing nearer to or further from the camera does
not change the numbers. A webcam stands in for CCTV now; the same code takes an `rtsp://` URL later.

This is a standalone R&D project. It does not touch the CARE LOOP dashboard or its database.

## Install

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
source .venv/bin/activate       # Linux / Mac
pip install -r requirements.txt
python download_model.py        # only if models/pose_landmarker_lite.task is missing
```

## Use

```bash
python run_webcam.py                    # live window, press q to quit
python run_webcam.py --seconds 30 --save-video
python run_video.py clip.mp4            # a clip you recorded
python run_webcam.py --source rtsp://user:pass@192.168.1.50:554/stream1   # CCTV, later
python -m pytest tests -q               # 14 tests on synthetic signals
```

Everything lands in `out/`:

- `*_signals.csv` - one line per frame: label, scores, and the raw measurements behind them
- `*_events.csv` - the unfold / shake events it found, with start and end times
- `*_raw.csv` - the measurements only, for re-tuning without re-running the pose model
- `*_annotated.mp4` - the video with the skeleton and the live label drawn on it

## Tuning

The thresholds in `bedsheet/motion.py` (class `Params`) are **starting points, not tested on real
footage**. Record your clips first, then tune against them:

```bash
python tune.py out/clip_raw.csv                                 # events with the current settings
python tune.py out/clip_raw.csv --sweep shake_min_amp 0.2 0.7   # where do events start appearing
python tune.py out/clip_raw.csv --shake-min-amp 0.3 --shake-min-apart 0.7
```

`tune.py` replays the saved measurements, so a sweep takes a second instead of re-processing the video.

When an action is missed, open `*_signals.csv` at that moment and read across:

| Column | Meaning | Why it blocks a SHAKE |
|---|---|---|
| `amp` | how far the wrists travel up and down | below `shake_min_amp` (0.45) |
| `sync` | do both wrists move together (-1 to +1) | below `shake_min_sync` (0.40) |
| `apart` | gap between the hands | below `shake_min_apart` (0.90) |
| `freq_hz` | shakes per second | outside 1.0 - 5.0 |
| `cloth` | moving fabric area near the body | only used if `min_cloth` > 0 |
| `valid_frac` | share of frames with a usable pose | below 0.6 means the pose is being lost |

## Recording clips at home

- Camera 1.5-2.5 m from the bed, both arms in frame, decent light.
- A sheet that contrasts with the bed colour.
- 20-30 seconds per clip. Record 3 of each:
  - unfolding the sheet
  - shaking it: slow, medium, fast
  - **not** cleaning: smoothing, tucking in, moving a pillow, walking past, waving
- Then 2-3 more from a high corner angle, the way CCTV will see it.

The last two groups matter most. They are what tells you the false-alarm rate.

## Telling a sheet shake from a bare-handed wave

`bedsheet/cloth.py` measures how much large moving fabric is near the body, by frame differencing on
a small grayscale copy of the image. It is recorded in every CSV but **switched off** as a condition
(`min_cloth = 0`). Look at the `cloth` column in your own clips first, then switch it on:

```bash
python tune.py out/clip_raw.csv --min-cloth 0.05
```

## Known limits

- The pose model needs to see the upper body. A bed or another person in the way breaks it.
- A high CCTV angle makes the worker small, and pose accuracy drops. Test that angle early.
- Hospital footage shows patients. Where the video goes is a privacy question for the customer.
- The later goal (did the worker put the *same* sheet back on) is **not** in here. That needs sheet
  appearance matching, which is a separate piece of work.

## Layout

```
bedsheet/motion.py     the detector: features and labelling (pure numpy, unit tested)
bedsheet/cloth.py      moving-fabric signal from frame differencing
bedsheet/pose.py       MediaPipe pose wrapper, CPU, video mode
bedsheet/pipeline.py   reads a source, runs everything, writes the CSVs and the video
run_webcam.py          live webcam or CCTV
run_video.py           a recorded clip
tune.py                replay saved measurements with different thresholds
colab_bedsheet.ipynb   Colab: upload or record a clip, run, plot, sweep
tests/test_motion.py   14 synthetic tests, no camera needed
```
