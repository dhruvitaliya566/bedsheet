"""Re-label a recording with different thresholds, without running the pose model again.

  python tune.py out/clip_raw.csv                               # current thresholds
  python tune.py out/clip_raw.csv --shake-min-amp 0.3           # try a looser one
  python tune.py out/clip_raw.csv --sweep shake_min_amp 0.2 0.7 # see where events appear
"""
import argparse
import csv
import dataclasses

from bedsheet.motion import Params, analyze_rows, segments

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("raw_csv")
ap.add_argument("--sweep", nargs=3, metavar=("FIELD", "LO", "HI"), help="try 6 values of FIELD between LO and HI")
for f in dataclasses.fields(Params):
    ap.add_argument("--" + f.name.replace("_", "-"), type=float, default=None)
a = ap.parse_args()

rows = list(csv.DictReader(open(a.raw_csv)))
over = {f.name: getattr(a, f.name) for f in dataclasses.fields(Params) if getattr(a, f.name) is not None}
base = Params(**over)

def run(p, tag=""):
    ev = segments(analyze_rows(rows, p))
    counts = {}
    for e in ev:
        counts[e["label"]] = counts.get(e["label"], 0) + 1
    print(f"{tag:28s} events: {len(ev):2d}  " + ", ".join(f"{k} x{v}" for k, v in sorted(counts.items())))
    return ev

if a.sweep:
    field, lo, hi = a.sweep[0], float(a.sweep[1]), float(a.sweep[2])
    for i in range(6):
        v = lo + (hi - lo) * i / 5
        run(base.copy(**{field: v}), f"{field}={v:.2f}")
else:
    for e in run(base, "current"):
        print(f"   {e['label']:7s} {e['start']:6.1f}s -> {e['end']:6.1f}s  ({e['duration']}s)")
