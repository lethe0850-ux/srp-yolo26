"""GFLOPs and parameters of YOLO26 vs SRP-YOLO26, and the width rule, at one or more input sizes.

  python flops.py --model yolo26n.pt --nc 10 --imgsz 960
  python flops.py --model yolo26s.pt --nc 10 --imgsz 768 960 1152
"""
import argparse

from ultralytics import YOLO
from ultralytics.nn.tasks import DetectionModel

from srp import build_srp, select_hidden
from srp.width_rule import gflops

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="yolo26n.pt")
ap.add_argument("--nc", type=int, default=10, help="number of classes of the target dataset (VisDrone: 10)")
ap.add_argument("--imgsz", type=int, nargs="+", default=[960])
a = ap.parse_args()

w = YOLO(a.model).model
base = DetectionModel(dict(w.yaml), nc=a.nc, verbose=False)
base.load(w, verbose=False)
count = lambda m: sum(p.numel() for p in m.parameters())  # noqa: E731
for s in a.imgsz:
    assert s % 48 == 0, f"{s} is not divisible by 48"
    h, gf, budget = select_hidden(w, a.nc, s)
    srp = build_srp(dict(w.yaml), a.nc, h, w)
    print(f"imgsz {s}: YOLO26 {budget:.3f} GFLOPs, {count(base):,} params | SRP hidden {h}: {gf:.3f} GFLOPs "
          f"({100 * (gf / budget - 1):+.1f}%), {count(srp):,} params, strides {srp.stride.tolist()}")
