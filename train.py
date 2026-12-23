"""Train SRP-YOLO26 (or the YOLO26 baseline) with Ultralytics.

Examples
  python train.py --model yolo26n.pt --data VisDrone.yaml --imgsz 960 --hidden auto --seed 42
  python train.py --model yolo26s.pt --data VisDrone.yaml --imgsz 960 --hidden 104
  python train.py --model yolo26n.pt --data VisDrone.yaml --imgsz 960 --baseline      # unmodified YOLO26

--hidden auto applies the width rule (largest multiple of 8 with GFLOPs <= baseline at --imgsz).
--imgsz must be divisible by 48. The recipe of the paper: 100 epochs, batch 8, Ultralytics defaults otherwise.
"""
import argparse

from ultralytics import YOLO
from ultralytics.data.utils import check_det_dataset

from srp import make_trainer, round_imgsz_to_48, select_hidden

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="yolo26n.pt", help="COCO-pretrained YOLO26 weights (yolo26n.pt / yolo26s.pt)")
ap.add_argument("--data", default="VisDrone.yaml")
ap.add_argument("--imgsz", type=int, default=960)
ap.add_argument("--hidden", default="auto", help="P3 C3k2 hidden width, or 'auto' for the width rule")
ap.add_argument("--baseline", action="store_true", help="train the unmodified YOLO26 instead of SRP")
ap.add_argument("--epochs", type=int, default=100)
ap.add_argument("--batch", type=int, default=8)
ap.add_argument("--seed", type=int, default=42)
ap.add_argument("--project", default="runs/srp")
ap.add_argument("--name", default=None)
a = ap.parse_args()

assert a.imgsz % 48 == 0, "SRP needs an input size divisible by 48 (e.g. 672, 768, 960, 1152, 1344)"
model = YOLO(a.model)
kw = {}
if not a.baseline:
    data = check_det_dataset(a.data)
    nc = len(data["names"])
    names = data["names"] if isinstance(data["names"], dict) else dict(enumerate(data["names"]))
    if a.hidden == "auto":
        h, gf, budget = select_hidden(model.model, nc, a.imgsz, names=names)
        print(f"width rule at {a.imgsz}: hidden = {h} ({gf:.3f} GFLOPs <= baseline {budget:.3f})")
    else:
        h = int(a.hidden)
    kw["trainer"] = make_trainer(h)
    round_imgsz_to_48()
name = a.name or (f"baseline_{a.imgsz}_s{a.seed}" if a.baseline else f"srp_{a.imgsz}_s{a.seed}")
model.train(data=a.data, imgsz=a.imgsz, epochs=a.epochs, batch=a.batch, seed=a.seed, deterministic=True,
            project=a.project, name=name, exist_ok=True, **kw)
