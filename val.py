"""Validate a trained SRP-YOLO26 (or baseline) checkpoint with Ultralytics.

  python val.py --weights runs/srp/srp_960_s42/weights/last.pt --data VisDrone.yaml --imgsz 960 --split val
  python val.py --weights ... --split test        # VisDrone test-dev ('test' split of VisDrone.yaml)

--path o2m: one-to-many branch + NMS (main path of the paper); --path o2o: NMS-free one-to-one branch.
Note: the paper reports AP with a COCO evaluator (pycocotools, maxDets 500) on the converted labels; the Ultralytics
metric printed here is close to it but not identical (see the paper, Section 4.3).
"""
import argparse

from ultralytics import YOLO

from srp import round_imgsz_to_48

ap = argparse.ArgumentParser()
ap.add_argument("--weights", required=True)
ap.add_argument("--data", default="VisDrone.yaml")
ap.add_argument("--imgsz", type=int, default=960)
ap.add_argument("--split", default="val")
ap.add_argument("--path", default="o2m", choices=["o2m", "o2o"])
ap.add_argument("--max-det", type=int, default=500)
a = ap.parse_args()

round_imgsz_to_48()
m = YOLO(a.weights)
r = m.val(data=a.data, imgsz=a.imgsz, split=a.split, batch=1, conf=0.001, iou=0.7, max_det=a.max_det,
          nms=a.path == "o2m", plots=False)
print(f"mAP50-95 {r.box.map * 100:.2f} | mAP50 {r.box.map50 * 100:.2f}")
