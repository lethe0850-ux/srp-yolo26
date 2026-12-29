# SRP-YOLO26: Size-Aware Computation Reallocation in Feature Pyramids

Code for **Stride-Reallocated Pyramid (SRP)**, an architectural modification of
[Ultralytics YOLO26](https://docs.ultralytics.com/models/yolo26/) for small object detection in UAV imagery that
moves computation from the coarse pyramid level to the high-resolution level **without adding modules and without
increasing the total GFLOPs** at the same input size.

SRP has two components:

1. **Non-uniform stride pyramid.** The P4→P5 downsampling of the backbone (layer 7) and of the bottom-up neck
   (layer 20) uses stride 3 instead of 2, and the top-down upsampling (layer 11) uses ×3, so the detection strides
   become **8/16/48** instead of 8/16/32. Kernels stay 3×3, so all pretrained weights are reused.
2. **Reallocation to P3.** The computation released at P5 widens the hidden channels of the two C3k2 blocks at P3
   (layers 4 and 16) with a **function-preserving initialisation**. The width is chosen by a rule that uses only
   GFLOPs: the largest multiple of 8 such that SRP does not exceed the GFLOPs of YOLO26 at the same input size
   (YOLO26n → 56, YOLO26s → 104 at 960).

| Model (960 × 960, 10 classes) | Strides | P3 C3k2 width | GFLOPs | Parameters |
|---|---|---|---|---|
| YOLO26n | 8/16/32 | 32 | 13.961 | 2,538,260 |
| SRP-YOLO26n | 8/16/48 | 56 | 13.725 | 2,610,140 |
| YOLO26s | 8/16/32 | 64 | 51.942 | 9,955,604 |
| SRP-YOLO26s | 8/16/48 | 104 | 50.499 | 10,188,044 |

## Installation

```bash
pip install -r requirements.txt        # ultralytics==8.4.176, pycocotools
```

## Data

The datasets are not redistributed here; download them from their original providers and follow their terms of use.

| Dataset | Official source | Preparation |
|---|---|---|
| VisDrone2019-DET | https://github.com/VisDrone/VisDrone-Dataset (Task 1, object detection in images) | none: `--data VisDrone.yaml` makes Ultralytics download and convert it |
| UAVDT | https://sites.google.com/view/grli-uavdt (`UAV-benchmark-M` and `UAV-benchmark-MOTD_v1.0`) | `prepare_uavdt.py`, see below |

```bash
# UAVDT: extract both archives into one folder, then convert (one frame in ten, ignore regions in grey)
python prepare_uavdt.py --src /path/to/UAVDT --out datasets/uavdt
python train.py --model yolo26n.pt --data datasets/uavdt/uavdt.yaml --imgsz 960 --hidden auto --seed 42
```

In `uavdt.yaml` the `val` split is the UAVDT **test** set (1,667 images), so evaluate `last.pt`, as in the paper, and do
not select a checkpoint on it.

## Usage

Train (VisDrone2019-DET is downloaded and converted automatically by Ultralytics):

```bash
# SRP-YOLO26n, width chosen by the GFLOPs rule
python train.py --model yolo26n.pt --data VisDrone.yaml --imgsz 960 --hidden auto --seed 42
# SRP-YOLO26s
python train.py --model yolo26s.pt --data VisDrone.yaml --imgsz 960 --hidden 104 --seed 42
# baseline YOLO26n with the same recipe
python train.py --model yolo26n.pt --data VisDrone.yaml --imgsz 960 --baseline --seed 42
```

Validate (`--split test` = VisDrone test-dev; `--path o2m` = one-to-many branch + NMS, `--path o2o` = NMS-free
one-to-one branch):

```bash
python val.py --weights runs/srp/srp_960_s42/weights/last.pt --data VisDrone.yaml --imgsz 960 --split test --path o2m
```

GFLOPs, parameters and the width rule at other input sizes:

```bash
python flops.py --model yolo26n.pt --nc 10 --imgsz 768 960 1152
```

In Python:

```python
from ultralytics import YOLO
from srp import make_trainer, round_imgsz_to_48, select_hidden

base = YOLO("yolo26n.pt")
h, gf, budget = select_hidden(base.model, nc=10, imgsz=960)     # -> 56
round_imgsz_to_48()
base.train(trainer=make_trainer(h), data="VisDrone.yaml", imgsz=960, epochs=100, batch=8)
```

Notes

- The input size must be **divisible by 48** (e.g. 672, 768, 960, 1152, 1344). `round_imgsz_to_48()` makes
  Ultralytics round image sizes accordingly; call it before training, validation or prediction with an SRP model.
- When the input size changes, apply the width rule again (`select_hidden` / `--hidden auto`).
- Training recipe of the paper: COCO-pretrained YOLO26 weights, 100 epochs, batch 8, input 960, Ultralytics
  defaults otherwise, seeds 42 and 43.
- The paper reports AP with a COCO evaluator (pycocotools, up to 500 detections per image); the Ultralytics metric
  printed by `val.py` is close to it but not identical.

## Tests

```bash
python -m pytest -q tests       # strides, weight reuse, function preservation, gradients of new channels, width rule
```

## Citation

If you use this code, please cite the paper (citation will be added after publication):

> Size-Aware Computation Reallocation in Feature Pyramids for Small Object Detection in UAV Imagery without
> Increasing Computational Cost.

## License

AGPL-3.0, the same license as Ultralytics YOLO, on which this code builds.
