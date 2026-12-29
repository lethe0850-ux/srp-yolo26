"""Convert UAVDT (UAV-benchmark-M, DET task) to the YOLO layout used in the paper.

Download from the authors' page, https://sites.google.com/view/grli-uavdt, and extract into one folder:
  UAV-benchmark-M.zip          frames       (M0101/img000001.jpg, ...)
  UAV-benchmark-MOTD_v1.0.zip  annotations  (M0101_gt_whole.txt, M0101_gt_ignore.txt, ...)

  python prepare_uavdt.py --src /path/to/UAVDT --out datasets/uavdt

Protocol: standard split (30 training / 20 test sequences), one frame in ten, ignore regions filled with grey (114) in
both splits. Car, truck and bus keep the VisDrone class ids (3, 5, 8), so the 10-class head and the GFLOPs are the same
as on VisDrone. The test frames are written to the 'val' split (expected: 1,667 images, 37,817 boxes).
"""
import argparse
import re
from pathlib import Path

import cv2
import numpy as np
import yaml

TEST_SEQS = ("M0203", "M0205", "M0208", "M0209", "M0403", "M0601", "M0602", "M0606", "M0701", "M0801",
             "M0802", "M1001", "M1004", "M1007", "M1009", "M1101", "M1301", "M1302", "M1303", "M1401")
CAT_TO_VISDRONE = {1: 3, 2: 5, 3: 8}  # car, truck, bus
NAMES = ["pedestrian", "people", "bicycle", "car", "van", "truck", "tricycle", "awning-tricycle", "bus", "motor"]


def find_layout(root):
    """Frame folders and annotation files of every sequence, wherever they are below `root`."""
    root, seqs = Path(root), {}
    for d in root.rglob("M*"):
        if d.is_dir() and re.match(r"^M\d{4}$", d.name) and any(d.glob("img*.jpg")):
            seqs.setdefault(d.name, d)
    gts = {p.name[:5]: p for p in root.rglob("M*_gt_whole.txt")}
    ign = {p.name[:5]: p for p in root.rglob("M*_gt_ignore.txt")}
    return seqs, gts, ign


def read_gt(path):
    """Rows: frame, target id, left, top, width, height, out of view, occlusion, category."""
    if path is None or path.stat().st_size == 0:
        return np.zeros((0, 9))
    a = np.loadtxt(path, delimiter=",", ndmin=2)
    return a if a.shape[1] >= 6 else np.zeros((0, 9))


def convert(src, out, step=10, expect_total=50):
    """Write images/, labels/ and uavdt.yaml to `out`; returns {split: (images, boxes)}."""
    seqs, gts, ign = find_layout(src)
    assert expect_total is None or len(seqs) == expect_total, f"found {len(seqs)} sequences, expected {expect_total}"
    assert set(seqs) <= set(gts), f"no gt_whole.txt for {sorted(set(seqs) - set(gts))}"
    out, stats = Path(out).resolve(), {"train": [0, 0], "val": [0, 0]}
    for split in stats:
        for kind in ("images", "labels"):
            (out / kind / split).mkdir(parents=True, exist_ok=True)
    for seq in sorted(seqs):
        split = "val" if seq in TEST_SEQS else "train"
        gt, ignore = read_gt(gts[seq]), read_gt(ign.get(seq))
        for p in sorted(seqs[seq].glob("img*.jpg")):
            f = int(re.sub(r"\D", "", p.stem))
            if (f - 1) % step:
                continue
            img = cv2.imread(str(p))
            H, W = img.shape[:2]
            for x, y, w, h in ignore[ignore[:, 0] == f][:, 2:6]:
                x1, y1 = max(int(np.floor(x)), 0), max(int(np.floor(y)), 0)
                x2, y2 = min(int(np.ceil(x + w)), W), min(int(np.ceil(y + h)), H)
                if x2 > x1 and y2 > y1:
                    img[y1:y2, x1:x2] = 114
            lines = []
            for r in gt[gt[:, 0] == f]:
                x, y, w, h, cat = r[2], r[3], r[4], r[5], int(r[8]) if len(r) > 8 else 1
                x1, y1, x2, y2 = max(x, 0), max(y, 0), min(x + w, W), min(y + h, H)
                if x2 <= x1 or y2 <= y1 or cat not in CAT_TO_VISDRONE:
                    continue
                lines.append(f"{CAT_TO_VISDRONE[cat]} {(x1 + x2) / 2 / W:.6f} {(y1 + y2) / 2 / H:.6f} "
                             f"{(x2 - x1) / W:.6f} {(y2 - y1) / H:.6f}\n")
            stem = f"{seq}_{f:06d}"
            cv2.imwrite(str(out / "images" / split / f"{stem}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
            (out / "labels" / split / f"{stem}.txt").write_text("".join(lines))
            stats[split][0] += 1
            stats[split][1] += len(lines)
    cfg = {"path": str(out), "train": "images/train", "val": "images/val", "names": dict(enumerate(NAMES))}
    (out / "uavdt.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    return {k: tuple(v) for k, v in stats.items()}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="folder with the extracted UAVDT archives")
    ap.add_argument("--out", required=True)
    ap.add_argument("--step", type=int, default=10, help="keep one frame in `step`")
    a = ap.parse_args()
    for split, (n, boxes) in convert(a.src, a.out, a.step).items():
        print(f"{split}: {n} images, {boxes} boxes")
    print(f"train with: --data {a.out}/uavdt.yaml")
