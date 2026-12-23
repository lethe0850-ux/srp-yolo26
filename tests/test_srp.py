"""Checks of the SRP construction (CPU, a few seconds; downloads yolo26n.pt on first use).

  python -m pytest -q tests
"""
import copy
import os

import pytest
import torch
from ultralytics import YOLO
from ultralytics.nn.tasks import DetectionModel

from srp import apply_widening, build_stride48, select_hidden

WEIGHTS = os.environ.get("SRP_WEIGHTS", "yolo26n.pt")
NC = 10


def flat(o):
    if torch.is_tensor(o):
        return [o]
    if isinstance(o, dict):
        return [t for v in o.values() for t in flat(v)]
    if isinstance(o, (list, tuple)):
        return [t for v in o for t in flat(v)]
    return []


@pytest.fixture(scope="module")
def stock():
    return YOLO(WEIGHTS).model.float().eval()


def test_strides_and_all_weights_reused(stock):
    m = build_stride48(dict(stock.yaml), NC, stock)
    assert m.model[-1].stride.tolist() == [8.0, 16.0, 48.0]
    assert m.model[7].conv.stride == (3, 3) and m.model[20].conv.stride == (3, 3)
    assert m.model[11].scale_factor == 3.0
    ref = DetectionModel(dict(stock.yaml), nc=NC, verbose=False)
    ref.load(stock, verbose=False)
    assert sum(p.numel() for p in m.parameters()) == sum(p.numel() for p in ref.parameters())


def test_widening_preserves_the_function(stock):
    narrow = build_stride48(dict(stock.yaml), NC, stock).eval()
    wide = apply_widening(copy.deepcopy(narrow), 56).eval()
    assert wide.model[4].c == 56 and wide.model[16].c == 56
    x = torch.rand(1, 3, 480, 480)
    with torch.no_grad():
        diffs = [float((a - b).abs().max()) for a, b in zip(flat(narrow(x)), flat(wide(x)))]
    assert max(diffs) < 1e-3, diffs


def test_new_channels_receive_gradients(stock):
    narrow = build_stride48(dict(stock.yaml), NC, stock)
    wide = apply_widening(copy.deepcopy(narrow), 56).train()
    sum(t.float().pow(2).mean() for t in flat(wide(torch.rand(1, 3, 288, 288)))).backward()
    c_old = narrow.model[4].c
    new_in = torch.cat([torch.arange(c_old, 56), torch.arange(56 + c_old, 112)])
    g = wide.model[4].cv2.conv.weight.grad          # into the block output, from the hidden channels
    assert g[:, new_in].abs().sum() > 0              # the zero-initialised weights from new channels do learn


def test_width_rule_n960(stock):
    h, gf, budget = select_hidden(stock, NC, 960)
    assert h == 56 and gf <= budget
