"""Non-uniform stride pyramid (first component of SRP).

The P4->P5 downsampling convolution of the backbone (layer 7) and of the bottom-up path-aggregation neck (layer 20)
use stride 3 instead of 2, and the top-down upsampling at layer 11 uses a factor of 3 instead of 2, so the detection
strides become (8, 16, 48) instead of (8, 16, 32). Kernels stay 3x3, so every pretrained weight is loaded unchanged.
The input size must be divisible by 48 (e.g. 672, 768, 960, 1152, 1344).
"""
import copy

import torch
from ultralytics.nn.tasks import DetectionModel

STRIDE3_CONVS = (7, 20)      # P4->P5 downsampling: backbone (7) and bottom-up neck (20)
UPSAMPLE_X3 = 11             # P5->P4 upsampling in the top-down neck
DETECT_STRIDES = (8.0, 16.0, 48.0)
MARK = "srp"                 # key stored in model.yaml (also keeps the SRP settings for resuming / evaluation)


def _with_mark(yaml, settings=None):
    y = copy.deepcopy(yaml)
    y[MARK] = dict(settings or {})
    return y


def set_strides(model):
    """Apply the stride-3 P4->P5 transition to a YOLO26 DetectionModel (in place)."""
    for i in STRIDE3_CONVS:
        conv = model.model[i].conv
        assert conv.kernel_size == (3, 3) and conv.stride in ((2, 2), (3, 3)), (i, conv)
        conv.stride = (3, 3)
    up = model.model[UPSAMPLE_X3]
    assert isinstance(up, torch.nn.Upsample), up
    up.scale_factor = 3.0
    det = model.model[-1]
    det.stride = torch.tensor(DETECT_STRIDES)
    model.stride = det.stride.clone()
    det.bias_init()
    return model


def build_stride48(yaml, nc, weights=None, verbose=False, names=None, settings=None):
    """YOLO26 with detection strides 8/16/48; `weights` (a loaded YOLO26 model) are copied unchanged."""
    model = DetectionModel(_with_mark(yaml, settings), nc=nc, verbose=verbose)
    set_strides(model)
    if names:
        model.names = names          # before load: Ultralytics remaps pretrained class rows by class name
    if weights is not None:
        model.load(weights, verbose=verbose)
    return model
