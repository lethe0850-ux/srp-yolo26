"""Width rule (Eq. 6 of the paper): h* = the largest multiple of 8 such that GFLOPs(SRP(h)) <= GFLOPs(YOLO26) at the
same input size. The rule uses only GFLOPs (Ultralytics get_flops), never an accuracy result, and is applied again
whenever the input size changes."""
from ultralytics.nn.tasks import DetectionModel
from ultralytics.utils.torch_utils import get_flops

from srp.widen import build_srp


def gflops(model, imgsz):
    return get_flops(model, imgsz)


def select_hidden(weights_model, nc, imgsz=960, step=8, h_max=512, names=None):
    """Return (h*, GFLOPs of SRP(h*), GFLOPs of the baseline) for a loaded YOLO26 model at `imgsz`."""
    yaml = weights_model.yaml
    base = DetectionModel(dict(yaml), nc=nc, verbose=False)
    base.load(weights_model, verbose=False)
    budget = gflops(base, imgsz)
    c0 = base.model[4].c
    best, best_gf = None, None
    h = c0
    while h <= h_max:
        gf = gflops(build_srp(dict(yaml), nc, h, weights_model, names=names), imgsz)
        if gf > budget:
            break
        best, best_gf = h, gf
        h += step
    return best, best_gf, budget
