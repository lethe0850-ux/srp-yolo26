"""Ultralytics trainer for SRP-YOLO26 and a helper that makes image-size checks round to multiples of 48."""
from ultralytics.models.yolo.detect import DetectionTrainer

from srp.widen import build_srp


def make_trainer(hidden):
    """Trainer class that builds SRP-YOLO26 with P3 hidden width `hidden`:
    YOLO('yolo26n.pt').train(trainer=make_trainer(56), data='VisDrone.yaml', imgsz=960, ...)"""

    class SRPTrainer(DetectionTrainer):
        HIDDEN = int(hidden)

        def get_model(self, cfg=None, weights=None, verbose=True):
            yaml = cfg if isinstance(cfg, dict) else (weights.yaml if weights is not None else None)
            if yaml is None:
                raise ValueError("SRP needs a YOLO26 starting point, e.g. YOLO('yolo26n.pt')")
            return build_srp(yaml, self.data["nc"], self.HIDDEN, weights, verbose, self.data.get("names"))

    return SRPTrainer


def round_imgsz_to_48():
    """Make Ultralytics round image sizes to multiples of 48 (needed by the stride-48 P5 level).
    Call once before training / validating / predicting with an SRP model. Returns an undo function."""
    import ultralytics.engine.validator as _val
    import ultralytics.engine.predictor as _pred
    import ultralytics.engine.trainer as _tr
    from ultralytics.utils.checks import check_imgsz as _orig

    def _ck(imgsz, stride=32, *a, **k):
        return _orig(imgsz, max(int(stride), 48), *a, **k)

    mods = [m for m in (_val, _pred, _tr) if hasattr(m, "check_imgsz")]
    for m in mods:
        m.check_imgsz = _ck

    def undo():
        for m in mods:
            m.check_imgsz = _orig
    return undo
