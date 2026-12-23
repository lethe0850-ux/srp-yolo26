"""SRP: Stride-Reallocated Pyramid for YOLO26 (size-aware computation reallocation in the feature pyramid)."""
from srp.pyramid import DETECT_STRIDES, build_stride48, set_strides
from srp.trainer import make_trainer, round_imgsz_to_48
from srp.widen import apply_widening, build_srp, widen_c3k2
from srp.width_rule import select_hidden

__all__ = ["DETECT_STRIDES", "build_stride48", "set_strides", "build_srp", "widen_c3k2", "apply_widening",
           "select_hidden", "make_trainer", "round_imgsz_to_48"]
