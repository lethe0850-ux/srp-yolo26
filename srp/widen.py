"""Reallocation of the released computation to the P3 path (second component of SRP).

The hidden width of the two C3k2 blocks at P3 (layer 4 of the backbone and layer 16 of the neck) is increased from
c0 to h while their output width is kept, so the rest of the network is unchanged. The widening is function
preserving: weights between old channels keep their pretrained values, weights from new channels into old channels
are zero, and weights into new channels keep the default random initialisation. The widened model therefore computes
the same function as before widening, and the new channels receive non-zero gradients from the first step.
"""
import copy

import torch
from torch import nn
from ultralytics.nn.modules.block import C3k, C3k2, Bottleneck

from srp.pyramid import MARK, build_stride48

P3_BLOCKS = (4, 16)


@torch.no_grad()
def _copy_conv(old, new, in_idx, out_idx):
    """Copy a pretrained Conv(+BN) into a wider one: old->old weights copied, new->old weights zero,
    rows of new output channels keep their random initialisation."""
    w = new.conv.weight
    w[out_idx] = 0
    w[out_idx[:, None], in_idx[None, :]] = old.conv.weight
    for name in ("weight", "bias", "running_mean", "running_var"):
        getattr(new.bn, name)[out_idx] = getattr(old.bn, name)
    new.bn.eps, new.bn.momentum = old.bn.eps, old.bn.momentum


def _ar(n):
    return torch.arange(n)


def _blocks(c_old, c_new, nb):
    return torch.cat([b * c_new + _ar(c_old) for b in range(nb)])


def widen_c3k2(old, hidden, init=True):
    """Return a C3k2 block with hidden width `hidden` (output width unchanged); init=True copies `old` so that the
    new block computes the same function."""
    assert type(old) is C3k2 and isinstance(old.m[0], (Bottleneck, C3k)), type(old)
    c1, c2, c, n = old.cv1.conv.in_channels, old.cv2.conv.out_channels, old.c, len(old.m)
    c3k = isinstance(old.m[0], C3k)
    assert hidden >= c and hidden % 2 == 0, (hidden, c)
    shortcut = old.m[0].add if not c3k else old.m[0].m[0].add
    new = C3k2(c1, c2, n, c3k, (hidden + 0.5) / c2, False, 1, shortcut)
    assert new.c == hidden, (new.c, hidden)
    for mod in new.modules():
        if isinstance(mod, nn.BatchNorm2d):
            mod.eps, mod.momentum = 1e-3, 0.03
    for a in ("i", "f", "type", "np"):
        if hasattr(old, a):
            setattr(new, a, getattr(old, a))
    if not init:
        return new
    _copy_conv(old.cv1, new.cv1, _ar(c1), _blocks(c, hidden, 2))
    _copy_conv(old.cv2, new.cv2, _blocks(c, hidden, 2 + n), _ar(c2))
    for mo, mn in zip(old.m, new.m):
        if c3k:
            h, hn = mo.cv1.conv.out_channels, mn.cv1.conv.out_channels
            _copy_conv(mo.cv1, mn.cv1, _ar(c), _ar(h))
            _copy_conv(mo.cv2, mn.cv2, _ar(c), _ar(h))
            for bo, bn in zip(mo.m, mn.m):
                _copy_conv(bo.cv1, bn.cv1, _ar(h), _ar(h))
                _copy_conv(bo.cv2, bn.cv2, _ar(h), _ar(h))
            _copy_conv(mo.cv3, mn.cv3, _blocks(h, hn, 2), _ar(c))
        else:
            h = mo.cv1.conv.out_channels
            _copy_conv(mo.cv1, mn.cv1, _ar(c), _ar(h))
            _copy_conv(mo.cv2, mn.cv2, _ar(h), _ar(c))
    return new


def apply_widening(model, hidden, init=True, layers=P3_BLOCKS):
    """Widen the P3 C3k2 blocks of `model` to hidden width `hidden` (in place)."""
    for j in layers:
        dev = next(model.model[j].parameters()).device
        model.model[j] = widen_c3k2(model.model[j], int(hidden), init=init).to(dev)
    return model


def build_srp(yaml, nc, hidden, weights=None, verbose=False, names=None):
    """SRP-YOLO26: strides 8/16/48 + P3 C3k2 hidden width `hidden`.

    Fresh start: `weights` = a loaded YOLO26 model (e.g. YOLO('yolo26n.pt').model); its weights are reused through the
    function-preserving widening. Resume / evaluation: `weights` = an SRP checkpoint model; the structure is rebuilt
    from the settings stored in its yaml and every tensor is loaded and checked."""
    stored = (getattr(weights, "yaml", None) or {}).get(MARK)
    if stored and "hidden" in stored:
        model = build_stride48(copy.deepcopy(weights.yaml), nc, None, verbose, names, settings=stored)
        apply_widening(model, stored["hidden"], init=False)
        model.load(weights, verbose=verbose)
        src, dst = weights.float().state_dict(), model.state_dict()
        assert src.keys() == dst.keys() and all(torch.equal(src[k], dst[k]) for k in src), "SRP: weights not loaded"
        model.names = names or weights.names
        return model
    model = build_stride48(yaml, nc, weights, verbose, names, settings={"hidden": int(hidden)})
    apply_widening(model, hidden, init=weights is not None)
    return model
