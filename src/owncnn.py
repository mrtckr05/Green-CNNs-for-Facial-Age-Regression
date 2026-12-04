"""Section 3.2: our own CNN, trained from scratch.

Design ("VGG head, ResNet tail"):

  stage 1-3  DoubleConv  = [Conv3x3-BN-ReLU, Conv3x3-BN-ReLU]  + Pool/2
             channels 16 -> 32 -> 64  (high resolution, few channels)
  stage 4-5  Bottleneck  = 1x1 reduce -> 3x3 -> 1x1 expand  + residual
             channels 128 -> 256  (low resolution, many channels)
  head       GlobalAvgPool -> Dropout -> Linear(256, 1)

Why:
  * Two stacked 3x3 convs see a 5x5 region (like one 5x5 conv) with
    2*9*C^2 instead of 25*C^2 weights, plus an extra ReLU (VGG argument).
  * Early layers run at full resolution -> they dominate MACs, so they get
    few channels. Late layers are small spatially but wide; there a 3x3
    conv on 256 channels would be expensive, so a bottleneck first reduces
    channels 4x with a 1x1 conv, does the 3x3 on the thin tensor, then
    expands back (ResNet-50 idea). The residual shortcut makes the deeper
    tail easy to optimise from scratch.
  * GAP makes the parameter count independent of the input size, so the
    SAME network runs at 64, 96 and 128 px (only MACs change, ~n^2).
  * pool="avg" or "max" for the 4 downsampling steps (ablation candidate).

Run this file to print the per-layer table (shape, params, RF, MACs):
    py -3.12 src/owncnn.py --size 64
"""
import argparse

import torch
import torch.nn as nn


def conv_bn_relu(cin, cout, k=3, s=1, relu=True):
    layers = [nn.Conv2d(cin, cout, k, s, k // 2, bias=False),   # BN has its own bias
              nn.BatchNorm2d(cout)]
    if relu:
        layers.append(nn.ReLU(inplace=True))
    return nn.Sequential(*layers)


class DoubleConv(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.c1 = conv_bn_relu(cin, cout)
        self.c2 = conv_bn_relu(cout, cout)
        self.rf = [(3, 1), (3, 1)]            # (kernel, stride) for RF calc

    def forward(self, x):
        return self.c2(self.c1(x))


class Bottleneck(nn.Module):
    """1x1 reduce -> 3x3 -> 1x1 expand (no ReLU before the add) + shortcut.
    Shortcut = identity if shapes match, else 1x1 conv + BN (projection)."""
    def __init__(self, cin, cout, mid):
        super().__init__()
        self.reduce = conv_bn_relu(cin, mid, k=1)
        self.conv = conv_bn_relu(mid, mid, k=3)
        self.expand = conv_bn_relu(mid, cout, k=1, relu=False)
        self.short = (nn.Identity() if cin == cout
                      else conv_bn_relu(cin, cout, k=1, relu=False))
        self.act = nn.ReLU(inplace=True)
        self.rf = [(1, 1), (3, 1), (1, 1)]    # longest path decides the RF

    def forward(self, x):
        return self.act(self.expand(self.conv(self.reduce(x))) + self.short(x))


class OwnCNN(nn.Module):
    def __init__(self, pool="avg", width=16, dropout=0.2):
        super().__init__()
        P = {"avg": nn.AvgPool2d, "max": nn.MaxPool2d}[pool]
        w = width                                     # 16 by default
        self.features = nn.Sequential(
            DoubleConv(3, w),            P(2),        # stage 1: n   -> n/2
            DoubleConv(w, 2 * w),        P(2),        # stage 2: n/2 -> n/4
            DoubleConv(2 * w, 4 * w),    P(2),        # stage 3: n/4 -> n/8
            Bottleneck(4 * w, 8 * w, mid=2 * w),      # stage 4 (n/8)
            Bottleneck(8 * w, 8 * w, mid=2 * w),
            P(2),                                     #          n/8 -> n/16
            Bottleneck(8 * w, 16 * w, mid=4 * w),     # stage 5 (n/16)
            Bottleneck(16 * w, 16 * w, mid=4 * w),
        )
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(16 * w, 1)
        for m in self.modules():                      # He init for ReLU nets
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
        nn.init.zeros_(self.head.bias)                # targets standardised -> start at mean age

    def forward(self, x):
        x = self.gap(self.features(x)).flatten(1)
        return self.head(self.drop(x))


def build_owncnn(pool="avg", width=16, dropout=0.2):
    m = OwnCNN(pool=pool, width=width, dropout=dropout)
    return m, m.head


# ------------------------------------------------------------- layer table
def layer_table(model, size, verbose=True):
    """Per top-level layer: output shape, params, receptive field, MACs.
    MACs are counted by hooks on every Conv2d / Linear (k*k*Cin*Cout*H*W)."""
    rows, r, j = [], 1, 1
    macs_of = {}

    def hook(mod, inp, out):
        if isinstance(mod, nn.Conv2d):
            k = mod.kernel_size[0] * mod.kernel_size[1]
            macs_of[mod] = out.shape[2] * out.shape[3] * k * mod.in_channels // mod.groups * mod.out_channels
        elif isinstance(mod, nn.Linear):
            macs_of[mod] = mod.in_features * mod.out_features
    hs = [m.register_forward_hook(hook) for m in model.modules()
          if isinstance(m, (nn.Conv2d, nn.Linear))]
    model.eval()
    x = torch.zeros(1, 3, size, size)
    with torch.no_grad():
        for i, layer in enumerate(model.features):
            x = layer(x)
            if isinstance(layer, (nn.AvgPool2d, nn.MaxPool2d)):
                ks = [(2, 2)]
                name = f"{i:02d} {type(layer).__name__}"
            else:
                ks = layer.rf
                name = f"{i:02d} {type(layer).__name__}"
            for k, s in ks:
                r, j = r + (k - 1) * j, j * s
            p = sum(t.numel() for t in layer.parameters())
            mac = sum(macs_of.get(m, 0) for m in layer.modules())
            rows.append((name, tuple(x.shape[1:]), p, mac, r))
        x = model.gap(x).flatten(1)
        rows.append(("gap", tuple(x.shape[1:]), 0, 0, "global"))
        out = model.head(x)
        rows.append(("head Linear", tuple(out.shape[1:]), sum(t.numel() for t in model.head.parameters()),
                     macs_of.get(model.head, 0), "global"))
    for h in hs:
        h.remove()
    tot_p = sum(t.numel() for t in model.parameters())
    tot_m = sum(row[3] for row in rows)
    if verbose:
        print(f"input 3x{size}x{size}")
        print(f"{'layer':<18}{'output (C,H,W)':<18}{'params':>10}{'MACs':>14}{'RF':>8}")
        for n, shp, p, mac, rf in rows:
            print(f"{n:<18}{str(shp):<18}{p:>10,}{mac:>14,}{str(rf):>8}")
        print(f"TOTAL params = {tot_p:,}  MACs = {tot_m / 1e6:.2f} M  (~{2 * tot_m / 1e6:.1f} MFLOPs)")
    return rows, tot_p, tot_m


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", type=int, default=64)
    ap.add_argument("--pool", default="avg", choices=["avg", "max"])
    ap.add_argument("--width", type=int, default=16)
    a = ap.parse_args()
    m, _ = build_owncnn(a.pool, a.width)
    _, _, macs = layer_table(m, a.size)
    # cross-check with PyTorch's own counter (2 FLOPs per MAC)
    from torch.utils.flop_counter import FlopCounterMode
    with torch.no_grad(), FlopCounterMode(display=False) as fc:
        m(torch.zeros(1, 3, a.size, a.size))
    print(f"check: FlopCounterMode MACs = {fc.get_total_flops() / 2 / 1e6:.2f} M "
          "(BN/ReLU/pool not counted by either)")
