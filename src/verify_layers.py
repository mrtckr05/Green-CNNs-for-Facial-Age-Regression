"""Verify the hand-calculated layer table of our own CNN against the REAL model.

For every block of OwnCNN (src/owncnn.py) we compare
    EXPECTED  = hand formulas (src/layer_calc.py, pure Python, no torch)
    MEASURED  = what PyTorch actually does on the real nn.Module
for four quantities:

  a) output shape    forward hooks on each block, dummy input zeros(1,3,n,n)
  b) parameters      sum(p.numel() for p in block.parameters())
                     (BN running_mean / running_var are BUFFERS, not parameters)
  c) MACs            (i)  own counter: hooks on every Conv2d / Linear
                          Conv:   Hout*Wout * kh*kw * (Cin/groups) * Cout
                          Linear: in_features * out_features
                     (ii) independent check: torch's FlopCounterMode / 2
                          (it counts only conv + matmul, 1 MAC = 2 FLOPs)
  d) receptive field measured EMPIRICALLY with a gradient:
                     make every conv a positive "averaging" filter, BN = identity,
                     MaxPool -> AvgPool (same window => same RF), feed a 256x256
                     image of ones, take the block output at the CENTRE pixel and
                     backpropagate. Every input pixel that can influence that
                     output gets a non-zero gradient -> RF = width of that region.

Usage:
    py -3.12 src/verify_layers.py --size 64 --pool avg
Writes results/layer_verification_<size>px_<pool>.md and exits with code 1
if any check fails. The run is wrapped in CodeCarbon (project convention).
"""
import argparse
import copy
import sys

import torch
import torch.nn as nn
from torch.utils.flop_counter import FlopCounterMode

from carbon import track
from config import RESULTS_DIR
from layer_calc import analyse, conv, fc, gap, pool
from owncnn import build_owncnn

# Numbers printed in the report (64 px). Used as an extra sanity check that
# the analytic table below reproduces exactly what we wrote in the report.
REPORT_64 = [  # (C,H,W), params, MACs, RF
    ((16, 64, 64), 2800, 11206656, 5),
    ((16, 32, 32), 0, 0, 6),
    ((32, 32, 32), 13952, 14155776, 14),
    ((32, 16, 16), 0, 0, 16),
    ((64, 16, 16), 55552, 14155776, 32),
    ((64, 8, 8), 0, 0, 36),
    ((128, 8, 8), 24192, 1507328, 52),
    ((128, 8, 8), 17792, 1114112, 68),
    ((128, 4, 4), 0, 0, 76),
    ((256, 4, 4), 95488, 1507328, 108),
    ((256, 4, 4), 70400, 1114112, 140),
    ((256, 1, 1), 0, 0, "global"),
    ((1,), 257, 256, "global"),
]
REPORT_TOTAL_PARAMS = 280_433
REPORT_TOTAL_MACS = {64: 44_761_344, 96: 100.7e6, 128: 179.0e6}  # 96/128: rounded to 0.1 M


# ------------------------------------------------------------------ EXPECTED
def block_specs(w=16):
    """The architecture of OwnCNN written as layer_calc layer lists.
    Each block: (name, main path, shortcut path or None)."""
    def dc(cin, cout):
        return (f"DoubleConv {cin}->{cout}",
                [conv("c1", cout, k=3), conv("c2", cout, k=3)], None)

    def bn(cin, cout, mid):
        main = [conv("reduce", mid, k=1), conv("conv", mid, k=3),
                conv("expand", cout, k=1)]
        short = None if cin == cout else [conv("short", cout, k=1)]  # projection
        return (f"Bottleneck {cin}->{cout} (mid {mid})", main, short)

    P = ("Pool 2x2", [pool("pool", k=2, s=2)], None)
    return [dc(3, w), P, dc(w, 2 * w), P, dc(2 * w, 4 * w), P,
            bn(4 * w, 8 * w, 2 * w), bn(8 * w, 8 * w, 2 * w), P,
            bn(8 * w, 16 * w, 4 * w), bn(16 * w, 16 * w, 4 * w)]


def expected_table(size, w=16):
    """Run layer_calc.analyse block by block.
    shape/params/MACs come from analyse(); RF is accumulated over the whole
    network with r_out = r_in + (k-1)*j_in, j_out = j_in*s (start r=1, j=1).
    A bottleneck has two parallel paths; the 1x1 shortcut adds 0 to the RF,
    so the longest path (main) decides it. Its params/MACs are main + short."""
    rows, n, c, r, j = [], size, 3, 1, 1
    for name, main, short in block_specs(w):
        p, m, out = analyse(main, n=n, c=c, verbose=False)
        if short is not None:
            p2, m2, _ = analyse(short, n=n, c=c, verbose=False)
            p, m = p + p2, m + m2
        for L in main:
            r, j = r + (L["k"] - 1) * j, j * L["s"]
        C, H, W = (int(v) for v in out[-1][1].split("x"))   # "CxHxW"
        n, c = H, C
        rows.append((name, (C, H, W), p, m, r))
    # global average pooling: 256 x n x n -> 256 x 1 x 1, RF = whole image
    p, m, _ = analyse([gap()], n=n, c=c, verbose=False)      # 0 params, 0 MACs
    rows.append(("GAP", (c, 1, 1), p, m, "global"))
    # dropout has no params; Linear(256, 1) with bias = 256 + 1
    p, m, _ = analyse([fc("head", 1)], n=1, c=c, verbose=False)
    rows.append(("Dropout+Linear", (1,), p, m, "global"))
    return rows


# ------------------------------------------------------------------ MEASURED
def blocks_of(model):
    """The 13 blocks of the real model, in the same order as the table."""
    return list(model.features) + [model.gap, model.head]


def measure_shapes_params_macs(model, size):
    model.eval()
    blocks = blocks_of(model)
    shapes, macs_of = {}, {}

    def shape_hook(mod, inp, out):
        shapes[mod] = tuple(out.shape[1:])                  # drop batch dim

    def mac_hook(mod, inp, out):
        if isinstance(mod, nn.Conv2d):
            kh, kw = mod.kernel_size
            macs_of[mod] = (out.shape[2] * out.shape[3] * kh * kw
                            * (mod.in_channels // mod.groups) * mod.out_channels)
        elif isinstance(mod, nn.Linear):
            macs_of[mod] = mod.in_features * mod.out_features

    hooks = [b.register_forward_hook(shape_hook) for b in blocks]
    hooks += [m.register_forward_hook(mac_hook) for m in model.modules()
              if isinstance(m, (nn.Conv2d, nn.Linear))]
    with torch.no_grad():
        model(torch.zeros(1, 3, size, size))
    for h in hooks:
        h.remove()

    rows = []
    for b in blocks:
        p = sum(t.numel() for t in b.parameters())
        m = sum(macs_of.get(sub, 0) for sub in b.modules())
        rows.append((shapes[b], p, m))
    return rows


def flopcounter_macs(model, size):
    """Independent check with PyTorch's own FLOP counter (total + per block)."""
    model.eval()
    with torch.no_grad(), FlopCounterMode(display=False) as fc_mode:
        model(torch.zeros(1, 3, size, size))
    total = fc_mode.get_total_flops() // 2
    counts = fc_mode.get_flop_counts()          # {"OwnCNN.features.0": {op: flops}, ...}
    names = [f"OwnCNN.features.{i}" for i in range(len(model.features))]
    names += ["OwnCNN.gap", "OwnCNN.head"]
    per_block = [sum(counts.get(nm, {}).values()) // 2 for nm in names]
    return total, per_block


def make_rf_probe(model):
    """Copy of the model where the gradient reveals the receptive field:
    float64, conv weight = 1/fan_in (positive, keeps values ~1), no bias,
    BN = identity, MaxPool -> AvgPool (same window => same RF, but the
    gradient reaches EVERY pixel of the window, not only the max)."""
    probe = copy.deepcopy(model).double().eval()
    for name, m in list(probe.named_modules()):
        if isinstance(m, nn.Conv2d):
            fan_in = m.kernel_size[0] * m.kernel_size[1] * m.in_channels // m.groups
            nn.init.constant_(m.weight, 1.0 / fan_in)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.BatchNorm2d):
            nn.init.ones_(m.weight)
            nn.init.zeros_(m.bias)
            m.running_mean.zero_()
            m.running_var.fill_(1.0)
            m.eps = 0.0                         # exact identity
        elif isinstance(m, nn.MaxPool2d):
            parent = probe.get_submodule(name.rsplit(".", 1)[0])
            setattr(parent, name.rsplit(".", 1)[1],
                    nn.AvgPool2d(m.kernel_size, m.stride))
    return probe


def measure_rf(model, n_in=256):
    """Empirical RF of every block in model.features (input n_in x n_in)."""
    probe = make_rf_probe(model)
    rfs = []
    for block in probe.features:
        store = {}
        h = block.register_forward_hook(lambda mod, i, o: store.update(out=o))
        x = torch.ones(1, 3, n_in, n_in, dtype=torch.float64, requires_grad=True)
        probe(x)
        h.remove()
        out = store["out"]
        cy, cx = out.shape[2] // 2, out.shape[3] // 2
        out[0, :, cy, cx].sum().backward()      # one output pixel, all channels
        nz = x.grad[0].abs().sum(0) > 0         # (H, W) map of influencing pixels
        rows = nz.any(1).nonzero().flatten()
        cols = nz.any(0).nonzero().flatten()
        rf_h = int(rows.max() - rows.min() + 1)
        rf_w = int(cols.max() - cols.min() + 1)
        touches_border = rows.min() == 0 or cols.min() == 0 or \
            rows.max() == n_in - 1 or cols.max() == n_in - 1
        rfs.append(rf_h if rf_h == rf_w and not touches_border else (rf_h, rf_w))
    return rfs + ["global", "global"]           # GAP and head see the whole image


# ------------------------------------------------------------------ REPORT
def ok(a, b):
    return "PASS" if a == b else "FAIL"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", type=int, default=64)
    ap.add_argument("--pool", default="avg", choices=["avg", "max"])
    a = ap.parse_args()

    torch.manual_seed(0)
    model, _ = build_owncnn(pool=a.pool)
    exp = expected_table(a.size)
    meas = measure_shapes_params_macs(model, a.size)
    fc_total, fc_blocks = flopcounter_macs(model, a.size)
    rfs = measure_rf(model)

    failures = []
    head = ("| block | exp shape | meas shape | ok | exp params | meas params | ok "
            "| exp MACs | meas MACs (hooks) | FlopCounter MACs | ok | exp RF | meas RF | ok |")
    lines = [f"# Layer verification: OwnCNN, {a.size}px input, pool={a.pool}", "",
             head, "|" + "---|" * 14]
    for i, ((name, es, ep, em, er), (ms, mp, mm), fcm, mr) in enumerate(
            zip(exp, meas, fc_blocks, rfs)):
        checks = [ok(es, ms), ok(ep, mp), ok(em, mm) if mm == fcm else "FAIL", ok(er, mr)]
        for what, res in zip(["shape", "params", "MACs", "RF"], checks):
            if res == "FAIL":
                failures.append(f"{i:02d} {name}: {what}")
        lines.append(f"| {i:02d} {name} | {es} | {ms} | {checks[0]} | {ep:,} | {mp:,} | {checks[1]} "
                     f"| {em:,} | {mm:,} | {fcm:,} | {checks[2]} | {er} | {mr} | {checks[3]} |")

    # ---- totals
    tot_p = sum(t.numel() for t in model.parameters() if t.requires_grad)
    tot_buf = sum(b.numel() for b in model.buffers())
    exp_p = sum(r[2] for r in exp)
    exp_m = sum(r[3] for r in exp)
    hook_m = sum(r[2] for r in meas)
    rep_m = REPORT_TOTAL_MACS.get(a.size)
    tot_checks = [
        ("total params: analytic == model.parameters()", exp_p, tot_p, exp_p == tot_p),
        ("total params == report 280,433", REPORT_TOTAL_PARAMS, tot_p, tot_p == REPORT_TOTAL_PARAMS),
        ("total MACs: analytic == hooks", exp_m, hook_m, exp_m == hook_m),
        ("total MACs: hooks == FlopCounterMode/2", hook_m, fc_total, hook_m == fc_total),
    ]
    if rep_m is not None:
        same = hook_m == rep_m if a.size == 64 else round(hook_m / 1e6, 1) == round(rep_m / 1e6, 1)
        tot_checks.append((f"total MACs == report ({rep_m / 1e6:.1f} M)", int(rep_m), hook_m, same))
    if a.size == 64:   # the analytic table must reproduce the report table exactly
        rep_rows = [(r[1], r[2], r[3], r[4]) for r in exp]
        tot_checks.append(("analytic table == report table (13 rows)", "-", "-", rep_rows == REPORT_64))

    lines += ["", "| total | expected | measured | ok |", "|---|---|---|---|"]
    for what, e, m, good in tot_checks:
        fmt = lambda v: f"{v:,}" if isinstance(v, int) else str(v)
        lines.append(f"| {what} | {fmt(e)} | {fmt(m)} | {'PASS' if good else 'FAIL'} |")
        if not good:
            failures.append(what)
    lines += ["", f"Total MACs = {hook_m / 1e6:.2f} M (~{2 * hook_m / 1e6:.1f} MFLOPs). "
              f"BN running_mean/running_var/num_batches_tracked = {tot_buf:,} buffer values "
              "(saved in the state_dict, NOT trainable parameters).",
              "RF measured with a 256x256 input of ones and the gradient of the centre "
              "output pixel (MaxPool replaced by AvgPool with the same window).", ""]
    lines.append("ALL CHECKS PASSED" if not failures else
                 "FAILURES:\n" + "\n".join(f"- {f}" for f in failures))

    text = "\n".join(lines)
    print(text)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out = RESULTS_DIR / f"layer_verification_{a.size}px_{a.pool}.md"
    out.write_text(text + "\n", encoding="utf-8")
    print(f"\nsaved {out}")
    return 1 if failures else 0


if __name__ == "__main__":
    a_size = next((sys.argv[i + 1] for i, s in enumerate(sys.argv) if s == "--size"), "64")
    a_pool = next((sys.argv[i + 1] for i, s in enumerate(sys.argv) if s == "--pool"), "avg")
    with track(f"verify_layers_{a_size}px_{a_pool}", notes="layer table check, CPU") as t:
        code = main()
    print(f"CodeCarbon: {t.kg_co2:.2e} kg CO2eq, {t.seconds:.1f} s")
    sys.exit(code)
