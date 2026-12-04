"""Hand-calculation helper for Section 3.2: output shape, parameters,
receptive field (RF) and MACs of every layer. Pure Python, no torch, so
you can check each number by hand (exam!) and later compare with
torchinfo / fvcore on the real model.

Formulas (square input, size n, kernel k, stride s, padding p):
  out      = floor((n + 2p - k) / s) + 1
  conv params = k*k*Cin*Cout (+Cout if bias)   [depthwise: k*k*Cin]
  BN params   = 2*C trainable (gamma, beta)  (+2*C running stats, not trained)
  conv MACs   = out*out * k*k*Cin*Cout       [depthwise: out*out*k*k*Cin]
  RF:  r_out = r_in + (k-1)*j_in ,  j_out = j_in * s   (j = 'jump', start r=1, j=1)
FLOPs are usually reported as ~2 x MACs (one multiply + one add).
"""


def conv(name, cout, k=3, s=1, p=None, bias=False, groups=1, bn=True):
    return dict(type="conv", name=name, cout=cout, k=k, s=s,
                p=(k // 2 if p is None else p), bias=bias, groups=groups, bn=bn)


def pool(name, k=2, s=2):
    return dict(type="pool", name=name, k=k, s=s, p=0)


def gap(name="gap"):
    return dict(type="gap", name=name)


def fc(name, cout, bias=True):
    return dict(type="fc", name=name, cout=cout, bias=bias)


def analyse(layers, n=64, c=3, verbose=True):
    r, j = 1, 1
    tot_p = tot_m = 0
    rows = []
    for L in layers:
        params = macs = 0
        if L["type"] in ("conv", "pool"):
            n = (n + 2 * L["p"] - L["k"]) // L["s"] + 1
            r, j = r + (L["k"] - 1) * j, j * L["s"]
        if L["type"] == "conv":
            g = L["groups"]
            params = L["k"] ** 2 * (c // g) * L["cout"] + (L["cout"] if L["bias"] else 0)
            macs = n * n * L["k"] ** 2 * (c // g) * L["cout"]
            if L["bn"]:
                params += 2 * L["cout"]
            c = L["cout"]
        elif L["type"] == "gap":
            r = None                # global pooling: RF = whole image
            n = 1
        elif L["type"] == "fc":
            params = c * L["cout"] + (L["cout"] if L["bias"] else 0)
            macs = c * L["cout"]
            c = L["cout"]
        tot_p += params
        tot_m += macs
        rows.append((L["name"], f"{c}x{n}x{n}", params, macs,
                     "global" if r is None else r))
    if verbose:
        print(f"{'layer':<14}{'out (CxHxW)':<14}{'params':>10}{'MACs':>14}{'RF':>8}")
        for row in rows:
            print(f"{row[0]:<14}{row[1]:<14}{row[2]:>10,}{row[3]:>14,}{str(row[4]):>8}")
        print(f"TOTAL params = {tot_p:,}   MACs = {tot_m / 1e6:.2f} M   "
              f"(~{2 * tot_m / 1e6:.1f} MFLOPs)")
    return tot_p, tot_m, rows


if __name__ == "__main__":
    # Example only (a small VGG-style net). Design your own and edit this.
    example = [conv("conv1", 16), pool("pool1"),
               conv("conv2", 32), pool("pool2"),
               conv("conv3", 64), pool("pool3"),
               conv("conv4", 128), pool("pool4"),
               gap(), fc("fc_out", 1)]
    analyse(example, n=64)
