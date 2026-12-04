"""Shared training / evaluation engine. Model-agnostic: the standard
models use it now, your own CNN can use the same functions later, so the
training procedure and evaluation are identical for every model."""
import csv
import math
import time

import numpy as np
import torch
import torch.nn as nn


# ---------------------------------------------------------------- device
def get_device(prefer: str = "auto"):
    if prefer != "auto":
        return torch.device(prefer)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def device_name(device):
    if device.type == "cuda":
        return torch.cuda.get_device_name(device)
    return device.type


# ---------------------------------------------------------------- targets
class TargetScaler:
    """y' = (y - mean) / std, fitted on TRAIN targets only (no leakage)."""
    def __init__(self, mean: float, std: float):
        self.mean, self.std = float(mean), float(std)

    def encode(self, y):
        return (y - self.mean) / self.std

    def decode(self, y):
        return y * self.std + self.mean


def make_loss(name: str):
    return {"l1": nn.L1Loss(), "mse": nn.MSELoss(),
            "huber": nn.HuberLoss(delta=1.0)}[name]   # delta in std units


# ---------------------------------------------------------------- loops
def _autocast(device, amp):
    # Mixed precision only on CUDA (fp16 + GradScaler). Off elsewhere.
    return torch.autocast(device_type="cuda", dtype=torch.float16,
                          enabled=amp and device.type == "cuda")


def train_one_epoch(model, loader, optimizer, loss_fn, scaler_y, device,
                    amp=True, grad_scaler=None):
    model.train()
    total, n = 0.0, 0
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = scaler_y.encode(y.to(device, non_blocking=True))
        optimizer.zero_grad(set_to_none=True)
        with _autocast(device, amp):
            pred = model(x).squeeze(1)
            loss = loss_fn(pred.float(), y)
        loss_val = loss.detach().item()
        if not math.isfinite(loss_val):
            raise FloatingPointError("loss became NaN/inf")
        if grad_scaler is not None and grad_scaler.is_enabled():
            grad_scaler.scale(loss).backward()
            grad_scaler.step(optimizer)
            grad_scaler.update()
        else:
            loss.backward()
            optimizer.step()
        total += loss_val * len(y)
        n += len(y)
    return total / n


@torch.no_grad()
def predict(model, loader, scaler_y, device, amp=True):
    """Returns predictions in YEARS (decoded) and the true ages."""
    model.eval()
    preds, trues = [], []
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        with _autocast(device, amp):
            p = model(x).squeeze(1).float()
        preds.append(scaler_y.decode(p).cpu())
        trues.append(y)
    return torch.cat(preds).numpy(), torch.cat(trues).numpy()


def fit(model, train_dl, val_dl, optimizer, scheduler, loss_fn, scaler_y,
        device, epochs, patience, ckpt_path, ckpt_meta, history_path,
        amp=True, on_epoch_start=None):
    """Early stopping on VAL MAE (years). Best weights -> ckpt_path.
    The test set is never seen here."""
    grad_scaler = torch.amp.GradScaler("cuda", enabled=amp and device.type == "cuda")
    best_mae, best_epoch, bad = float("inf"), -1, 0
    history = []
    for epoch in range(1, epochs + 1):
        if on_epoch_start:
            on_epoch_start(epoch)
        t0 = time.time()
        tr_loss = train_one_epoch(model, train_dl, optimizer, loss_fn, scaler_y,
                                  device, amp, grad_scaler)
        p, t = predict(model, val_dl, scaler_y, device, amp)
        val_mae = float(np.mean(np.abs(p - t)))
        if scheduler is not None:
            scheduler.step()
        dt = time.time() - t0
        improved = val_mae < best_mae - 1e-4
        if improved:
            best_mae, best_epoch, bad = val_mae, epoch, 0
            if ckpt_path is not None:
                torch.save({**ckpt_meta, "state_dict": model.state_dict(),
                            "best_epoch": best_epoch, "best_val_mae": best_mae},
                           ckpt_path)
        else:
            bad += 1
        lrs = [g["lr"] for g in optimizer.param_groups]
        history.append({"epoch": epoch, "train_loss": tr_loss, "val_mae": val_mae,
                        "lr_backbone": lrs[0], "lr_head": lrs[-1], "sec": dt})
        print(f"epoch {epoch:3d} | train loss {tr_loss:.4f} | val MAE {val_mae:6.3f}"
              f" | {dt:5.1f}s {'*' if improved else ''}", flush=True)
        if bad >= patience:
            print(f"early stop: no val improvement for {patience} epochs")
            break
    if history_path is not None:
        with open(history_path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(history[0]))
            w.writeheader()
            w.writerows(history)
    return best_mae, best_epoch, history


# ---------------------------------------------------------------- cost
def count_params(model):
    return sum(p.numel() for p in model.parameters())


def flops_per_image(model, size, device="cpu"):
    """FLOPs for ONE image, counted by PyTorch's FlopCounterMode
    (counts 2 FLOPs per multiply-add) -> MACs = FLOPs / 2."""
    from torch.utils.flop_counter import FlopCounterMode
    m = model.to(device).eval()
    x = torch.zeros(1, 3, size, size, device=device)
    with torch.no_grad(), FlopCounterMode(display=False) as fc:
        m(x)
    return fc.get_total_flops()


def file_size_mb(path):
    import os
    return os.path.getsize(path) / 2 ** 20


@torch.no_grad()
def latency_ms(model, size, device, warmup=20, iters=200):
    """Batch-1 inference latency (ms/image) after warm-up."""
    model.eval()
    x = torch.randn(1, 3, size, size, device=device)
    sync = torch.cuda.synchronize if device.type == "cuda" else (lambda: None)
    for _ in range(warmup):
        model(x)
    sync()
    t0 = time.perf_counter()
    for _ in range(iters):
        model(x)
    sync()
    return (time.perf_counter() - t0) / iters * 1000
