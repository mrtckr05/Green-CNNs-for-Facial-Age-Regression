"""Section 3.2: train our own CNN from scratch (selection on VAL only).

The same file serves all three resolutions; only --size changes, so the
resolution ablation changes exactly one variable:
  py -3.12 src/train_owncnn.py --size 64
  py -3.12 src/train_owncnn.py --size 96
  py -3.12 src/train_owncnn.py --size 128
Pooling ablation (same size, other pooling):
  py -3.12 src/train_owncnn.py --size 64 --pool max

Run name: owncnn_<pool>_<size>px_<tag>. All runs whose name starts with
"owncnn" form the project footprint of our own model (evaluate_final.py).
Needs data/cache/utk_<size>.npz  (py -3.12 src/cache_images.py --size 96).
"""
import argparse
import json

import torch

from carbon import track
from config import CKPT_DIR, RESULTS_DIR, SEED
from datasets import make_loaders, set_seed
from engine import TargetScaler, count_params, device_name, fit, get_device, make_loss
from owncnn import build_owncnn


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", type=int, default=64, choices=[64, 96, 128])
    ap.add_argument("--pool", default="avg", choices=["avg", "max"])
    ap.add_argument("--width", type=int, default=16)
    ap.add_argument("--dropout", type=float, default=0.2)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--patience", type=int, default=6)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--weight-decay", type=float, default=5e-4)
    ap.add_argument("--loss", default="l1", choices=["l1", "huber", "mse"])
    ap.add_argument("--train-frac", type=float, default=1.0)
    ap.add_argument("--no-amp", action="store_true")
    ap.add_argument("--num-workers", type=int, default=0)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--tag", default="final")
    ap.add_argument("--no-save", action="store_true")
    return ap.parse_args()


def run(args, run_name):
    set_seed(SEED)
    device = get_device(args.device)
    amp = not args.no_amp
    print(f"[{run_name}] device={device_name(device)} amp={amp and device.type == 'cuda'}")
    train_dl, val_dl, _ = make_loaders(size=args.size, batch_size=args.batch_size,
                                       augment=True, num_workers=args.num_workers,
                                       train_frac=args.train_frac,
                                       pin_memory=device.type == "cuda")
    y = train_dl.dataset.y
    scaler_y = TargetScaler(y.mean().item(), y.std().item())

    model, _ = build_owncnn(args.pool, args.width, args.dropout)
    print(f"params = {count_params(model):,}")
    model = model.to(device)
    if device.type == "cuda":
        model = model.to(memory_format=torch.channels_last)

    # from scratch: one LR for all layers, higher than fine-tuning
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    ckpt = None if args.no_save else CKPT_DIR / f"{run_name}.pt"
    arch = {"pool": args.pool, "width": args.width, "dropout": args.dropout}
    meta = {"run_name": run_name, "model": "owncnn", "arch": arch, "pretrained": False,
            "size": args.size, "y_mean": scaler_y.mean, "y_std": scaler_y.std,
            "args": vars(args)}
    best_mae, best_epoch, hist = fit(
        model, train_dl, val_dl, opt, sched, make_loss(args.loss), scaler_y,
        device, args.epochs, args.patience, ckpt, meta,
        RESULTS_DIR / f"history_{run_name}.csv", amp=amp)
    return {"best_val_mae": best_mae, "best_epoch": best_epoch,
            "epochs_run": len(hist), "device": device_name(device),
            "checkpoint": None if ckpt is None else str(ckpt)}


def main():
    args = parse_args()
    run_name = f"owncnn_{args.pool}_{args.size}px_{args.tag}"
    with track(run_name, notes=f"own CNN size={args.size} pool={args.pool} frac={args.train_frac}") as t:
        out = run(args, run_name)
    out.update({"run_name": run_name, "train_kwh": t.kwh,
                "train_kg_co2eq": t.kg_co2, "train_seconds": t.seconds,
                "hardware": t.hardware, "args": vars(args)})
    (RESULTS_DIR / f"train_{run_name}.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":      # required on Windows
    main()
