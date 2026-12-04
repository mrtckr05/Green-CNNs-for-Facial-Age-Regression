"""Section 3.3: fine-tune a standard model (ResNet-18 / MobileNetV3-Large).
Selection uses VAL only. The test set is NOT touched here; run
evaluate_final.py once on the best checkpoint afterwards.

Examples (Windows PowerShell or any shell, from the project folder):
  python src/train_standard.py --model resnet18
  python src/train_standard.py --model mobilenet_v3_large
  # cheap LR search: 20% of train, 2 epochs, no checkpoint
  python src/train_standard.py --model resnet18 --train-frac 0.2 --epochs 2 --lr-backbone 3e-4 --tag lrs_3e-4 --no-save

Every run (also crashed / stopped ones) is measured by CodeCarbon and
logged under project name  cse655_std_<model>_<ft|scratch>_<tag>.
"""
import argparse
import json

import torch

from carbon import track
from config import CKPT_DIR, RESULTS_DIR, SEED
from datasets import make_loaders, set_seed
from engine import (TargetScaler, device_name, fit, get_device, make_loss)
from standard_models import (MODEL_NAMES, build_model, param_groups,
                             set_backbone_trainable)


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=MODEL_NAMES)
    ap.add_argument("--scratch", action="store_true",
                    help="random init instead of ImageNet weights")
    ap.add_argument("--size", type=int, default=128, help="input resolution")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--patience", type=int, default=3)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr-backbone", type=float, default=1e-4)
    ap.add_argument("--lr-head", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--freeze-epochs", type=int, default=1,
                    help="epochs training only the head before unfreezing")
    ap.add_argument("--loss", default="l1", choices=["l1", "huber", "mse"])
    ap.add_argument("--train-frac", type=float, default=1.0)
    ap.add_argument("--no-amp", action="store_true")
    ap.add_argument("--num-workers", type=int, default=0)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--tag", default="final")
    ap.add_argument("--no-save", action="store_true", help="do not write a checkpoint")
    return ap.parse_args()


def run(args, run_name):
    set_seed(SEED)
    device = get_device(args.device)
    amp = not args.no_amp
    pretrained = not args.scratch
    print(f"[{run_name}] device={device_name(device)} amp={amp and device.type == 'cuda'}")

    train_dl, val_dl, _ = make_loaders(size=args.size, batch_size=args.batch_size,
                                       augment=True, num_workers=args.num_workers,
                                       train_frac=args.train_frac,
                                       pin_memory=device.type == "cuda")
    y_train = train_dl.dataset.y
    scaler_y = TargetScaler(y_train.mean().item(), y_train.std().item())

    model, head = build_model(args.model, pretrained=pretrained)
    model = model.to(device)
    if device.type == "cuda":
        model = model.to(memory_format=torch.channels_last)

    opt = torch.optim.AdamW(param_groups(model, head, args.lr_backbone,
                                         args.lr_head, args.weight_decay))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

    freeze = args.freeze_epochs if pretrained else 0

    def on_epoch_start(epoch):
        # warm-up the new head first so random head gradients do not
        # destroy the pretrained features, then fine-tune everything
        set_backbone_trainable(model, head, trainable=epoch > freeze)

    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    ckpt = None if args.no_save else CKPT_DIR / f"{run_name}.pt"
    meta = {"run_name": run_name, "model": args.model, "pretrained": pretrained,
            "size": args.size, "y_mean": scaler_y.mean, "y_std": scaler_y.std,
            "args": vars(args)}
    best_mae, best_epoch, hist = fit(
        model, train_dl, val_dl, opt, sched, make_loss(args.loss), scaler_y,
        device, args.epochs, args.patience, ckpt, meta,
        RESULTS_DIR / f"history_{run_name}.csv", amp=amp,
        on_epoch_start=on_epoch_start)
    return {"best_val_mae": best_mae, "best_epoch": best_epoch,
            "epochs_run": len(hist), "device": device_name(device),
            "checkpoint": None if ckpt is None else str(ckpt)}


def main():
    args = parse_args()
    init = "scratch" if args.scratch else "ft"
    run_name = f"std_{args.model}_{init}_{args.tag}"
    with track(run_name, notes=f"train size={args.size} frac={args.train_frac}") as t:
        out = run(args, run_name)
    out.update({"run_name": run_name, "train_kwh": t.kwh,
                "train_kg_co2eq": t.kg_co2, "train_seconds": t.seconds,
                "hardware": t.hardware, "args": vars(args)})
    (RESULTS_DIR / f"train_{run_name}.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":      # required on Windows (spawn start method)
    main()
