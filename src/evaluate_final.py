"""Final, ONE-TIME test evaluation of a trained checkpoint + all cost
numbers required by Section 3.4, then one row in results/results.csv.

  python src/evaluate_final.py --ckpt checkpoints/std_resnet18_ft_final.pt

Measured runs (CodeCarbon):
  <run>_test_inference  : predicting the 1500 test images (repeated
                          --energy-repeats times for a stable energy number;
                          metrics come from the first pass only)
  <run>_latency         : batch-1 latency benchmark
A marker file prevents a second look at the test set (use --force only if
the first evaluation crashed, and say so in the report).
"""
import argparse
import json

import torch

from carbon import project_footprint, track
from config import RESULTS_DIR, SPLIT_DIR
from datasets import make_loaders, set_seed
from engine import (TargetScaler, count_params, device_name, file_size_mb,
                    flops_per_image, get_device, latency_ms, predict)
from metrics import group_metrics, regression_metrics
from results_table import append_result
from owncnn import build_owncnn
from standard_models import build_model

import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--energy-repeats", type=int, default=5)
    ap.add_argument("--no-amp", action="store_true")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    set_seed()
    device = get_device(args.device)
    amp = not args.no_amp
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    run = ck["run_name"]
    marker = RESULTS_DIR / "test_used" / f"{run}.done"
    if marker.exists() and not args.force:
        raise SystemExit(f"Test set already used for {run} ({marker}). "
                         "The test set is evaluated once per final model.")

    if ck["model"] == "owncnn":
        model, _ = build_owncnn(**ck["arch"])
    else:
        model, _ = build_model(ck["model"], pretrained=False)   # weights from ckpt
    model.load_state_dict(ck["state_dict"])
    params = count_params(model)
    flops = flops_per_image(model, ck["size"], "cpu")
    model = model.to(device)
    scaler_y = TargetScaler(ck["y_mean"], ck["y_std"])
    _, _, test_dl = make_loaders(size=ck["size"], batch_size=args.batch_size,
                                 augment=False, pin_memory=device.type == "cuda")
    test_df = pd.read_csv(SPLIT_DIR / "test.csv")

    with track(f"{run}_test_inference", notes=f"x{args.energy_repeats}") as t_inf:
        pred, true = predict(model, test_dl, scaler_y, device, amp)
        for _ in range(args.energy_repeats - 1):
            predict(model, test_dl, scaler_y, device, amp)
    marker.parent.mkdir(parents=True, exist_ok=True)
    marker.write_text("evaluated\n")

    assert (true == test_df["age"].to_numpy()).all(), "test order mismatch"
    m = regression_metrics(true, pred)
    n_pred = len(true) * args.energy_repeats
    kwh_per_1000 = None if t_inf.kwh is None else t_inf.kwh / n_pred * 1000

    with track(f"{run}_latency"):
        lat = latency_ms(model, ck["size"], device)

    train_info_path = RESULTS_DIR / f"train_{run}.json"
    train_info = json.loads(train_info_path.read_text()) if train_info_path.exists() else {}
    # all runs of this model configuration: training, LR searches, failed
    # runs and evaluation, e.g. prefix "std_resnet18_ft"
    if ck["model"] == "owncnn":
        prefix = "owncnn"     # all own-CNN runs: every size, ablation, search
    else:
        prefix = f"std_{ck['model']}_{'ft' if ck['pretrained'] else 'scratch'}"
    proj = project_footprint(prefix)

    out = {"run": run, "device": device_name(device), "test": m,
           "test_by_group": {by: group_metrics(test_df, pred, by).to_dict(orient="records")
                             for by in ["gender_name", "race_name", "age_group"]},
           "params": params, "flops_per_img": flops, "macs_per_img": flops / 2,
           "model_mb": file_size_mb(args.ckpt), "ms_per_img_batch1": lat,
           "kwh_per_1000_pred": kwh_per_1000, "train": train_info,
           "project_footprint": proj, "best_val_mae": ck.get("best_val_mae"),
           "best_epoch": ck.get("best_epoch")}
    (RESULTS_DIR / f"final_{run}.json").write_text(json.dumps(out, indent=2, default=str))
    pd.DataFrame({"filename": test_df["filename"], "age": true, "pred": pred}) \
        .to_csv(RESULTS_DIR / f"test_predictions_{run}.csv", index=False)

    append_result({"model": run, "params": params, "mflops_per_img": flops / 1e6,
                   "test_mae": m["MAE"], "test_rmse": m["RMSE"], "test_r2": m["R2"],
                   "train_kwh": train_info.get("train_kwh"),
                   "train_kg_co2eq": train_info.get("train_kg_co2eq"),
                   "project_kg_co2eq": proj["kg_co2eq"], "ms_per_img": lat,
                   "model_mb": out["model_mb"], "kwh_per_1000_pred": kwh_per_1000,
                   "notes": f"{device_name(device)}, size {ck['size']}"})
    print(json.dumps({k: out[k] for k in ["run", "test", "params", "flops_per_img",
                                           "model_mb", "ms_per_img_batch1",
                                           "kwh_per_1000_pred", "project_footprint"]},
                     indent=2, default=str))


if __name__ == "__main__":      # required on Windows
    main()
