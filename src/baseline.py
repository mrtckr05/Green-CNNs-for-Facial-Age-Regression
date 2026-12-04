"""Section 3.1 trivial baseline: always predict the TRAIN mean
(and, for reference, the train median, which minimises MAE).

Run:   python src/baseline.py
Writes results/baseline_metrics.json and rows in results/results.csv.
The test set is touched exactly once here, as for every final model.
"""
import json

import numpy as np
import pandas as pd

from carbon import track
from config import RESULTS_DIR, SPLIT_DIR
from metrics import group_metrics, regression_metrics
from results_table import append_result


def run():
    train = pd.read_csv(SPLIT_DIR / "train.csv")
    val = pd.read_csv(SPLIT_DIR / "val.csv")
    test = pd.read_csv(SPLIT_DIR / "test.csv")
    out = {}
    for name, const in [("mean", train["age"].mean()),
                        ("median", train["age"].median())]:
        res = {"constant_prediction": float(const)}
        for split_name, df in [("val", val), ("test", test)]:
            pred = np.full(len(df), const)
            res[split_name] = regression_metrics(df["age"], pred)
        pred = np.full(len(test), const)
        res["test_by_group"] = {
            by: group_metrics(test, pred, by).to_dict(orient="records")
            for by in ["gender_name", "race_name", "age_group"]}
        out[name] = res
    return out


if __name__ == "__main__":
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with track("baseline_mean_median", notes="constant predictors") as t:
        out = run()
    out["carbon"] = {"kg_co2eq": t.kg_co2, "duration_s": t.seconds}
    (RESULTS_DIR / "baseline_metrics.json").write_text(
        json.dumps(out, indent=2, default=str))
    for name in ["mean", "median"]:
        m = out[name]["test"]
        append_result({"model": f"{name.capitalize()} baseline",
                       "params": 0, "mflops_per_img": 0,
                       "test_mae": m["MAE"], "test_rmse": m["RMSE"],
                       "test_r2": m["R2"]})
        print(f"{name:>6}: predict {out[name]['constant_prediction']:.2f} y | "
              f"val MAE {out[name]['val']['MAE']:.3f} | "
              f"test MAE {m['MAE']:.3f}  RMSE {m['RMSE']:.3f}  R2 {m['R2']:.4f}")
    mae_mean = out["mean"]["test"]["MAE"]
    print(f"\nAcceptability bound from baseline: MAE_own <= 0.6 * {mae_mean:.3f}"
          f" = {0.6 * mae_mean:.3f} years")
