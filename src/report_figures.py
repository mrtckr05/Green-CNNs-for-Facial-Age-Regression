"""Figures for the technical report (reads logged results only, trains
nothing):  py -3.12 src/report_figures.py
  results/fig_val_curves.png   val MAE per epoch for every final run
  results/fig_age_mae.png      test MAE per age group (bias analysis)
and prints the derived numbers quoted in the report (break-even etc.)."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config import LOG_DIR, RESULTS_DIR

RUNS = {"std_resnet18_ft_final": "ResNet-18 (ft, 128)",
        "std_mobilenet_v3_large_ft_final": "MobileNetV3-L (ft, 128)",
        "owncnn_avg_64px_final": "Own CNN avg 64",
        "owncnn_max_64px_final": "Own CNN max 64 (final)",
        "owncnn_avg_96px_final": "Own CNN avg 96",
        "owncnn_avg_128px_final": "Own CNN avg 128"}


def curves():
    fig, ax = plt.subplots(figsize=(7, 4.2))
    for run, label in RUNS.items():
        h = pd.read_csv(RESULTS_DIR / f"history_{run}.csv")
        ax.plot(h["epoch"], h["val_mae"], label=label,
                linestyle="--" if run.startswith("std") else "-", linewidth=1.3)
    ax.set_xlabel("epoch")
    ax.set_ylabel("validation MAE (years)")
    ax.set_ylim(5.5, 13)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "fig_val_curves.png", dpi=200)


def age_bars():
    show = ["std_resnet18_ft_final", "std_mobilenet_v3_large_ft_final", "owncnn_max_64px_final"]
    data = {}
    for run in show:
        d = json.loads((RESULTS_DIR / f"final_{run}.json").read_text())
        g = pd.DataFrame(d["test_by_group"]["age_group"])
        data[RUNS[run]] = g.set_index("age_group")["MAE"]
    df = pd.DataFrame(data)
    x = np.arange(len(df))
    w = 0.27
    fig, ax = plt.subplots(figsize=(7, 3.8))
    for i, col in enumerate(df.columns):
        ax.bar(x + (i - 1) * w, df[col], w, label=col)
    ax.set_xticks(x, df.index)
    ax.set_xlabel("true age group (years)")
    ax.set_ylabel("test MAE (years)")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "fig_age_mae.png", dpi=200)


def numbers():
    em = pd.read_csv(LOG_DIR / "emissions.csv")
    kwh = lambda p: em[em["project_name"].str.startswith(f"cse655_{p}")]["energy_consumed"].sum()
    ft = pd.read_csv(RESULTS_DIR / "final_table.csv").set_index("model")
    r, o = "std_resnet18_ft_final", "owncnn_avg_64px_final"
    d_train = kwh(o) - kwh(r)
    d_inf = (ft.loc[r, "kwh_per_1000_pred"] - ft.loc[o, "kwh_per_1000_pred"]) / 1000
    print(f"config kWh resnet {kwh(r):.6f}  own64avg {kwh(o):.6f}  diff {d_train:.2e}")
    print(f"inference kWh/pred saving {d_inf:.2e} -> break-even after {d_train / d_inf:,.0f} predictions")
    print("grid intensity kg/kWh:", (em["emissions"] / em["energy_consumed"]).round(4).unique())
    for run in RUNS:
        h = pd.read_csv(RESULTS_DIR / f"history_{run}.csv")
        print(f"{run:36s} median s/epoch {h['sec'].median():5.1f}")


if __name__ == "__main__":
    curves()
    age_bars()
    numbers()
