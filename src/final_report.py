"""Section 3.5: final table + error-vs-CO2 plot with the Pareto front.
Reads only logged files (results/final_*.json, logs/emissions.csv); trains
nothing, so it is not a measured run.

    py -3.12 src/final_report.py

Footprint definitions (all from logs/emissions.csv):
  config kg   = every run of ONE configuration: its training run + its test
                inference + latency run  (prefix = run name)
  family kg   = the whole project of one model: all its configurations,
                ablations, searches and failed runs (prefix "owncnn",
                "std_resnet18_ft", "std_mobilenet_v3_large_ft")
  shared kg   = runs every model depends on: data prep, caching, baseline,
                setup smoke test
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from config import LOG_DIR, RESULTS_DIR

FAMILIES = {"owncnn": "own CNN (all configs + ablations)",
            "std_resnet18_ft": "ResNet-18 ft",
            "std_mobilenet_v3_large_ft": "MobileNetV3-L ft"}
SHARED = ["data_prep", "cache_images", "baseline", "smoke"]
UNMEASURED_NOTE = ("std_resnet18_ft_final_aborted: killed after 1 epoch, not measured "
                   "(est. ~0.0002 kg CO2eq, see logs/runs.csv)")


def footprint(em, prefix):
    sel = em[em["project_name"].str.startswith(f"cse655_{prefix}")]
    return {"n_runs": len(sel), "kwh": sel["energy_consumed"].sum(),
            "kg": sel["emissions"].sum()}


def pareto(df):
    """A point is on the front if no other point has lower (or equal) CO2
    AND lower MAE. Sorted by CO2, keep each new best MAE."""
    front, best = [], float("inf")
    for i, r in df.sort_values("config_kg").iterrows():
        if r["test_mae"] < best:
            front.append(i)
            best = r["test_mae"]
    return front


def main():
    em = pd.read_csv(LOG_DIR / "emissions.csv")
    res = pd.read_csv(RESULTS_DIR / "results.csv")
    base = res[res["model"] == "Mean baseline"].iloc[0]
    models = res[~res["model"].str.contains("baseline")].copy()

    models["config_kg"] = [footprint(em, m)["kg"] for m in models["model"]]
    models["config_kwh"] = [footprint(em, m)["kwh"] for m in models["model"]]
    fam_of = lambda m: next(f for f in FAMILIES if m.startswith(f))
    models["family_kg"] = [footprint(em, fam_of(m))["kg"] for m in models["model"]]
    models = models.drop(columns=["project_kg_co2eq"])

    best_std = models[models["model"].str.startswith("std_")]["test_mae"].min()
    bound = min(1.15 * best_std, 0.6 * base["test_mae"])
    models["acceptable"] = [(not m.startswith("owncnn")) or mae <= bound
                            for m, mae in zip(models["model"], models["test_mae"])]
    front = pareto(models)
    models["pareto"] = models.index.isin(front)

    shared = {k: footprint(em, k) for k in SHARED}
    fams = {k: footprint(em, k) for k in FAMILIES}
    total = {"n_runs": len(em), "kwh": em["energy_consumed"].sum(), "kg": em["emissions"].sum()}

    cols = ["model", "params", "mflops_per_img", "test_mae", "test_rmse", "test_r2",
            "train_kwh", "train_kg_co2eq", "config_kg", "family_kg", "ms_per_img",
            "model_mb", "kwh_per_1000_pred", "acceptable", "pareto"]
    models[cols].to_csv(RESULTS_DIR / "final_table.csv", index=False)

    # ---- markdown summary for the report
    L = ["# Final results (test set, RTX 3070, Turkey grid)", "",
         f"Acceptance: MAE_own <= min(1.15 x {best_std:.3f}, 0.6 x {base['test_mae']:.3f}) = **{bound:.3f}**", "",
         "| model | params | MFLOPs/img | test MAE | RMSE | R2 | train kWh | train kg | config kg | ms/img | MB | kWh/1000 pred | ok | Pareto |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
         f"| Mean baseline | 0 | 0 | {base['test_mae']:.2f} | {base['test_rmse']:.2f} | {base['test_r2']:.3f} | - | - | - | - | - | - | | |"]
    for _, r in models.sort_values("test_mae").iterrows():
        L.append(f"| {r['model']} | {int(r['params']):,} | {r['mflops_per_img']:.1f} | {r['test_mae']:.3f} | "
                 f"{r['test_rmse']:.2f} | {r['test_r2']:.3f} | {r['train_kwh']:.4f} | {r['train_kg_co2eq']:.4f} | "
                 f"{r['config_kg']:.4f} | {r['ms_per_img']:.2f} | {r['model_mb']:.1f} | {r['kwh_per_1000_pred']:.2e} | "
                 f"{'yes' if r['acceptable'] else 'NO'} | {'*' if r['pareto'] else ''} |")
    L += ["", "## Project footprint (sum of all measured runs)", "",
          "| part | runs | kWh | kg CO2eq |", "|---|---|---|---|"]
    for k, v in fams.items():
        L.append(f"| {FAMILIES[k]} | {v['n_runs']} | {v['kwh']:.4f} | {v['kg']:.4f} |")
    for k, v in shared.items():
        L.append(f"| shared: {k} | {v['n_runs']} | {v['kwh']:.5f} | {v['kg']:.5f} |")
    L += [f"| **whole project** | {total['n_runs']} | {total['kwh']:.4f} | {total['kg']:.4f} |",
          "", f"Not measured: {UNMEASURED_NOTE}."]
    (RESULTS_DIR / "final_table.md").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))

    # ---- plot: error vs config kg CO2 (log x), Pareto front marked
    fig, ax = plt.subplots(figsize=(7.5, 5))
    for _, r in models.iterrows():
        own = r["model"].startswith("owncnn")
        ax.scatter(r["config_kg"], r["test_mae"], s=70, marker="o" if own else "s",
                   color="tab:green" if own else "tab:blue", zorder=3,
                   edgecolor="black" if r["pareto"] else "none", linewidth=1.5)
        label = r["model"].replace("_final", "").replace("std_", "")
        ax.annotate(label, (r["config_kg"], r["test_mae"]), textcoords="offset points",
                    xytext=(6, 4), fontsize=8)
    pf = models[models["pareto"]].sort_values("config_kg")
    ax.step(pf["config_kg"], pf["test_mae"], where="post", color="black",
            linestyle="--", linewidth=1, label="Pareto front", zorder=2)
    ax.axhline(1.15 * best_std, color="tab:red", linestyle=":", linewidth=1,
               label=f"1.15 x best standard = {1.15 * best_std:.2f}")
    ax.set_xscale("log")
    ax.set_xlabel("kg CO2eq of the configuration (train + test + latency), log scale")
    ax.set_ylabel("test MAE (years)")
    ax.set_title(f"Error vs emissions (mean baseline MAE = {base['test_mae']:.2f})")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "pareto_mae_vs_co2.png", dpi=200)
    print("saved", RESULTS_DIR / "pareto_mae_vs_co2.png")


if __name__ == "__main__":
    main()
