"""results/results.csv = the table of Section 3.5 (one row per model).
A row with the same model name is replaced, so re-running is safe."""
import pandas as pd

from config import RESULTS_DIR

COLUMNS = ["model", "params", "mflops_per_img", "test_mae", "test_rmse",
           "test_r2", "train_kwh", "train_kg_co2eq", "project_kg_co2eq",
           "ms_per_img", "model_mb", "kwh_per_1000_pred", "notes"]


def append_result(row: dict):
    path = RESULTS_DIR / "results.csv"
    df = pd.read_csv(path) if path.exists() else pd.DataFrame(columns=COLUMNS)
    df = df[df["model"] != row["model"]]
    df = pd.concat([df, pd.DataFrame([row])], ignore_index=True)
    df.reindex(columns=COLUMNS).to_csv(path, index=False)
