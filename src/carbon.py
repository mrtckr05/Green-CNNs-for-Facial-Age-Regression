"""CodeCarbon wrapper. Use it around EVERY run (training, evaluation,
hyper-parameter search, data caching), including runs that crash.

    from carbon import track
    with track("owncnn_run07") as t:
        train(...)
    print(t.kg_co2)

The tracker is stopped in a `finally` block, so a crashed run is still
written to logs/emissions.csv, and logs/runs.csv records status=failed.
"""
import csv
import time
import traceback
from contextlib import contextmanager
from datetime import datetime

from codecarbon import OfflineEmissionsTracker

from config import CARBON_PROJECT_PREFIX, COUNTRY_ISO, LOG_DIR


class _RunInfo:
    kg_co2 = None
    kwh = None
    seconds = None
    status = None
    hardware = None


@contextmanager
def track(run_name: str, notes: str = ""):
    """Measure one run with CodeCarbon (offline mode, Turkey grid mix)."""
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    project = f"{CARBON_PROJECT_PREFIX}_{run_name}"
    # Offline tracker = same measurement as EmissionsTracker, but the grid
    # carbon intensity comes from the built-in table for country "TUR"
    # instead of an IP-geolocation web call.
    tracker = OfflineEmissionsTracker(
        project_name=project,
        country_iso_code=COUNTRY_ISO,
        output_dir=str(LOG_DIR),
        output_file="emissions.csv",
        measure_power_secs=5,
        log_level="error",
    )
    info = _RunInfo()
    start = time.time()
    status = "ok"
    tracker.start()
    try:
        yield info
    except BaseException:
        status = "failed"
        traceback.print_exc()
        raise
    finally:
        kg = tracker.stop()          # always stop -> failed runs logged too
        info.kg_co2 = kg
        data = getattr(tracker, "final_emissions_data", None)
        if data is not None:
            info.kwh = data.energy_consumed
            info.hardware = {"cpu_model": data.cpu_model,
                             "gpu_model": data.gpu_model,
                             "cpu_power_w": data.cpu_power,
                             "gpu_power_w": data.gpu_power}
        info.seconds = time.time() - start
        info.status = status
        _append_run_registry(project, status, info.seconds, kg, notes)


def project_footprint(prefix: str) -> dict:
    """Sum energy/CO2 of ALL runs whose project_name starts with
    'cse655_<prefix>' (training, LR search, failed runs, evaluation)."""
    import pandas as pd
    path = LOG_DIR / "emissions.csv"
    if not path.exists():
        return {"n_runs": 0, "kwh": 0.0, "kg_co2eq": 0.0}
    df = pd.read_csv(path)
    sel = df[df["project_name"].str.startswith(f"{CARBON_PROJECT_PREFIX}_{prefix}")]
    return {"n_runs": int(len(sel)),
            "kwh": float(sel["energy_consumed"].sum()),
            "kg_co2eq": float(sel["emissions"].sum())}


def _append_run_registry(project, status, seconds, kg, notes):
    path = LOG_DIR / "runs.csv"
    new = not path.exists()
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["timestamp", "project_name", "status",
                        "duration_s", "kg_co2eq", "notes"])
        w.writerow([datetime.now().isoformat(timespec="seconds"), project,
                    status, f"{seconds:.2f}",
                    "" if kg is None else f"{kg:.9f}", notes])
