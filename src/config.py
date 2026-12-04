"""Central configuration. Every script imports from here, so all models
use exactly the same paths, seed, subset and split settings."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# =====================================================================
# PATHS
# Default: everything lives inside the repository folder (data/, splits/,
# results/, logs/, checkpoints/). To keep the dataset elsewhere, set the
# environment variable CSE655_DATA_DIR (folder that contains UTKFace/),
# e.g.  PowerShell:  $env:CSE655_DATA_DIR = "D:\datasets\utk"
#       bash:        export CSE655_DATA_DIR=/data/utk
# (The original runs used exactly these defaults: repo/data and repo/.)
# =====================================================================
import os

DATA_DIR = Path(os.environ.get("CSE655_DATA_DIR", ROOT / "data"))
OUTPUT_DIR = Path(os.environ.get("CSE655_OUTPUT_DIR", ROOT))

RAW_DIR = DATA_DIR / "UTKFace"           # aligned & cropped 200x200 jpgs
CACHE_DIR = DATA_DIR / "cache"           # pre-resized uint8 arrays (.npz)
SPLIT_DIR = OUTPUT_DIR / "splits"        # train.csv / val.csv / test.csv
RESULTS_DIR = OUTPUT_DIR / "results"     # results.csv, metric json files
LOG_DIR = OUTPUT_DIR / "logs"            # CodeCarbon emissions.csv + runs.csv
CKPT_DIR = OUTPUT_DIR / "checkpoints"    # best model weights (.pt)
# =====================================================================

# --- reproducibility ---------------------------------------------------
SEED = 42

# --- dataset selection (Section 3.1) ----------------------------------
AGE_MIN, AGE_MAX = 1, 100     # drop the few 101-116 labels (very rare, noisy)
SUBSET_N = 10_000             # stratified subset of the cleaned UTKFace set
VAL_FRAC, TEST_FRAC = 0.15, 0.15   # -> 70 / 15 / 15

# 5-year bins used for STRATIFICATION (80+ merged into one bin)
STRAT_BIN_WIDTH = 5
STRAT_TOP = 80

# coarse age groups used for REPORTING error per age range
REPORT_AGE_EDGES = [0, 13, 20, 30, 40, 50, 60, 70, 200]
REPORT_AGE_LABELS = ["0-12", "13-19", "20-29", "30-39", "40-49",
                     "50-59", "60-69", "70+"]

GENDER_NAMES = {0: "male", 1: "female"}
RACE_NAMES = {0: "White", 1: "Black", 2: "Asian", 3: "Indian", 4: "Others"}

# SHA-256 of the split files produced on the Mac (22 Nov 2026). Every
# training script checks these, so a different split can never slip in.
EXPECTED_SPLIT_SHA256 = {
    "train": "4471539270680f5c1cffb9a3d54479f8dc193a724698ba97d84156b9fe091554",
    "val": "b5ee37373a22b238ffee68b4b18212d110d0892b5998b383a4a1f4254e332c91",
    "test": "92785e9e26fed2a0295b622e77b5514b15a263d8cd801b267b7e799c8cc8853c",
}

# --- CodeCarbon --------------------------------------------------------
COUNTRY_ISO = "TUR"
CARBON_PROJECT_PREFIX = "cse655"
