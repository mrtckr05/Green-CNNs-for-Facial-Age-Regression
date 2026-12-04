"""Section 3.1: parse UTKFace, clean it, take a stratified subset and make
ONE fixed, seeded train / val / test split that every model reuses.

Run once:   python src/data_prep.py
Outputs:    splits/all_clean.csv, splits/excluded.csv,
            splits/train.csv, splits/val.csv, splits/test.csv,
            splits/split_summary.json, splits/target_distribution.md,
            splits/age_hist.png

UTKFace file name format:  [age]_[gender]_[race]_[date&time].jpg.chip.jpg
    age 0-116, gender 0=male 1=female,
    race 0=White 1=Black 2=Asian 3=Indian 4=Others
"""
import hashlib
import json
import re
import sys

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from carbon import track
from config import (AGE_MAX, AGE_MIN, RAW_DIR, SEED, SPLIT_DIR,
                    STRAT_BIN_WIDTH, STRAT_TOP, SUBSET_N, TEST_FRAC,
                    VAL_FRAC)
from metrics import add_report_groups

NAME_RE = re.compile(r"^(\d{1,3})_([01])_([0-4])_(\d+)\.jpg(\.chip\.jpg)?$")
MIN_STRATUM = 6   # strata smaller than this are merged (needs >=2 per split)


def md5(path, chunk=1 << 16):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def parse_folder(folder):
    files = sorted(p for p in folder.iterdir() if p.suffix.lower() == ".jpg")
    if not files:
        sys.exit(f"No .jpg files in {folder}. Download UTKFace first "
                 "(see docs/DATASET.md).")
    good, bad = [], []
    for p in files:
        m = NAME_RE.match(p.name)
        if m is None:
            bad.append({"filename": p.name, "reason": "malformed_name"})
            continue
        good.append({"filename": p.name, "age": int(m.group(1)),
                     "gender": int(m.group(2)), "race": int(m.group(3)),
                     "md5": md5(p)})
    return pd.DataFrame(good), bad


def remove_duplicates(df, bad):
    """Exact duplicate images would leak between train and test.
    Same bytes + same labels  -> keep the first copy.
    Same bytes + different labels -> label noise, drop all copies."""
    keep = []
    for _, grp in df.groupby("md5", sort=False):
        if len(grp) == 1:
            keep.append(grp.index[0])
            continue
        if grp[["age", "gender", "race"]].nunique().max() == 1:
            keep.append(grp.index[0])
            reason = "duplicate_image"
            dropped = grp.index[1:]
        else:
            reason = "duplicate_conflicting_labels"
            dropped = grp.index
        for i in dropped:
            bad.append({"filename": df.at[i, "filename"], "reason": reason})
    return df.loc[sorted(keep)].reset_index(drop=True)


def strat_labels(df):
    """Stratum = 5-year age bin x gender x race, so every split has the same
    age distribution AND the same group mix (needed for the bias analysis).
    Strata that are too small fall back to age bin x gender, then to the
    age bin alone, then to one shared 'rare' stratum."""
    age_bin = (np.minimum(df["age"], STRAT_TOP) // STRAT_BIN_WIDTH)
    age_bin = "a" + age_bin.astype(int).astype(str)
    levels = [age_bin + "_g" + df["gender"].astype(str)
              + "_r" + df["race"].astype(str),
              age_bin + "_g" + df["gender"].astype(str),
              age_bin]
    lab = levels[0]
    for coarser in levels[1:] + [pd.Series("rare", index=df.index)]:
        counts = lab.value_counts()
        lab = lab.where(lab.map(counts) >= MIN_STRATUM, coarser)
    return lab


def main():
    SPLIT_DIR.mkdir(parents=True, exist_ok=True)
    df, bad = parse_folder(RAW_DIR)
    n_raw = len(df) + len(bad)
    df = remove_duplicates(df, bad)
    out_of_range = ~df["age"].between(AGE_MIN, AGE_MAX)
    for fn in df.loc[out_of_range, "filename"]:
        bad.append({"filename": fn, "reason": f"age_outside_{AGE_MIN}_{AGE_MAX}"})
    df = df.loc[~out_of_range].reset_index(drop=True)
    df.drop(columns="md5").to_csv(SPLIT_DIR / "all_clean.csv", index=False)
    pd.DataFrame(bad).to_csv(SPLIT_DIR / "excluded.csv", index=False)

    # 1) stratified subset (keeps the age/gender distribution of the full set)
    if len(df) > SUBSET_N:
        df, _ = train_test_split(df, train_size=SUBSET_N, random_state=SEED,
                                 stratify=strat_labels(df))
    df = df.reset_index(drop=True)

    # 2) test split, then val split, both stratified on the same strata
    rest, test = train_test_split(df, test_size=TEST_FRAC, random_state=SEED,
                                  stratify=strat_labels(df))
    val_rel = VAL_FRAC / (1.0 - TEST_FRAC)
    train, val = train_test_split(rest, test_size=val_rel, random_state=SEED,
                                  stratify=strat_labels(rest))

    cols = ["filename", "age", "gender", "race"]
    for name, part in [("train", train), ("val", val), ("test", test)]:
        # lineterminator="\n" -> identical bytes (and hash) on Windows and Mac
        part.sort_values("filename")[cols].to_csv(SPLIT_DIR / f"{name}.csv",
                                                  index=False,
                                                  lineterminator="\n")
    summarise(n_raw, bad, train, val, test)


def sha256(path):
    # normalise Windows line endings so a copied/checked-out file hashes the same
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def summarise(n_raw, bad, train, val, test):
    parts = {"train": train, "val": val, "test": test}
    reasons = pd.Series([b["reason"] for b in bad]).value_counts().to_dict()
    summary = {
        "seed": SEED, "subset_n": SUBSET_N,
        "n_raw_files": n_raw, "excluded": reasons,
        "sizes": {k: len(v) for k, v in parts.items()},
        "age_stats": {k: {"mean": round(v["age"].mean(), 3),
                          "median": float(v["age"].median()),
                          "std": round(v["age"].std(), 3),
                          "min": int(v["age"].min()),
                          "max": int(v["age"].max())}
                      for k, v in parts.items()},
        "sha256": {k: sha256(SPLIT_DIR / f"{k}.csv") for k in parts},
    }
    (SPLIT_DIR / "split_summary.json").write_text(json.dumps(summary, indent=2))

    # distribution tables: share (%) of each group in each split
    lines = ["# Target / group distribution per split", "",
             f"Seed {SEED}, subset {SUBSET_N}, sizes "
             + ", ".join(f"{k}={len(v)}" for k, v in parts.items()), ""]
    for col in ["age_group", "gender_name", "race_name"]:
        tab = pd.DataFrame({k: add_report_groups(v)[col]
                            .value_counts(normalize=True).sort_index() * 100
                            for k, v in parts.items()}).round(1)
        cnt = add_report_groups(train)[col].value_counts().sort_index()
        tab.insert(0, "train_count", cnt)
        lines += [f"## {col} (% of split)", "", tab.to_markdown(), ""]
    (SPLIT_DIR / "target_distribution.md").write_text("\n".join(lines))

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(8, 4))
        bins = np.arange(0, 102, 2)
        for k, v in parts.items():
            ax.hist(v["age"], bins=bins, density=True, histtype="step",
                    linewidth=1.5, label=f"{k} (n={len(v)})")
        ax.set_xlabel("age (years)")
        ax.set_ylabel("density")
        ax.set_title("UTKFace subset: age distribution per split")
        ax.legend()
        fig.tight_layout()
        fig.savefig(SPLIT_DIR / "age_hist.png", dpi=150)
    except ImportError:
        pass
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    with track("data_prep_split", notes="parse+dedup+subset+split"):
        main()
