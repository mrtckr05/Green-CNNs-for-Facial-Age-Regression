"""Green trick: decode + resize every image ONCE and store uint8 arrays,
so training epochs never re-read JPEGs. Measured with CodeCarbon too.

Run:   python src/cache_images.py --size 64     (and/or --size 128, 224)
Output: data/cache/utk_<size>.npz  with x_train, y_train, x_val, ...
"""
import argparse

import numpy as np
import pandas as pd
from PIL import Image

from carbon import track
from config import CACHE_DIR, RAW_DIR, SPLIT_DIR


def load_split(name, size):
    df = pd.read_csv(SPLIT_DIR / f"{name}.csv")
    x = np.empty((len(df), size, size, 3), dtype=np.uint8)
    for i, fn in enumerate(df["filename"]):
        with Image.open(RAW_DIR / fn) as im:
            im = im.convert("RGB").resize((size, size), Image.BILINEAR)
            x[i] = np.asarray(im)
    meta = df[["age", "gender", "race"]].to_numpy(dtype=np.int16)
    return x, df["age"].to_numpy(dtype=np.float32), meta


def main(size):
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    arrays = {}
    for name in ["train", "val", "test"]:
        x, y, meta = load_split(name, size)
        arrays[f"x_{name}"], arrays[f"y_{name}"] = x, y
        arrays[f"meta_{name}"] = meta
        print(name, x.shape)
    out = CACHE_DIR / f"utk_{size}.npz"
    np.savez(out, **arrays)
    print("saved", out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", type=int, default=64)
    args = ap.parse_args()
    with track(f"cache_images_{args.size}px"):
        main(args.size)
