"""PyTorch Dataset over the cached arrays. Every model (own CNN and
standard models) loads data through this module -> identical splits and
identical pre-processing.

    from datasets import make_loaders
    train_dl, val_dl, test_dl = make_loaders(size=128, batch_size=64)
"""
import hashlib

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from config import CACHE_DIR, EXPECTED_SPLIT_SHA256, SEED, SPLIT_DIR

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def verify_splits(strict=True):
    """Fairness guard: refuse to train on a split that differs from the
    one fixed on 22 Nov (all models must share it)."""
    bad = []
    for name, expected in EXPECTED_SPLIT_SHA256.items():
        path = SPLIT_DIR / f"{name}.csv"
        if not path.exists():
            bad.append(f"{name}: missing ({path})")
            continue
        got = hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
        if got != expected:
            bad.append(f"{name}: sha256 {got[:12]}... != expected {expected[:12]}...")
    if bad and strict:
        raise RuntimeError("Split check failed -> copy splits/ from the Mac "
                           "(do not re-split):\n  " + "\n  ".join(bad))
    return not bad


class CachedFaces(Dataset):
    def __init__(self, x, y, augment=False):
        # uint8 NHWC -> uint8 NCHW; converted to float per item (saves RAM).
        # ImageNet normalisation for ALL models, pretrained or not.
        self.x = torch.from_numpy(x).permute(0, 3, 1, 2).contiguous()
        self.y = torch.from_numpy(y).float()
        self.augment = augment
        self.mean = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
        self.std = torch.tensor(IMAGENET_STD).view(3, 1, 1)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        img = self.x[i].float().div_(255.0)
        if self.augment and torch.rand(1).item() < 0.5:
            img = torch.flip(img, dims=[2])          # horizontal flip
        img = (img - self.mean) / self.std
        return img, self.y[i]


def load_cache(size):
    path = CACHE_DIR / f"utk_{size}.npz"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run: python src/cache_images.py --size {size}")
    return np.load(path)


def make_loaders(size=64, batch_size=128, augment=True, num_workers=0,
                 train_frac=1.0, pin_memory=False):
    """train_frac < 1 -> a fixed (seeded) random part of TRAIN only, for
    cheap learning-rate searches. Val and test are never reduced.

    num_workers=0 is the safe default on Windows (no worker processes to
    spawn); the data is already decoded in RAM so it is rarely a bottleneck."""
    verify_splits()
    data = load_cache(size)
    x_tr, y_tr = data["x_train"], data["y_train"]
    if train_frac < 1.0:
        rng = np.random.default_rng(SEED)
        idx = np.sort(rng.choice(len(y_tr), int(len(y_tr) * train_frac), replace=False))
        x_tr, y_tr = x_tr[idx], y_tr[idx]
    g = torch.Generator().manual_seed(SEED)
    kw = dict(batch_size=batch_size, num_workers=num_workers,
              pin_memory=pin_memory, persistent_workers=num_workers > 0)
    train = CachedFaces(x_tr, y_tr, augment=augment)
    val = CachedFaces(data["x_val"], data["y_val"])
    test = CachedFaces(data["x_test"], data["y_test"])
    return (DataLoader(train, shuffle=True, generator=g, drop_last=False, **kw),
            DataLoader(val, shuffle=False, **kw),
            DataLoader(test, shuffle=False, **kw))


def set_seed(seed=SEED, deterministic=False):
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    # cudnn.benchmark picks the fastest conv algorithm (= less energy) but
    # makes results very slightly non-deterministic. We prefer speed.
    torch.backends.cudnn.benchmark = not deterministic
    torch.backends.cudnn.deterministic = deterministic
