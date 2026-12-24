"""Loading CAMELYON17-WILDS and guarding against leakage between hospitals."""

from __future__ import annotations

import hashlib
import tarfile
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

# Pinned revision, copied from the official ``wilds`` package (v2.0.1).
URL = (
    "https://huggingface.co/datasets/pangwei/wilds-camelyon17/resolve/"
    "2ed40cf44d4e63de0e89f756e5ef95108127c1df/camelyon17_v1.0.tar.gz"
)
EXPECTED = {"patches": 455_954, "centers": 5, "slides": 50}
COLUMNS = ["patient", "node", "x_coord", "y_coord", "tumor", "slide", "center"]


def download(root):
    """Download (about 10.7 GB) and extract. Safe to call again."""
    root = Path(root)
    if (root / "metadata.csv").exists() or list(root.glob("*/metadata.csv")):
        return root
    root.mkdir(parents=True, exist_ok=True)
    archive = root / "camelyon17_v1.0.tar.gz"
    if not archive.exists():
        partial = archive.with_suffix(".partial")
        print(f"Downloading about 10.7 GB to {archive} ...")
        urllib.request.urlretrieve(URL, partial)
        partial.rename(archive)
    print("Extracting ...")
    with tarfile.open(archive) as tar:
        tar.extractall(root, filter="data")
    archive.unlink()  # free the disk space once extraction has succeeded
    return root


def load_metadata(root, check_official=False):
    root = Path(root)
    path = root / "metadata.csv"
    if not path.exists():
        found = list(root.glob("*/metadata.csv"))
        if len(found) != 1:
            raise FileNotFoundError(f"metadata.csv not found under {root}")
        path, root = found[0], found[0].parent
    df = pd.read_csv(path, index_col=0, dtype={"patient": str})
    missing = set(COLUMNS) - set(df.columns)
    if missing:
        raise ValueError(f"metadata.csv lacks columns: {sorted(missing)}")
    df = df[COLUMNS].copy()
    df["path"] = [
        str(
            root / f"patches/patient_{r.patient}_node_{r.node}"
            f"/patch_patient_{r.patient}_node_{r.node}_x_{r.x_coord}_y_{r.y_coord}.png"
        )
        for r in df.itertuples()
    ]
    if check_official:
        found = {"patches": len(df), "centers": df.center.nunique(), "slides": df.slide.nunique()}
        if found != EXPECTED:
            raise ValueError(f"unexpected dataset contents: {found}, expected {EXPECTED}")
    check_no_leakage(df)
    return df


def check_no_leakage(df):
    """A patient must belong to one hospital only, and no patch may repeat."""
    centres = df.groupby("patient")["center"].nunique()
    if (centres > 1).any():
        raise ValueError(f"patients in several hospitals: {list(centres[centres > 1].index)}")
    if df.duplicated(["patient", "node", "x_coord", "y_coord"]).any():
        raise ValueError("duplicate patches in metadata")


def sample_patches(df, per_center, seed=0):
    """Simple random sample within each hospital; keeps its class balance."""
    parts = [
        group.sample(min(per_center, len(group)), random_state=seed)
        for _, group in df.groupby("center")
    ]
    return pd.concat(parts).sort_index().reset_index(drop=True)


def read_image(path):
    with Image.open(path) as image:
        return np.asarray(image.convert("RGB"))


def fingerprint(df, name):
    """Cache key that changes whenever the sampled patches change."""
    text = name + "|".join(df["path"])
    return hashlib.sha256(text.encode()).hexdigest()[:12]
