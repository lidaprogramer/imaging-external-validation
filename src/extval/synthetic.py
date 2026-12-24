"""Fake patches in the CAMELYON17-WILDS folder layout, for testing the code.

They are cartoon images, not histology. Results on them say nothing about any
clinical question: they only show that the pipeline runs and finds the shift
that was deliberately built in (stain colour and tumour contrast by hospital).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

SIZE = 96
_YY, _XX = np.mgrid[:SIZE, :SIZE]


def _patch(rng, tumour, stain, contrast):
    background = np.array([232, 190, 214], float) + stain
    image = np.broadcast_to(background, (SIZE, SIZE, 3)).copy()
    count = rng.poisson(16 + 3.5 * contrast * tumour)
    for _ in range(count):
        cx, cy = rng.uniform(0, SIZE, 2)
        radius = rng.normal(3.6 + 0.45 * contrast * tumour, 0.9)
        mask = (_XX - cx) ** 2 + (_YY - cy) ** 2 < max(radius, 1.5) ** 2
        image[mask] = np.array([105, 70, 150], float) + 0.6 * stain + rng.normal(0, 10, 3)
    image += rng.normal(0, 9, image.shape)
    return np.clip(image, 0, 255).astype(np.uint8)


def make_dataset(root, patients_per_center=8, patches_per_patient=60, seed=0):
    root = Path(root)
    if (root / "metadata.csv").exists():
        return root
    rng = np.random.default_rng(seed)
    stains = {0: (0, 0, 0), 1: (-14, -8, 4), 2: (-34, -26, -10), 3: (6, 5, -4), 4: (-6, 6, 6)}
    contrasts = {0: 1.0, 1: 0.8, 2: 0.55, 3: 1.05, 4: 0.95}
    rows, slide, patient_number = [], 0, 0
    for center in range(5):
        for _ in range(patients_per_center):
            patient, node = f"{patient_number:03d}", int(rng.integers(0, 5))
            folder = root / "patches" / f"patient_{patient}_node_{node}"
            folder.mkdir(parents=True, exist_ok=True)
            stain = np.array(stains[center], float) + rng.normal(0, 7, 3)
            contrast = max(0.2, contrasts[center] + rng.normal(0, 0.15))
            burden = rng.beta(2, 2)
            for index in range(patches_per_patient):
                tumour = int(rng.random() < burden)
                x, y = 96 * index, 96 * int(rng.integers(0, 500))
                name = f"patch_patient_{patient}_node_{node}_x_{x}_y_{y}.png"
                Image.fromarray(_patch(rng, tumour, stain, contrast)).save(folder / name)
                rows.append((patient, node, x, y, tumour, slide, center))
            slide += 1
            patient_number += 1
    columns = ["patient", "node", "x_coord", "y_coord", "tumor", "slide", "center"]
    pd.DataFrame(rows, columns=columns).to_csv(root / "metadata.csv")
    return root
