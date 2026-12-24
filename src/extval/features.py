"""Image features: a transparent baseline and a frozen ImageNet network."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .data import fingerprint, read_image

HANDCRAFTED = (
    [f"{c}_{s}" for c in ("red", "green", "blue") for s in ("mean", "sd", "p10", "p90")]
    + ["od_mean", "od_sd", "od_p90", "saturation_mean", "saturation_sd", "dark_fraction"]
    + ["gradient_mean", "gradient_sd", "gradient_p90"]
    + ["od_centre_mean", "od_centre_minus_border"]
)


def handcrafted(image):
    """Colour, optical-density and edge statistics of one RGB patch."""
    x = image.astype(float)
    out = []
    for channel in range(3):
        v = x[..., channel]
        out += [v.mean(), v.std(), *np.percentile(v, [10, 90])]
    od = -np.log((x + 1) / 256).mean(axis=2)
    high, low = x.max(axis=2), x.min(axis=2)
    saturation = (high - low) / np.maximum(high, 1)
    out += [od.mean(), od.std(), np.percentile(od, 90)]
    out += [saturation.mean(), saturation.std(), (od > 0.7).mean()]
    gy, gx = np.gradient(od)
    gradient = np.hypot(gx, gy)
    out += [gradient.mean(), gradient.std(), np.percentile(gradient, 90)]
    height, width = od.shape
    centre = np.zeros_like(od, bool)
    centre[height // 3 : 2 * height // 3, width // 3 : 2 * width // 3] = True
    out += [od[centre].mean(), od[centre].mean() - od[~centre].mean()]
    return np.array(out)


def _resnet_features(paths, architecture, pretrained, batch_size, workers):
    import torch
    from torch.utils.data import DataLoader, Dataset
    from torchvision import models

    weights = "IMAGENET1K_V1" if pretrained else None
    network = getattr(models, architecture)(weights=weights)
    network.fc = torch.nn.Identity()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    network = network.eval().to(device)
    mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    sd = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)

    class Patches(Dataset):
        def __len__(self):
            return len(paths)

        def __getitem__(self, i):
            return torch.from_numpy(read_image(paths[i]).copy()).permute(2, 0, 1)

    out = []
    with torch.inference_mode():
        for batch in DataLoader(Patches(), batch_size=batch_size, num_workers=workers):
            batch = (batch.to(device).float() / 255 - mean) / sd
            out.append(network(batch).float().cpu().numpy())
    return np.concatenate(out)


def extract(df, kind, cache_dir, pretrained=True, batch_size=256, workers=2):
    """kind: 'handcrafted', 'resnet18' or 'resnet50'. Cached on disk."""
    cache = Path(cache_dir) / f"{kind}_{fingerprint(df, f'{kind}{pretrained}')}.npy"
    if cache.exists():
        return np.load(cache)
    paths = df["path"].tolist()
    if kind == "handcrafted":
        X = np.stack([handcrafted(read_image(path)) for path in paths])
    elif kind in ("resnet18", "resnet50"):
        X = _resnet_features(paths, kind, pretrained, batch_size, workers)
    else:
        raise ValueError(f"unknown feature kind: {kind}")
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.save(cache, X)
    return X
