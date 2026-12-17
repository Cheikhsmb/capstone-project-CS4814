"""Synthetic-hotspot benchmark: the dataset has no pixel masks, so we create images whose true mask is known.

We take real No-Anomaly modules and add 0-3 Gaussian hot blobs of random size, place and strength.
Then we re-stretch the image to 0-255, exactly like the camera export does. The true mask of a blob is
every pixel where the added heat is at least half of that blob's peak.
"""
import numpy as np


def make(base_imgs, seed, p_empty=0.15):
    rng = np.random.default_rng(seed)
    H, W = base_imgs.shape[1:]
    yy, xx = np.mgrid[0:H, 0:W]
    imgs, masks = [], []
    for img in base_imgs:
        x = img.astype(np.float32)
        mask = np.zeros((H, W), bool)
        n = 0 if rng.random() < p_empty else rng.integers(1, 4)
        for _ in range(n):
            cy, cx = rng.uniform(2, H - 3), rng.uniform(2, W - 3)
            sy, sx = rng.uniform(0.7, 2.6), rng.uniform(0.7, 2.6)
            amp = rng.uniform(20, 80)                        # grey levels added at the blob centre
            g = np.exp(-(((yy - cy) / sy) ** 2 + ((xx - cx) / sx) ** 2) / 2)
            x += amp * g
            mask |= g >= 0.5
        x = (x - x.min()) / max(x.max() - x.min(), 1e-6) * 255     # per-image stretch, as in the real JPGs
        imgs.append(np.clip(np.round(x), 0, 255).astype(np.uint8))
        masks.append(mask)
    return np.stack(imgs), np.stack(masks)
