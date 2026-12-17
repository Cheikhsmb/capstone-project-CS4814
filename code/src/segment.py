"""Classical hotspot segmentation on the relative-temperature map R."""
import numpy as np
import cv2
from skimage.filters import threshold_otsu
from skimage.morphology import remove_small_objects


def clean(mask, min_size=2):
    """Remove isolated noisy pixels: blobs smaller than `min_size` pixels (8-connectivity)."""
    if min_size <= 1 or not mask.any():
        return mask
    return remove_small_objects(mask, max_size=min_size - 1, connectivity=2)


def otsu(R):
    """Classical method 1: global Otsu threshold on R (picks the cut that best splits the histogram in two)."""
    if R.max() - R.min() < 1e-6:
        return np.zeros_like(R, bool)
    return R > threshold_otsu(R)


def relative_k(R, k=3.0):
    """Global threshold on relative temperature: hot if more than k robust std above the module's median."""
    return R > k


def adaptive(R, sigma=4.0, c=2.0, k_min=1.5):
    """Classical method 2: local adaptive threshold.
    A pixel is hot if it is more than c above its Gaussian-weighted neighbourhood mean,
    and at least k_min above the module median (stops noise in flat areas)."""
    local = cv2.GaussianBlur(R.astype(np.float32), (0, 0), sigma)
    return (R > local + c) & (R > k_min)


def cold_mask(R, k=2.5):
    """Regions much cooler than normal (useful for Shadowing / Vegetation / Soiling)."""
    return R < -k
