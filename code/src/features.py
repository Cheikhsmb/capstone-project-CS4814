"""Explainable hotspot features from connected components (8-connectivity).

Every feature is something a maintenance technician can read: how big the hot region is,
where it is, how hot, what shape, and how many separate regions there are.
"""
import numpy as np
from skimage.measure import label, regionprops
from .preprocess import relative_temperature
from . import segment

NAMES = ["n_hot_blobs", "hot_area_frac", "largest_area", "largest_row", "largest_col",
         "largest_height", "largest_width", "largest_elongation", "largest_solidity",
         "largest_max_R", "largest_mean_R", "max_R",
         "hot_top_third", "hot_mid_third", "hot_bottom_third",
         "hot_left_third", "hot_centre_third", "hot_right_third",
         "n_cold_blobs", "cold_area_frac", "min_R", "R_spread", "intensity_std"]


def image_features(img, method="adaptive", k=2.0, robust=True, min_size=2, cold_k=2.5, ad=None, unet_mask=None):
    H, W = img.shape
    R = relative_temperature(img, robust=robust)
    if unet_mask is not None:
        hot = unet_mask
    elif method == "otsu":
        hot = segment.otsu(R)
    elif method == "adaptive":
        hot = segment.adaptive(R, **(ad or {}))
    else:
        hot = segment.relative_k(R, k)
    hot = segment.clean(hot, min_size)
    lab = label(hot, connectivity=2)
    props = regionprops(lab, intensity_image=R)
    f = dict.fromkeys(NAMES, 0.0)
    f["n_hot_blobs"] = len(props)
    f["hot_area_frac"] = hot.mean()
    f["max_R"] = float(R.max())
    if props:
        p = max(props, key=lambda r: r.area)
        r0, c0, r1, c1 = p.bbox
        f.update(largest_area=p.area, largest_row=p.centroid[0] / H, largest_col=p.centroid[1] / W,
                 largest_height=(r1 - r0) / H, largest_width=(c1 - c0) / W,
                 largest_elongation=max(r1 - r0, c1 - c0) / max(1, min(r1 - r0, c1 - c0)),
                 largest_solidity=p.solidity, largest_max_R=p.intensity_max, largest_mean_R=p.intensity_mean)
    third = H // 3
    f["hot_top_third"], f["hot_mid_third"], f["hot_bottom_third"] = (
        hot[:third].mean(), hot[third:2 * third].mean(), hot[2 * third:].mean())
    col = W // 3   # bypass-diode substrings run along the long side, so a Diode fault is a vertical third
    f["hot_left_third"], f["hot_centre_third"], f["hot_right_third"] = (
        hot[:, :col].mean(), hot[:, col:2 * col].mean(), hot[:, 2 * col:].mean())
    cold = segment.clean(segment.cold_mask(R, cold_k), min_size)
    f["n_cold_blobs"] = label(cold, connectivity=2).max()
    f["cold_area_frac"] = cold.mean()
    f["min_R"] = float(R.min())
    f["R_spread"] = float(np.percentile(R, 95) - np.percentile(R, 5))
    f["intensity_std"] = float(img.std())
    return np.array([f[n] for n in NAMES], dtype=np.float32)


def feature_matrix(imgs, masks=None, **kw):
    if masks is not None:
        return np.stack([image_features(i, unet_mask=m, **kw) for i, m in zip(imgs, masks)])
    return np.stack([image_features(i, **kw) for i in imgs])
