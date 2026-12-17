"""Relative temperature and interpolation (upscaling)."""
import numpy as np
import cv2

INTERP = {"nearest": cv2.INTER_NEAREST, "bilinear": cv2.INTER_LINEAR,
          "bicubic": cv2.INTER_CUBIC, "lanczos": cv2.INTER_LANCZOS4}


def relative_temperature(img, robust=True):
    """How far each pixel is above this module's normal, in robust standard deviations.

    The JPGs are stretched to 0-255 per image, so there is no absolute temperature.
    robust=True : R = (I - median) / (1.4826 * MAD)   -> a hotspot cannot hide itself
    robust=False: R = (I - mean) / std                -> used only in the ablation
    """
    x = img.astype(np.float32)
    if robust:
        med = np.median(x)
        mad = 1.4826 * np.median(np.abs(x - med))
        return (x - med) / max(mad, 1.0)
    return (x - x.mean()) / max(x.std(), 1.0)


def upscale(img, method="bicubic", factor=4):
    """Upscale a 40x24 image by `factor` with one of nearest / bilinear / bicubic / lanczos."""
    h, w = img.shape
    return cv2.resize(img, (w * factor, h * factor), interpolation=INTERP[method])


def downscale_mask(mask, factor):
    """Bring a mask computed on an upscaled image back to 40x24 (a pixel is hot if >50% of its block is)."""
    h, w = mask.shape
    m = cv2.resize(mask.astype(np.float32), (w // factor, h // factor), interpolation=cv2.INTER_AREA)
    return m > 0.5
