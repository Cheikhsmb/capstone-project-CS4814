# Results summary (test set; mean ± std over 3 seeds where learned)

## Interpolation fidelity (shrink x2, upscale back)

| Method | PSNR (dB) | SSIM |
|---|---|---|
| nearest | 36.48 | 0.9647 |
| bilinear | 38.98 | 0.9801 |
| bicubic | 41.04 | 0.9851 |
| lanczos | 41.26 | 0.9855 |
| espcn (learned SR) | 42.11 | 0.9864 |

## Segmentation on the synthetic-hotspot benchmark (1,500 test images)

| Method | Dice | IoU | Hausdorff (px) | Area error (px) | Centroid error (px) | Missed hotspots |
|---|---|---|---|---|---|---|
| Otsu | 0.097 | 0.061 | 24.73 | 593.5 | 10.2 | 0.0% |
| Global R>k | 0.647 | 0.536 | 8.73 | 11.4 | 4.9 | 8.3% |
| Adaptive (local) | 0.699 | 0.589 | 7.34 | 6.6 | 4.7 | 4.7% |
| Tiny U-Net | 0.927 ± 0.001 | 0.878 ± 0.002 | 1.59 | 1.7 | 1.6 | 0.1% |

## Interpolation effect on segmentation (segment at x4, mask brought back to 40x24)

| Upscaling | Dice, global R>k | Dice, adaptive |
|---|---|---|
| nearest | 0.647 | 0.697 |
| bilinear | 0.635 | 0.692 |
| bicubic | 0.647 | 0.703 |
| lanczos | 0.647 | 0.702 |
| native (no upscaling) | 0.647 | 0.699 |

## Segmentation ablation (adaptive method)

| Variant | Dice | IoU | Hausdorff |
|---|---|---|---|
| full pipeline | 0.699 | 0.589 | 7.34 |
| mean/std instead of median/MAD | 0.703 | 0.603 | 7.73 |
| no clean-up (keep 1-pixel blobs) | 0.691 | 0.579 | 7.54 |
| stronger clean-up (min 4 px) | 0.693 | 0.585 | 8.00 |

## Classification on real images (12 classes, 3,000 test images)

| Model | Accuracy | Macro-F1 |
|---|---|---|
| Random Forest on 23 hotspot features | 0.655 ± 0.002 | 0.380 ± 0.006 |
| Decision tree, depth 4 (printable rules) | 0.314 | 0.219 |
| Small CNN, image+mask | 0.763 ± 0.005 | 0.608 ± 0.008 |
| Small CNN, image | 0.772 ± 0.006 | 0.623 ± 0.005 |

## Per-class F1

| Class | RF features | CNN image | CNN image+mask |
|---|---|---|---|
| No-Anomaly | 0.83 | 0.91 | 0.90 |
| Cell | 0.53 | 0.63 | 0.62 |
| Cell-Multi | 0.36 | 0.42 | 0.42 |
| Cracking | 0.60 | 0.70 | 0.69 |
| Diode | 0.56 | 0.93 | 0.92 |
| Diode-Multi | 0.06 | 0.83 | 0.84 |
| Hot-Spot | 0.18 | 0.49 | 0.42 |
| Hot-Spot-Multi | 0.24 | 0.54 | 0.55 |
| Offline-Module | 0.15 | 0.53 | 0.45 |
| Shadowing | 0.37 | 0.62 | 0.62 |
| Soiling | 0.22 | 0.27 | 0.28 |
| Vegetation | 0.46 | 0.61 | 0.59 |

## Feature-pipeline ablation (Random Forest)

| Variant | Accuracy | Macro-F1 |
|---|---|---|
| mask: adaptive | 0.655 | 0.380 |
| mask: relative_k | 0.651 | 0.360 |
| mask: otsu | 0.664 | 0.386 |
| mask: unet | 0.650 | 0.372 |
| mask: adaptive, mean/std | 0.638 | 0.348 |
| mask: adaptive, no clean-up | 0.663 | 0.392 |
| features: size only | 0.159 | 0.171 |
| features: location only | 0.218 | 0.220 |
| features: heat only | 0.582 | 0.282 |
| features: hot features only (no cold) | 0.625 | 0.366 |
| features: without the column thirds | 0.650 | 0.379 |

## Most important features (permutation importance, drop in macro-F1)

- intensity_std: 0.062
- max_R: 0.046
- largest_row: 0.039
- largest_elongation: 0.028
- min_R: 0.028
- hot_bottom_third: 0.016
- largest_mean_R: 0.016
- hot_centre_third: 0.015
