#!/usr/bin/env bash
# Reproduces every table and figure. About 45 minutes on a 2-core CPU, no GPU needed.
set -e
python scripts/01_prepare.py        # cache images, fixed split, class grid
python scripts/02_interpolation.py  # PSNR/SSIM of nearest, bilinear, bicubic, Lanczos, ESPCN
python scripts/03_segmentation.py   # synthetic benchmark: Otsu, adaptive, R>k, U-Net; interpolation effect; ablation
python scripts/04_features_rf.py    # hotspot features + Random Forest on real images; ablations; importance
for v in image image+mask; do for s in 0 1 2; do python scripts/05_cnn.py "$v" $s; done; done   # small CNN, 3 seeds each
python scripts/05_cnn.py aggregate
python scripts/06_figures.py        # summary figures + results/summary.md
python scripts/07_slide_figures.py   # wide figures for the slides
