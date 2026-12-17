# Hotspot Segmentation in Thermal Images of Solar Panels

**Explicit segmentation vs. direct classification on 40 × 24-pixel infrared images**

Cheikh Ahmadou Bamba SAMB · DAUST · Digital Image Processing and Computer Vision, final project (Dr Guindo)

<img src="code/figures/real_examples.png" width="520" alt="Real test modules: image, relative temperature and hot mask">

## The question

A solar panel is a chain of cells. When one cell is cracked, dirty or shaded, it can’t carry the chain’s current and turns that energy into heat: a **hotspot**. A drone’s infrared camera sees it as a bright patch.

This project asks: **on such tiny thermal images, does finding the hotspot first (where it is and how big) give a more reliable and explainable fault diagnosis than a classifier that reads the whole image?**

## What we found

| | Result (test set, mean of 3 seeds) |
|---|---|
| Upscaling | Learned super-resolution reconstructs best (42.1 dB PSNR vs 36.5 dB for nearest), but segmentation does not improve (Dice changes by < 0.01) |
| Segmentation (synthetic hotspots) | Otsu 0.10 · local adaptive 0.70 · **tiny U-Net 0.93** Dice |
| Diagnosis (real images, macro-F1) | **Small CNN 0.62** · CNN + hotspot mask 0.61 · Random Forest on hotspot features 0.38 |

**In short:** the direct CNN is more reliable. Segmentation locates spot-like hotspots precisely, but most fault classes in this dataset are large, low-contrast patterns (diode strips, a fully heated module, shading) that a “find the hot spot” pipeline misses.

All numbers: [`code/results/summary.md`](code/results/summary.md).

## Data

[InfraredSolarModules](https://github.com/RaptorMaps/InfraredSolarModules) by Raptor Maps (MIT licence): 20,000 single-channel images, 12 classes (11 faults + No-Anomaly). The images are **not** included in this repo; see *Run it* below.

The dataset has no pixel masks, so segmentation is measured on a **synthetic-hotspot benchmark**: Gaussian hot blobs are added to real No-Anomaly modules, so the true mask is known exactly. These blobs are smaller and sharper than many real faults, so read those scores as a best case for spot-like hotspots.

## How it works

1. **Relative temperature:** each image becomes R = (I − median) / (1.4826 · MAD), how far each pixel is above the module’s normal.
2. **Upscaling study:** nearest, bilinear, bicubic, Lanczos and a learned ESPCN.
3. **Find the hotspot:** Otsu, a local adaptive threshold, or a small U-Net.
4. **Measure it:** connected components become 23 readable features (count, size, position, shape, heat).
5. **Name the fault:** a Random Forest on those features vs. a small CNN on the image (with or without the mask).

## Repository layout

```
Report_Solar_Hotspot.pdf          the report (IEEE format)
Solar_Hotspot_Presentation.pptx   the slides
code/                             everything below lives here
src/          core code: preprocessing, segmentation, features, models, metrics
scripts/      one script per experiment (run in order) + demo.py
splits/       split.csv, the fixed 70/15/15 stratified split
results/      tables (summary.md, *.json), trained weights, per-seed CNN runs
figures/      result figures
run_all.sh    runs every experiment end to end
```

| Script | What it does |
|---|---|
| `01_prepare.py` | Caches the images, makes the fixed split |
| `02_interpolation.py` | Upscaling study (PSNR, SSIM) |
| `03_segmentation.py` | Synthetic benchmark: Otsu, adaptive, U-Net; Dice, IoU, Hausdorff; ablation |
| `04_features_rf.py` | Hotspot features and Random Forest on real images; feature importance |
| `05_cnn.py` | Small CNN, image only vs. image + mask, 3 seeds |
| `06_figures.py` | Summary figures and `results/summary.md` |
| `demo.py` | Diagnoses a few test modules and explains each one |

`07_slide_figures.py` and `08_pptx_figures.py` only redraw figures for the slides; their output isn’t committed.

## Run it

Python 3.10+ on CPU; no GPU needed.

```bash
cd code
pip install -r requirements.txt

# get the dataset and unzip it into data/
git clone https://github.com/RaptorMaps/InfraredSolarModules.git
unzip InfraredSolarModules/2020-02-14_InfraredSolarModules.zip -d data/

bash run_all.sh                 # every experiment, about 1 hour on a 2-core CPU
python scripts/demo.py --n 4    # quick demo, a few seconds
```

Expected layout: `data/InfraredSolarModules/images/*.jpg` and `data/InfraredSolarModules/module_metadata.json`.

The demo prints, for each module, its hot blobs (size, position, heat) and what the Random Forest and the CNN predict, and saves `figures/demo.png`.

## Reproducibility

- Fixed split in `splits/split.csv` (seed 0); thresholds and model choices use the validation set only.
- Every learned model runs with seeds 0, 1 and 2; tables report mean ± std.
- Synthetic benchmark seeds: 10 / 11 / 12 (train / val / test); the test set is saved in `results/synthetic_test.npz`.
- Trained weights: `results/unet_seed0.pt`, `results/espcn_seed0.pt`, `results/cnn_image_seed0.pt`.

## Limitations

- Segmentation is scored on synthetic blobs, not hand-labelled real masks.
- Images are stretched one by one, so there is no absolute temperature.
- Three classes have only 26–37 test images, so their scores are noisy.
- All results come from one dataset.
