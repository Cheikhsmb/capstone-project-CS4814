# Hotspot segmentation vs direct classification on tiny thermal images of solar modules

DAUST · Digital Image Processing & Computer Vision · Final project (Dr Guindo) · Cheikh Ahmadou Bamba SAMB

Repository: https://github.com/Cheikhsmb/capstone-project-CS4814

**Research question.** On 24×40-pixel thermal images of solar modules, does explicit hotspot segmentation
(where the hot region is and how big it is) give a more reliable and explainable fault diagnosis than a direct classifier?

**Short answer from our results.** The direct CNN classifier is clearly more reliable (macro-F1 0.62 vs 0.38 for a
Random Forest on hotspot features), and adding the hotspot mask as an extra CNN input does not help (0.61).
Segmentation itself works well when the hotspot is small and sharp (U-Net Dice 0.93 on a synthetic benchmark), and its
features are readable, but most real fault classes are large, low-contrast patterns that a "find the hot blob" pipeline
misses. Upscaling (any interpolation, or a learned super-resolution) does not change segmentation quality.
Full numbers: [`results/summary.md`](results/summary.md).

## Pipeline

| Step | Script | What it does |
|---|---|---|
| 1 | `scripts/01_prepare.py` | Caches the 20,000 images, makes the fixed stratified 70/15/15 split (`splits/split.csv`), class grid figure |
| 2 | `scripts/02_interpolation.py` | Interpolation / super-resolution study: nearest, bilinear, bicubic, Lanczos, learned ESPCN (PSNR, SSIM) |
| 3 | `scripts/03_segmentation.py` | Synthetic-hotspot benchmark; Otsu, local adaptive threshold, global R>k, tiny U-Net; Dice/IoU/Hausdorff; size & location error; interpolation effect; ablation |
| 4 | `scripts/04_features_rf.py` | 23 connected-component features on the real images; Random Forest; depth-4 tree rules; ablations; permutation importance |
| 5 | `scripts/05_cnn.py` | Small CNN on the image only vs image + U-Net hotspot mask, 3 seeds each |
| 6 | `scripts/06_figures.py` | Summary figures and `results/summary.md` |
| 7 | `scripts/07_slide_figures.py` | Wide figures used in the slides |
| 8 | `scripts/08_pptx_figures.py` | Large-label figures used in the PowerPoint |
| demo | `scripts/demo.py` | Diagnoses a few test modules, prints readable features and both models' predictions, saves `figures/demo.png` |

Source code is in `src/`: `preprocess.py` (relative temperature, interpolation), `segment.py`, `synthetic.py`,
`features.py`, `models.py` (CNN, U-Net), `metrics.py` (Dice, IoU, Hausdorff, F1).

## Run it

```bash
pip install -r requirements.txt
# get the data (MIT licence) and unzip it into data/
git clone https://github.com/RaptorMaps/InfraredSolarModules.git
unzip InfraredSolarModules/2020-02-14_InfraredSolarModules.zip -d data/
bash run_all.sh          # about 1 hour on a 2-core CPU, no GPU needed
python scripts/demo.py --n 4   # the demo shown in the presentation
```

Expected layout: `data/InfraredSolarModules/images/*.jpg` and `data/InfraredSolarModules/module_metadata.json`.

## Reproducibility

- Fixed split published in `splits/split.csv` (seed 0, stratified by class). Thresholds and model selection use validation only.
- Every learned model is run with seeds 0, 1 and 2; tables report mean ± std.
- The synthetic benchmark is generated with fixed seeds (10/11/12 for train/val/test) and the test set is saved in `results/synthetic_test.npz`.
- Trained weights: `results/unet_seed0.pt`, `results/espcn_seed0.pt`, `results/cnn_image_seed0.pt`.
- Per-seed CNN results and predictions: `results/cnn_runs/`.

## Dataset card: synthetic-hotspot benchmark

InfraredSolarModules has image-level labels only, so segmentation cannot be scored on real anomalies. We add 0–3 Gaussian
hot blobs (σ 0.7–2.6 px, +20 to +80 grey levels; 15% of images get none) to real No-Anomaly modules from each split,
re-stretch to 0–255 like the camera export, and define the true mask as pixels where a blob's heat is at least half its
peak. Test set: 1,500 images, 2.1% hot pixels. Limitation: real faults (diode strips, whole-module heating, shading) are
larger and lower-contrast than these blobs, so segmentation scores here are an upper bound for small, sharp hotspots.

## Data

InfraredSolarModules, Raptor Maps (MIT licence): https://github.com/RaptorMaps/InfraredSolarModules
