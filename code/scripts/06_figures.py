"""Step 6: summary figures and one results table (results/summary.md) from the saved JSON files."""
import sys, json
sys.path.insert(0, ".")
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from src.config import RESULTS, FIGURES, CLASSES, CLASS_TO_ID
from src.data import load
from src.preprocess import relative_temperature
from src import segment
from src.features import image_features, NAMES

interp = json.load(open(RESULTS / "interpolation_fidelity.json"))
seg = json.load(open(RESULTS / "segmentation.json"))
rf = json.load(open(RESULTS / "rf.json"))
cnn = json.load(open(RESULTS / "cnn.json"))
BLUE, ORANGE, GREY = "#1F5FD6", "#E8642C", "#9AA0A6"

# 1. Interpolation fidelity
names = list(interp)
fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
for a, m, lab in [(ax[0], "psnr", "PSNR (dB, higher is better)"), (ax[1], "ssim", "SSIM (higher is better)")]:
    a.bar(names, [interp[n][m] for n in names], color=[GREY] * 4 + [ORANGE])
    a.set_ylabel(lab); a.tick_params(axis="x", rotation=25)
    lo = min(interp[n][m] for n in names); a.set_ylim(lo * 0.97, max(interp[n][m] for n in names) * 1.01)
fig.suptitle("Shrink x2 then upscale back: how close to the original?")
plt.tight_layout(); plt.savefig(FIGURES / "interpolation_fidelity.png", dpi=150)

# 2. Segmentation comparison
meths = ["otsu", "relative_k", "adaptive", "unet"]
labels_m = ["Otsu", "Global R>k", "Adaptive (local)", "Tiny U-Net"]
fig, ax = plt.subplots(1, 3, figsize=(12, 3.6))
for a, m in zip(ax, ["dice", "iou", "hausdorff"]):
    a.bar(labels_m, [seg[x][m] for x in meths], yerr=[seg[x].get(m + "_std", 0) for x in meths], color=[GREY, GREY, BLUE, ORANGE])
    a.set_title(m.capitalize() + (" (px, lower is better)" if m == "hausdorff" else " (higher is better)")); a.tick_params(axis="x", rotation=20)
plt.tight_layout(); plt.savefig(FIGURES / "segmentation_scores.png", dpi=150)

# 3. Per-class F1: RF vs CNN vs CNN+mask
x = np.arange(12); wdt = 0.27
plt.figure(figsize=(12, 4.2))
plt.bar(x - wdt, rf["rf_adaptive"]["per_class_f1"], wdt, label=f"RF on hotspot features (macro-F1 {rf['rf_adaptive']['macro_f1']:.2f})", color=BLUE)
plt.bar(x, cnn["image"]["per_class_f1"], wdt, label=f"CNN, image only ({cnn['image']['macro_f1']:.2f})", color=GREY)
plt.bar(x + wdt, cnn["image+mask"]["per_class_f1"], wdt, label=f"CNN, image + hotspot mask ({cnn['image+mask']['macro_f1']:.2f})", color=ORANGE)
plt.xticks(x, CLASSES, rotation=35, ha="right"); plt.ylabel("F1 on test"); plt.legend(fontsize=9); plt.ylim(0, 1)
plt.title("Per-class F1 (mean of 3 seeds)"); plt.tight_layout(); plt.savefig(FIGURES / "per_class_f1.png", dpi=150)

# 4. Real examples: image, relative temperature, adaptive mask, U-Net mask, with the readable features
imgs, labels, parts = load()
um = np.load(RESULTS / "unet_masks_real.npz")["masks"]
AD = seg["tuned"]["adaptive"]
show = ["Hot-Spot", "Hot-Spot-Multi", "Cell", "Diode", "Offline-Module", "Shadowing"]
fig, ax = plt.subplots(len(show), 4, figsize=(8.6, len(show) * 2.2))
te = parts["test"]
for r, c in enumerate(show):
    i = [j for j in te if labels[j] == CLASS_TO_ID[c]][1]
    R = relative_temperature(imgs[i]); m = segment.clean(segment.adaptive(R, **AD), 2)
    f = dict(zip(NAMES, image_features(imgs[i], ad=AD)))
    for k, (im, cm) in enumerate([(imgs[i], "inferno"), (R, "magma"), (m, "gray"), (um[i], "gray")]):
        ax[r, k].imshow(im, cmap=cm, interpolation="nearest"); ax[r, k].axis("off")
    if r > 0: ax[r, 0].set_title(c, fontsize=9, loc="left")
    ax[r, 3].text(28, 20, f"blobs {int(f['n_hot_blobs'])}\narea {f['hot_area_frac']*100:.0f}%\nlargest {int(f['largest_area'])} px\nmax R {f['max_R']:.1f}", fontsize=8, va="center")
for k, t in enumerate(["image", "relative temp. R", "adaptive mask", "U-Net mask"]):
    ax[0, k].set_title((show[0] + ": " if k == 0 else "") + t, fontsize=9)
plt.tight_layout(); plt.savefig(FIGURES / "real_examples.png", dpi=150)

# 5. Markdown summary
L = ["# Results summary (test set; mean ± std over 3 seeds where learned)\n",
     "## Interpolation fidelity (shrink x2, upscale back)\n", "| Method | PSNR (dB) | SSIM |", "|---|---|---|"]
L += [f"| {n} | {interp[n]['psnr']:.2f} | {interp[n]['ssim']:.4f} |" for n in names]
L += ["\n## Segmentation on the synthetic-hotspot benchmark (1,500 test images)\n", "| Method | Dice | IoU | Hausdorff (px) | Area error (px) | Centroid error (px) | Missed hotspots |", "|---|---|---|---|---|---|---|"]
for x_, n in zip(meths, labels_m):
    s, sl = seg[x_], seg["size_location"][x_]
    sd = lambda m: f" ± {s[m + '_std']:.3f}" if m + "_std" in s else ""
    L.append(f"| {n} | {s['dice']:.3f}{sd('dice')} | {s['iou']:.3f}{sd('iou')} | {s['hausdorff']:.2f} | {sl['area_abs_err_px']:.1f} | {sl['centroid_err_px']:.1f} | {sl['missed_share']*100:.1f}% |")
L += ["\n## Interpolation effect on segmentation (segment at x4, mask brought back to 40x24)\n", "| Upscaling | Dice, global R>k | Dice, adaptive |", "|---|---|---|"]
L += [f"| {n} | {v['relative_k']['dice']:.3f} | {v['adaptive']['dice']:.3f} |" for n, v in seg["interpolation_effect"].items()]
L += ["\n## Segmentation ablation (adaptive method)\n", "| Variant | Dice | IoU | Hausdorff |", "|---|---|---|---|"]
L += [f"| {n} | {v['dice']:.3f} | {v['iou']:.3f} | {v['hausdorff']:.2f} |" for n, v in seg["ablation"].items()]
L += ["\n## Classification on real images (12 classes, 3,000 test images)\n", "| Model | Accuracy | Macro-F1 |", "|---|---|---|",
      f"| Random Forest on 23 hotspot features | {rf['rf_adaptive']['accuracy']:.3f} ± {rf['rf_adaptive']['accuracy_std']:.3f} | {rf['rf_adaptive']['macro_f1']:.3f} ± {rf['rf_adaptive']['macro_f1_std']:.3f} |",
      f"| Decision tree, depth 4 (printable rules) | {rf['tree_depth4']['accuracy']:.3f} | {rf['tree_depth4']['macro_f1']:.3f} |"]
L += [f"| Small CNN, {n} | {v['accuracy']:.3f} ± {v['accuracy_std']:.3f} | {v['macro_f1']:.3f} ± {v['macro_f1_std']:.3f} |" for n, v in cnn.items()]
L += ["\n## Per-class F1\n", "| Class | RF features | CNN image | CNN image+mask |", "|---|---|---|---|"]
L += [f"| {c} | {rf['rf_adaptive']['per_class_f1'][i]:.2f} | {cnn['image']['per_class_f1'][i]:.2f} | {cnn['image+mask']['per_class_f1'][i]:.2f} |" for i, c in enumerate(CLASSES)]
L += ["\n## Feature-pipeline ablation (Random Forest)\n", "| Variant | Accuracy | Macro-F1 |", "|---|---|---|"]
L += [f"| {n} | {v['accuracy']:.3f} | {v['macro_f1']:.3f} |" for n, v in rf["ablation"].items()]
L += ["\n## Most important features (permutation importance, drop in macro-F1)\n"] + [f"- {k}: {v:.3f}" for k, v in list(rf["importance"].items())[:8]]
open(RESULTS / "summary.md", "w").write("\n".join(L) + "\n")
print("\n".join(L))
