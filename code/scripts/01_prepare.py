"""Step 1: cache the images, make the fixed 70/15/15 split, count classes, draw a sample grid."""
import sys, json
sys.path.insert(0, ".")
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from src.config import CLASSES, FIGURES, RESULTS
from src.data import build_cache, make_split
import numpy as np

imgs, labels = build_cache()
ids = np.load("data/cache.npz")["ids"]
df = make_split(labels, ids)
counts = pd.crosstab(pd.Categorical([CLASSES[l] for l in df.label], CLASSES), df.set).rename_axis("class")[["train", "val", "test"]]
counts["total"] = counts.sum(axis=1)
counts.to_csv(RESULTS / "class_counts.csv")
print(counts)

rng = np.random.default_rng(0)
fig, ax = plt.subplots(len(CLASSES), 8, figsize=(8 * 0.9, len(CLASSES) * 1.45))
for r, c in enumerate(CLASSES):
    pick = rng.choice(np.where(labels == r)[0], 8, replace=False)
    for k, i in enumerate(pick):
        ax[r, k].imshow(imgs[i], cmap="inferno"); ax[r, k].axis("off")
    ax[r, 0].text(-4, 20, c, ha="right", va="center", fontsize=9)
plt.subplots_adjust(left=0.2, wspace=0.05, hspace=0.08)
plt.savefig(FIGURES / "class_grid.png", dpi=150, bbox_inches="tight")
