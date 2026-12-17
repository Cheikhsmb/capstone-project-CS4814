"""Wide versions of the key figures, for 16:9 slides."""
import sys, json
sys.path.insert(0, ".")
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from src.config import RESULTS, FIGURES, CLASSES, CLASS_TO_ID
from src.data import load
from src.preprocess import relative_temperature
from src import segment

imgs, labels, parts = load()
seg = json.load(open(RESULTS / "segmentation.json"))
AD = seg["tuned"]["adaptive"]
plt.rcParams.update({"font.size": 13})

# Dataset: one column per class, 3 samples each
rng = np.random.default_rng(1)
fig, ax = plt.subplots(3, 12, figsize=(16, 5.6))
for c, name in enumerate(CLASSES):
    pick = rng.choice(np.where(labels == c)[0], 3, replace=False)
    for r, i in enumerate(pick):
        ax[r, c].imshow(imgs[i], cmap="inferno"); ax[r, c].axis("off")
    ax[0, c].set_title(name.replace("-", "-\n", 1) if len(name) > 9 else name, fontsize=12)
plt.tight_layout(); plt.savefig(FIGURES / "slide_dataset.png", dpi=130, transparent=True)

# Segmentation examples: 4 synthetic test images as rows -> columns
z = np.load(RESULTS / "synthetic_test.npz"); X, G = z["imgs"], z["masks"]
import torch
from src.models import TinyUNet, to_input
net = TinyUNet(); net.load_state_dict(torch.load(RESULTS / "unet_seed0.pt")); net.eval()
pick = [i for i in range(len(X)) if G[i].sum() > 3][:5]
rows = ["image", "true mask", "Otsu", "adaptive", "U-Net"]
fig, ax = plt.subplots(5, 5, figsize=(9, 11))
for c, i in enumerate(pick):
    R = relative_temperature(X[i])
    with torch.no_grad():
        u = (torch.sigmoid(net(torch.tensor(to_input(R)[None, None], dtype=torch.float32))) > 0.5).numpy()[0, 0]
    show = [X[i], G[i], segment.clean(segment.otsu(R)), segment.clean(segment.adaptive(R, **AD)), u]
    for r, im in enumerate(show):
        ax[r, c].imshow(im, cmap="inferno" if r == 0 else "gray", interpolation="nearest"); ax[r, c].set_xticks([]); ax[r, c].set_yticks([])
        if c == 0: ax[r, c].set_ylabel(rows[r], fontsize=15)
plt.tight_layout(); plt.savefig(FIGURES / "slide_segmentation.png", dpi=130, transparent=True)

# Real examples: classes as columns, rows = image / R / adaptive mask
um = np.load(RESULTS / "unet_masks_real.npz")["masks"]
show = ["Cell", "Cracking", "Hot-Spot", "Diode", "Offline-Module", "Shadowing"]
fig, ax = plt.subplots(3, 6, figsize=(13, 7.2))
for c, name in enumerate(show):
    i = [j for j in parts["test"] if labels[j] == CLASS_TO_ID[name]][1]
    R = relative_temperature(imgs[i]); m = segment.clean(segment.adaptive(R, **AD))
    for r, (im, cm) in enumerate([(imgs[i], "inferno"), (R, "magma"), (m, "gray")]):
        ax[r, c].imshow(im, cmap=cm, interpolation="nearest"); ax[r, c].set_xticks([]); ax[r, c].set_yticks([])
    ax[0, c].set_title(name, fontsize=15)
for r, t in enumerate(["image", "relative temp. R", "hot mask"]): ax[r, 0].set_ylabel(t, fontsize=15)
plt.tight_layout(); plt.savefig(FIGURES / "slide_real_examples.png", dpi=130, transparent=True)
print("ok")
