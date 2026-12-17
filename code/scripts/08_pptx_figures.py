"""Large-label figures sized for the PowerPoint deck (readable from the back of a room)."""
import sys, json
sys.path.insert(0, ".")
import numpy as np, matplotlib, torch, cv2
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix
from src.config import RESULTS, FIGURES, CLASSES, CLASS_TO_ID
from src.data import load
from src.preprocess import relative_temperature, upscale, INTERP
from src import segment
from src.models import TinyUNet, to_input

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 16})
imgs, labels, parts = load()
AD = json.load(open(RESULTS / "segmentation.json"))["tuned"]["adaptive"]
SHORT = {"No-Anomaly": "No anomaly", "Hot-Spot-Multi": "Hot-Spot\nMulti", "Offline-Module": "Offline", "Diode-Multi": "Diode\nMulti", "Cell-Multi": "Cell\nMulti"}

# 1. Dataset band: 2 samples x 12 classes, big labels
rng = np.random.default_rng(1)
fig, ax = plt.subplots(2, 12, figsize=(19, 5.4))
for c, name in enumerate(CLASSES):
    for r, i in enumerate(rng.choice(np.where(labels == c)[0], 2, replace=False)):
        ax[r, c].imshow(imgs[i], cmap="inferno", interpolation="nearest"); ax[r, c].axis("off")
    ax[0, c].set_title(SHORT.get(name, name), fontsize=17, pad=8)
plt.subplots_adjust(0.005, 0.005, 0.995, 0.84, 0.08, 0.06); plt.savefig(FIGURES / "pptx_dataset.png", dpi=150, facecolor="white")

# 2. Interpolation: one Hot-Spot image, original + 4 methods
i = [j for j in parts["test"] if labels[j] == CLASS_TO_ID["Hot-Spot"]][3]
fig, ax = plt.subplots(1, 5, figsize=(13, 5.6))
ax[0].imshow(imgs[i], cmap="inferno", interpolation="nearest"); ax[0].set_title("Original\n40 × 24", fontsize=19)
for a, name in zip(ax[1:], INTERP):
    a.imshow(upscale(imgs[i], name, 4), cmap="inferno", interpolation="nearest"); a.set_title(name.capitalize() + "\n× 4", fontsize=19)
for a in ax: a.axis("off")
plt.subplots_adjust(0.01, 0.01, 0.99, 0.84, 0.08, 0); plt.savefig(FIGURES / "pptx_interp.png", dpi=150, facecolor="white")

# 3. Segmentation: rows = examples, columns = image / truth / methods
z = np.load(RESULTS / "synthetic_test.npz"); X, G = z["imgs"], z["masks"]
net = TinyUNet(); net.load_state_dict(torch.load(RESULTS / "unet_seed0.pt")); net.eval()
pick = [k for k in range(len(X)) if G[k].sum() > 3][:3]
cols = ["Image", "True mask", "Otsu", "Adaptive", "U-Net"]
fig, ax = plt.subplots(3, 5, figsize=(11, 10.5))
for r, k in enumerate(pick):
    R = relative_temperature(X[k])
    with torch.no_grad():
        u = (torch.sigmoid(net(torch.tensor(to_input(R)[None, None], dtype=torch.float32))) > 0.5).numpy()[0, 0]
    for c, im in enumerate([X[k], G[k], segment.clean(segment.otsu(R)), segment.clean(segment.adaptive(R, **AD)), u]):
        ax[r, c].imshow(im, cmap="inferno" if c == 0 else "gray", interpolation="nearest"); ax[r, c].set_xticks([]); ax[r, c].set_yticks([])
        if r == 0: ax[r, c].set_title(cols[c], fontsize=22, pad=10)
plt.subplots_adjust(0.01, 0.01, 0.99, 0.93, 0.08, 0.06); plt.savefig(FIGURES / "pptx_segmentation.png", dpi=150, facecolor="white")

# 4. Real examples: 6 classes x (image, R, mask)
show = ["Cell", "Cracking", "Hot-Spot", "Diode", "Offline-Module", "Shadowing"]
fig, ax = plt.subplots(3, 6, figsize=(13, 8.4))
for c, name in enumerate(show):
    k = [j for j in parts["test"] if labels[j] == CLASS_TO_ID[name]][1]
    R = relative_temperature(imgs[k]); m = segment.clean(segment.adaptive(R, **AD))
    for r, (im, cm) in enumerate([(imgs[k], "inferno"), (R, "magma"), (m, "gray")]):
        ax[r, c].imshow(im, cmap=cm, interpolation="nearest"); ax[r, c].set_xticks([]); ax[r, c].set_yticks([])
    ax[0, c].set_title(SHORT.get(name, name), fontsize=21, pad=10)
for r, t in enumerate(["Image", "Relative R", "Hot mask"]): ax[r, 0].set_ylabel(t, fontsize=21)
plt.subplots_adjust(0.06, 0.01, 0.995, 0.92, 0.1, 0.06); plt.savefig(FIGURES / "pptx_real.png", dpi=150, facecolor="white")

# 5. Confusion matrix, Random Forest seed 0, large labels, cells >= 0.10 annotated
from sklearn.ensemble import RandomForestClassifier
F = np.load(RESULTS / "features_adaptive.npz")["F"]; tr, te = parts["train"], parts["test"]
rf = RandomForestClassifier(400, class_weight="balanced_subsample", min_samples_leaf=2, n_jobs=2, random_state=0).fit(F[tr], labels[tr])
cm = confusion_matrix(labels[te], rf.predict(F[te]), labels=range(12), normalize="true")
names = [SHORT.get(c, c).replace("\n", " ") for c in CLASSES]
fig = plt.figure(figsize=(10, 9)); plt.imshow(cm, cmap="Blues", vmin=0, vmax=1)
plt.xticks(range(12), names, rotation=55, ha="right", fontsize=15); plt.yticks(range(12), names, fontsize=15)
for a in range(12):
    for b in range(12):
        if cm[a, b] >= 0.10: plt.text(b, a, f"{cm[a,b]:.2f}"[1:], ha="center", va="center", fontsize=13, color="white" if cm[a, b] > 0.5 else "black")
plt.xlabel("Predicted", fontsize=18); plt.ylabel("True", fontsize=18)
plt.tight_layout(); plt.savefig(FIGURES / "pptx_confusion.png", dpi=150, facecolor="white")
print("ok")
