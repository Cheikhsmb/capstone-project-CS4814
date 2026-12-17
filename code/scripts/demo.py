"""Demo: diagnose a few test modules and explain each one.

For each module: show the image, relative temperature and hot mask; print the readable features;
print the Random Forest's and the CNN's diagnosis next to the true label. Saves figures/demo.png.
Usage: python scripts/demo.py [--n 4] [--classes Cell Cracking Diode No-Anomaly] [--seed 3]
"""
import sys, json, argparse
sys.path.insert(0, ".")
import numpy as np, torch, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from src.config import RESULTS, FIGURES, CLASSES, CLASS_TO_ID
from src.data import load
from src.preprocess import relative_temperature
from src import segment
from src.features import image_features, NAMES
from src.models import SmallCNN, to_input

ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=4)
ap.add_argument("--classes", nargs="*", default=["Cell", "Cracking", "Diode", "No-Anomaly"])
ap.add_argument("--seed", type=int, default=3)
a = ap.parse_args()

imgs, labels, parts = load()
AD = json.load(open(RESULTS / "segmentation.json"))["tuned"]["adaptive"]
F = np.load(RESULTS / "features_adaptive.npz")["F"]
rf = RandomForestClassifier(400, class_weight="balanced_subsample", min_samples_leaf=2, n_jobs=2, random_state=0)
rf.fit(F[parts["train"]], labels[parts["train"]])
cnn = SmallCNN(); cnn.load_state_dict(torch.load(RESULTS / "cnn_image_seed0.pt")); cnn.eval()

rng = np.random.default_rng(a.seed)
picks = [rng.choice([j for j in parts["test"] if labels[j] == CLASS_TO_ID[c]]) for c in a.classes][:a.n]
fig, ax = plt.subplots(len(picks), 3, figsize=(7.5, 3.2 * len(picks)))
ax = np.atleast_2d(ax)
for r, i in enumerate(picks):
    R = relative_temperature(imgs[i]); m = segment.clean(segment.adaptive(R, **AD))
    f = dict(zip(NAMES, image_features(imgs[i], ad=AD)))
    p_rf = CLASSES[rf.predict(F[i:i + 1])[0]]
    with torch.no_grad():
        p_cnn = CLASSES[cnn(torch.tensor(to_input(R)[None, None], dtype=torch.float32)).argmax(1).item()]
    print(f"\nModule {i}  true: {CLASSES[labels[i]]}")
    print(f"  hot blobs: {int(f['n_hot_blobs'])}, hot area: {f['hot_area_frac']*100:.1f}% of module, largest blob: {int(f['largest_area'])} px")
    if f["n_hot_blobs"]:
        print(f"  largest blob centre: {f['largest_row']*100:.0f}% down, {f['largest_col']*100:.0f}% across; max R inside: {f['largest_max_R']:.1f}")
    print(f"  Random Forest says: {p_rf}   |   CNN says: {p_cnn}")
    for k, (im, cm, t) in enumerate([(imgs[i], "inferno", f"true: {CLASSES[labels[i]]}"), (R, "magma", "relative temp. R"),
                                     (m, "gray", f"RF: {p_rf}\nCNN: {p_cnn}")]):
        ax[r, k].imshow(im, cmap=cm, interpolation="nearest"); ax[r, k].set_title(t, fontsize=10); ax[r, k].axis("off")
plt.tight_layout(); plt.savefig(FIGURES / "demo.png", dpi=140)
print("\nSaved figures/demo.png")
