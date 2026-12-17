"""Step 4: explainable classification on the REAL images.

Each image -> hotspot mask -> connected components -> 20 readable features -> Random Forest.
Also a depth-4 decision tree whose rules can be printed, and ablations of the feature pipeline.
"""
import sys, json, time
sys.path.insert(0, ".")
import numpy as np, torch, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier, export_text
from sklearn.inspection import permutation_importance
from sklearn.metrics import confusion_matrix, f1_score
from src.config import RESULTS, FIGURES, SEEDS, CLASSES
from src.data import load
from src.features import feature_matrix, NAMES
from src.metrics import cls_scores
from src.models import TinyUNet, to_input
from src.preprocess import relative_temperature

imgs, labels, parts = load()
seg = json.load(open(RESULTS / "segmentation.json"))
AD = seg["tuned"]["adaptive"]; K = seg["tuned"]["relative_k"]

# U-Net (trained only on synthetic hotspots) applied to every real image
net = TinyUNet(); net.load_state_dict(torch.load(RESULTS / "unet_seed0.pt")); net.eval()
with torch.no_grad():
    X = torch.tensor(np.stack([to_input(relative_temperature(i)) for i in imgs])[:, None], dtype=torch.float32)
    unet_masks = np.concatenate([(torch.sigmoid(net(X[b:b + 2000])) > 0.5).numpy()[:, 0] for b in range(0, len(X), 2000)])
np.savez_compressed(RESULTS / "unet_masks_real.npz", masks=unet_masks)


def rf_eval(F, cols=None, seeds=SEEDS, keep=False):
    cols = list(range(F.shape[1])) if cols is None else cols
    tr, te = parts["train"], parts["test"]
    runs, models = [], []
    for s in seeds:
        rf = RandomForestClassifier(400, class_weight="balanced_subsample", min_samples_leaf=2, n_jobs=2, random_state=s)
        rf.fit(F[tr][:, cols], labels[tr]); yhat = rf.predict(F[te][:, cols])
        runs.append(cls_scores(labels[te], yhat)); models.append((rf, yhat))
    out = {"accuracy": float(np.mean([r["accuracy"] for r in runs])), "accuracy_std": float(np.std([r["accuracy"] for r in runs])),
           "macro_f1": float(np.mean([r["macro_f1"] for r in runs])), "macro_f1_std": float(np.std([r["macro_f1"] for r in runs])),
           "per_class_f1": np.mean([r["per_class_f1"] for r in runs], 0).tolist()}
    return (out, models) if keep else out


t0 = time.time()
CACHE_F = RESULTS / "features_all.npz"  # cached so a rerun skips extraction
feats = dict(np.load(CACHE_F)) if CACHE_F.exists() else {"adaptive": feature_matrix(imgs, method="adaptive", ad=AD),
         "relative_k": feature_matrix(imgs, method="relative_k", k=K),
         "otsu": feature_matrix(imgs, method="otsu"),
         "unet": feature_matrix(imgs, masks=unet_masks),
         "adaptive, mean/std": feature_matrix(imgs, method="adaptive", ad=AD, robust=False),
         "adaptive, no clean-up": feature_matrix(imgs, method="adaptive", ad=AD, min_size=1)}
np.savez_compressed(CACHE_F, **feats)
np.savez_compressed(RESULTS / "features_adaptive.npz", F=feats["adaptive"], names=NAMES)
print(f"features in {time.time()-t0:.0f}s")

res = {}
res["rf_adaptive"], models = rf_eval(feats["adaptive"], keep=True)
print("RF adaptive", {k: v for k, v in res["rf_adaptive"].items() if k != "per_class_f1"})
ab = {}
for k, F in feats.items():
    ab["mask: " + k] = res["rf_adaptive"] if k == "adaptive" else rf_eval(F)
ix = lambda *n: [NAMES.index(x) for x in n]
groups = {"size only": ix("n_hot_blobs", "hot_area_frac", "largest_area", "largest_height", "largest_width"),
          "location only": ix("largest_row", "largest_col", "hot_top_third", "hot_mid_third", "hot_bottom_third", "hot_left_third", "hot_centre_third", "hot_right_third"),
          "heat only": ix("largest_max_R", "largest_mean_R", "max_R", "min_R", "R_spread", "intensity_std"),
          "hot features only (no cold)": [i for i, n in enumerate(NAMES) if "cold" not in n and n != "min_R"],
          "without the column thirds": [i for i, n in enumerate(NAMES) if n not in ("hot_left_third", "hot_centre_third", "hot_right_third")]}
for g, cols in groups.items():
    ab["features: " + g] = rf_eval(feats["adaptive"], cols)
res["ablation"] = {k: {m: v[m] for m in ["accuracy", "macro_f1", "macro_f1_std"]} for k, v in ab.items()}
for k, v in res["ablation"].items(): print(f"{k:40s} acc {v['accuracy']:.3f}  macroF1 {v['macro_f1']:.3f}")

# Interpretable tree (depth 4) and its rules
tr, te = parts["train"], parts["test"]
tree = DecisionTreeClassifier(max_depth=4, class_weight="balanced", random_state=0).fit(feats["adaptive"][tr], labels[tr])
res["tree_depth4"] = cls_scores(labels[te], tree.predict(feats["adaptive"][te]))
open(RESULTS / "tree_rules.txt", "w").write(export_text(tree, feature_names=NAMES, class_names=CLASSES, decimals=2))
print("tree depth 4", res["tree_depth4"]["macro_f1"])

# Permutation importance of the seed-0 forest on the test set
rf0 = models[0][0]
pi = permutation_importance(rf0, feats["adaptive"][te], labels[te], scoring="f1_macro", n_repeats=2, random_state=0, n_jobs=1)
res["importance"] = dict(sorted(zip(NAMES, pi.importances_mean.round(4).tolist()), key=lambda x: -x[1]))
json.dump(res, open(RESULTS / "rf.json", "w"), indent=2)

# Figures: importance and confusion matrix
imp = list(res["importance"].items())[:12][::-1]
plt.figure(figsize=(7, 5)); plt.barh([a for a, _ in imp], [b for _, b in imp], color="#1F5FD6")
plt.xlabel("drop in macro-F1 when the feature is shuffled"); plt.title("What the Random Forest relies on")
plt.tight_layout(); plt.savefig(FIGURES / "rf_feature_importance.png", dpi=150)
cm = confusion_matrix(labels[te], models[0][1], labels=range(12), normalize="true")
plt.figure(figsize=(8, 7)); plt.imshow(cm, cmap="Blues", vmin=0, vmax=1)
plt.xticks(range(12), CLASSES, rotation=60, ha="right", fontsize=8); plt.yticks(range(12), CLASSES, fontsize=8)
for i in range(12):
    for j in range(12):
        if cm[i, j] >= 0.05: plt.text(j, i, f"{cm[i,j]:.2f}", ha="center", va="center", fontsize=7, color="white" if cm[i, j] > 0.5 else "black")
plt.xlabel("predicted"); plt.ylabel("true"); plt.title("Random Forest on hotspot features (test, row-normalised)")
plt.tight_layout(); plt.savefig(FIGURES / "rf_confusion.png", dpi=150)
