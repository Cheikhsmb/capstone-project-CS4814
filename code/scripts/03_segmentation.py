"""Step 3: segmentation on the synthetic-hotspot benchmark (true masks known).

Methods: Otsu (classical 1), local adaptive threshold (classical 2), global relative threshold R>k
(the simple baseline), and a tiny U-Net (deep). Thresholds are tuned on validation only.
Also: the effect of upscaling (interpolation) on segmentation, and an ablation of each preprocessing step.
"""
import sys, json, time, itertools
sys.path.insert(0, ".")
import numpy as np, torch, torch.nn.functional as F, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from skimage.measure import label, regionprops
from src.config import RESULTS, FIGURES, SEEDS, CLASS_TO_ID
from src.data import load
from src.synthetic import make
from src.preprocess import relative_temperature, upscale, downscale_mask, INTERP
from src import segment
from src.metrics import seg_scores, dice
from src.models import TinyUNet, set_seed, to_input

imgs, labels, parts = load()
normal = {s: parts[s][labels[parts[s]] == CLASS_TO_ID["No-Anomaly"]] for s in parts}
bench = {s: make(imgs[normal[s]], seed={"train": 10, "val": 11, "test": 12}[s]) for s in parts}
np.savez_compressed(RESULTS / "synthetic_test.npz", imgs=bench["test"][0], masks=bench["test"][1])
print({s: len(bench[s][0]) for s in bench}, "test hot-pixel share:", bench["test"][1].mean().round(4))


def run(method, X, robust=True, min_size=2, **p):
    out = []
    for img in X:
        R = relative_temperature(img, robust)
        m = {"otsu": lambda: segment.otsu(R), "relative_k": lambda: segment.relative_k(R, p.get("k", 3)),
             "adaptive": lambda: segment.adaptive(R, p.get("sigma", 4), p.get("c", 2), p.get("k_min", 1.5))}[method]()
        out.append(segment.clean(m, min_size))
    return out


def mean_dice(preds, gts):
    return float(np.mean([dice(p, g) for p, g in zip(preds, gts)]))


# ---- tune on validation ----
Xv, Gv = bench["val"]
best_k = max([1.5, 2, 2.5, 3, 3.5, 4, 5, 6], key=lambda k: mean_dice(run("relative_k", Xv, k=k), Gv))
grid = list(itertools.product([2, 3, 4, 6], [1, 1.5, 2, 3], [1, 1.5, 2, 3]))
best_ad = max(grid, key=lambda g: mean_dice(run("adaptive", Xv, sigma=g[0], c=g[1], k_min=g[2]), Gv))
best_ad = dict(sigma=best_ad[0], c=best_ad[1], k_min=best_ad[2])
print("tuned: k =", best_k, "adaptive =", best_ad)

# ---- classical methods on test ----
Xt, Gt = bench["test"]
res = {"tuned": {"relative_k": best_k, "adaptive": best_ad}}
preds = {"otsu": run("otsu", Xt), "relative_k": run("relative_k", Xt, k=best_k), "adaptive": run("adaptive", Xt, **best_ad)}
for k, v in preds.items():
    res[k] = seg_scores(v, Gt); print(k, res[k])


# ---- tiny U-Net, 3 seeds ----
def tensors(X, G):
    R = np.stack([to_input(relative_temperature(i)) for i in X])[:, None]
    return torch.tensor(R, dtype=torch.float32), torch.tensor(G[:, None], dtype=torch.float32)


Xtr, Gtr = tensors(*bench["train"]); Xva, Gva = tensors(*bench["val"]); Xte, _ = tensors(*bench["test"])
unet_scores, unet_preds = [], None
for seed in SEEDS:
    set_seed(seed); t0 = time.time()
    net = TinyUNet(); opt = torch.optim.Adam(net.parameters(), 2e-3); best = (-1, None)
    for ep in range(15):
        net.train(); perm = torch.randperm(len(Xtr))
        for b in range(0, len(Xtr), 64):
            i = perm[b:b + 64]; x, y = Xtr[i], Gtr[i]
            if torch.rand(1) < 0.5: x, y = x.flip(3), y.flip(3)       # left-right flip
            if torch.rand(1) < 0.5: x, y = x.flip(2), y.flip(2)       # up-down flip
            logit = net(x); p = torch.sigmoid(logit)
            soft_dice = 1 - (2 * (p * y).sum() + 1) / (p.sum() + y.sum() + 1)
            loss = F.binary_cross_entropy_with_logits(logit, y) + soft_dice
            opt.zero_grad(); loss.backward(); opt.step()
        net.eval()
        with torch.no_grad():
            pv = (torch.sigmoid(net(Xva)) > 0.5).numpy()[:, 0]
        d = mean_dice(pv, bench["val"][1])
        if d > best[0]:
            best = (d, {k: v.clone() for k, v in net.state_dict().items()})
    net.load_state_dict(best[1]); net.eval()
    with torch.no_grad():
        pt = (torch.sigmoid(net(Xte)) > 0.5).numpy()[:, 0]
    unet_scores.append(seg_scores(pt, Gt))
    print("unet seed", seed, unet_scores[-1], f"{time.time()-t0:.0f}s")
    if seed == 0:
        unet_preds = pt; torch.save(net.state_dict(), RESULTS / "unet_seed0.pt")
res["unet"] = {m: float(np.mean([s[m] for s in unet_scores])) for m in ["dice", "iou", "hausdorff"]}
res["unet"].update({m + "_std": float(np.std([s[m] for s in unet_scores])) for m in ["dice", "iou", "hausdorff"]})
preds["unet"] = list(unet_preds)


# ---- hotspot size and location error (largest blob) ----
def size_loc(P, G):
    a_err, c_err, missed = [], [], 0
    for p, g in zip(P, G):
        if not g.any():
            continue
        gl = max(regionprops(label(g, connectivity=2)), key=lambda r: r.area)
        if not p.any():
            missed += 1; continue
        pl = max(regionprops(label(p, connectivity=2)), key=lambda r: r.area)
        a_err.append(abs(pl.area - gl.area)); c_err.append(np.hypot(*np.subtract(pl.centroid, gl.centroid)))
    return {"area_abs_err_px": float(np.mean(a_err)), "centroid_err_px": float(np.mean(c_err)),
            "missed_share": missed / sum(g.any() for g in G)}


res["size_location"] = {k: size_loc(v, Gt) for k, v in preds.items()}
print(res["size_location"])

# ---- interpolation effect: segment on x4 upscaled images, bring masks back to 40x24 ----
interp = {}
for name in INTERP:
    row = {}
    for method in ["relative_k", "adaptive"]:
        P = []
        for img in Xt:
            R = relative_temperature(upscale(img, name, 4))
            m = segment.relative_k(R, best_k) if method == "relative_k" else \
                segment.adaptive(R, best_ad["sigma"] * 4, best_ad["c"], best_ad["k_min"])
            P.append(segment.clean(downscale_mask(m, 4), 2))
        row[method] = seg_scores(P, Gt)
    interp[name] = row; print("x4", name, row)
interp["native (no upscaling)"] = {"relative_k": res["relative_k"], "adaptive": res["adaptive"]}
res["interpolation_effect"] = interp

# ---- ablation (adaptive method) ----
abl = {"full pipeline": res["adaptive"],
       "mean/std instead of median/MAD": seg_scores(run("adaptive", Xt, robust=False, **best_ad), Gt),
       "no clean-up (keep 1-pixel blobs)": seg_scores(run("adaptive", Xt, min_size=1, **best_ad), Gt),
       "stronger clean-up (min 4 px)": seg_scores(run("adaptive", Xt, min_size=4, **best_ad), Gt)}
res["ablation"] = abl; print(abl)
json.dump(res, open(RESULTS / "segmentation.json", "w"), indent=2)

# ---- figure: 6 test examples, truth vs each method ----
pick = [i for i in range(len(Xt)) if Gt[i].sum() > 3][:6]
cols = ["image", "true mask", "otsu", "adaptive", "relative_k", "unet"]
fig, ax = plt.subplots(len(pick), 6, figsize=(6 * 1.3, len(pick) * 2.1))
for r, i in enumerate(pick):
    show = [Xt[i], Gt[i], preds["otsu"][i], preds["adaptive"][i], preds["relative_k"][i], preds["unet"][i]]
    for c, im in enumerate(show):
        ax[r, c].imshow(im, cmap="inferno" if c == 0 else "gray", interpolation="nearest"); ax[r, c].axis("off")
        if r == 0: ax[r, c].set_title(cols[c], fontsize=9)
plt.tight_layout(); plt.savefig(FIGURES / "segmentation_examples.png", dpi=150)
