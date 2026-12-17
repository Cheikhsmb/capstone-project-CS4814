"""Step 5: small CNN classifiers on the real images, 3 seeds each.

  image          : the relative-temperature map only (the "direct classifier")
  image+mask     : the same CNN with the U-Net hotspot mask as a 2nd input channel
  image, bicubic x2 : the image upscaled 40x24 -> 80x48 first (optional; ~4x slower, not run in the report)
"""
import sys, json, time
sys.path.insert(0, ".")
import numpy as np, torch, torch.nn.functional as F
from sklearn.metrics import f1_score
from src.config import RESULTS, SEEDS
from src.data import load
from src.metrics import cls_scores
from src.models import SmallCNN, set_seed, to_input
from src.preprocess import relative_temperature, upscale

torch.set_num_threads(2)
imgs, labels, parts = load()
masks = np.load(RESULTS / "unet_masks_real.npz")["masks"].astype(np.float32)


def inputs(variant):
    if variant == "image, bicubic x2":
        R = np.stack([to_input(relative_temperature(upscale(i, "bicubic", 2))) for i in imgs])[:, None]
    else:
        R = np.stack([to_input(relative_temperature(i)) for i in imgs])[:, None]
        if variant == "image+mask":
            R = np.concatenate([R, masks[:, None]], 1)
    return torch.tensor(R, dtype=torch.float32)


def train(X, seed, epochs):
    set_seed(seed)
    y = torch.tensor(labels)
    tr, va, te = (torch.tensor(parts[s]) for s in ["train", "val", "test"])
    counts = np.bincount(labels[parts["train"]], minlength=12)
    w = torch.tensor((counts.max() / counts) ** 0.5, dtype=torch.float32)     # softened class weights
    net = SmallCNN(in_ch=X.shape[1]); opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    best = (-1, None)
    for ep in range(epochs):
        net.train(); perm = tr[torch.randperm(len(tr))]
        for b in range(0, len(perm), 128):
            i = perm[b:b + 128]; x = X[i]
            if torch.rand(1) < 0.5: x = x.flip(3)
            if torch.rand(1) < 0.5: x = x.flip(2)
            loss = F.cross_entropy(net(x), y[i], weight=w, label_smoothing=0.05)
            opt.zero_grad(); loss.backward(); opt.step()
        sched.step(); net.eval()
        with torch.no_grad():
            pv = net(X[va]).argmax(1).numpy()
        f = f1_score(labels[parts["val"]], pv, average="macro")
        if f > best[0]:
            best = (f, {k: v.clone() for k, v in net.state_dict().items()})
    net.load_state_dict(best[1]); net.eval()
    with torch.no_grad():
        pt = net(X[te]).argmax(1).numpy()
    return cls_scores(labels[parts["test"]], pt), pt, net.state_dict()


# Usage: python scripts/05_cnn.py VARIANT SEED   (one run; results saved per run, then aggregated)
#        python scripts/05_cnn.py aggregate
EPOCHS = 15
if sys.argv[1:] == ["aggregate"] or not sys.argv[1:]:
    runs_dir = RESULTS / "cnn_runs"
    res = {}
    for f in sorted(runs_dir.glob("*.json")):
        r = json.load(open(f)); res.setdefault(r["variant"], []).append(r)
    out = {}
    for v, runs in res.items():
        out[v] = {"accuracy": float(np.mean([r["accuracy"] for r in runs])), "accuracy_std": float(np.std([r["accuracy"] for r in runs])),
                  "macro_f1": float(np.mean([r["macro_f1"] for r in runs])), "macro_f1_std": float(np.std([r["macro_f1"] for r in runs])),
                  "per_class_f1": np.mean([r["per_class_f1"] for r in runs], 0).tolist(), "seeds": [r["seed"] for r in runs], "epochs": EPOCHS}
    json.dump(out, open(RESULTS / "cnn.json", "w"), indent=2); print(json.dumps({k: (v["macro_f1"], v["seeds"]) for k, v in out.items()}))
else:
    v, s = sys.argv[1], int(sys.argv[2])
    t0 = time.time(); sc, pt, weights = train(inputs(v), s, EPOCHS)
    tag = v.replace(" ", "_").replace(",", "").replace("+", "_plus_")
    (RESULTS / "cnn_runs").mkdir(exist_ok=True)
    np.save(RESULTS / "cnn_runs" / f"pred_{tag}_seed{s}.npy", pt)
    if s == 0:
        torch.save(weights, RESULTS / f"cnn_{tag}_seed0.pt")     # used by scripts/demo.py
    json.dump({"variant": v, "seed": s, **sc}, open(RESULTS / "cnn_runs" / f"{tag}_seed{s}.json", "w"))
    print(v, "seed", s, f"acc {sc['accuracy']:.3f} macroF1 {sc['macro_f1']:.3f} ({time.time()-t0:.0f}s)")
