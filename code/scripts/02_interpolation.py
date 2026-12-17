"""Step 2: interpolation / super-resolution fidelity study.

There is no high-resolution ground truth, so we shrink each 40x24 test image to 20x12,
upscale it back x2 with each method, and compare with the original (PSNR and SSIM).
The learned method is a tiny ESPCN (sub-pixel CNN) trained on the train set to do the same job.
"""
import sys, json, time
sys.path.insert(0, ".")
import numpy as np, cv2, torch, torch.nn as nn, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from skimage.metrics import peak_signal_noise_ratio as psnr, structural_similarity as ssim
from src.config import RESULTS, FIGURES, SEEDS, CLASS_TO_ID
from src.data import load
from src.preprocess import INTERP, upscale
from src.models import set_seed

imgs, labels, parts = load()
small = lambda a: cv2.resize(a, (12, 20), interpolation=cv2.INTER_AREA)


class ESPCN(nn.Module):
    def __init__(self, r=2):
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(1, 32, 5, padding=2), nn.Tanh(), nn.Conv2d(32, 16, 3, padding=1), nn.Tanh(),
                                 nn.Conv2d(16, r * r, 3, padding=1), nn.PixelShuffle(r))
    def forward(self, x):   # learns the correction on top of bicubic
        up = nn.functional.interpolate(x, scale_factor=2, mode="bicubic", align_corners=False)
        return up + self.net(x)


def train_espcn(seed):
    set_seed(seed)
    X = np.stack([small(imgs[i]) for i in parts["train"]])[:, None] / 255.0
    Y = imgs[parts["train"]][:, None] / 255.0
    X, Y = torch.tensor(X, dtype=torch.float32), torch.tensor(Y, dtype=torch.float32)
    m = ESPCN(); opt = torch.optim.Adam(m.parameters(), 1e-3)
    for ep in range(8):
        perm = torch.randperm(len(X))
        for b in range(0, len(X), 128):
            i = perm[b:b + 128]; opt.zero_grad()
            loss = nn.functional.mse_loss(m(X[i]), Y[i]); loss.backward(); opt.step()
    return m.eval()


te = parts["test"]
rows = {}
for name, flag in INTERP.items():
    p, s = [], []
    for i in te:
        rec = cv2.resize(small(imgs[i]), (24, 40), interpolation=flag)
        p.append(psnr(imgs[i], rec, data_range=255)); s.append(ssim(imgs[i], rec, data_range=255))
    rows[name] = {"psnr": float(np.mean(p)), "ssim": float(np.mean(s))}
    print(name, rows[name])

espcn_p, espcn_s = [], []
for seed in SEEDS:
    t0 = time.time(); m = train_espcn(seed)
    with torch.no_grad():
        X = torch.tensor(np.stack([small(imgs[i]) for i in te])[:, None] / 255.0, dtype=torch.float32)
        rec = (m(X).clamp(0, 1).numpy()[:, 0] * 255).round().astype(np.uint8)
    espcn_p.append(np.mean([psnr(imgs[i], r, data_range=255) for i, r in zip(te, rec)]))
    espcn_s.append(np.mean([ssim(imgs[i], r, data_range=255) for i, r in zip(te, rec)]))
    print("espcn seed", seed, espcn_p[-1], espcn_s[-1], f"{time.time()-t0:.0f}s")
    if seed == 0:
        torch.save(m.state_dict(), RESULTS / "espcn_seed0.pt")
rows["espcn (learned SR)"] = {"psnr": float(np.mean(espcn_p)), "psnr_std": float(np.std(espcn_p)),
                              "ssim": float(np.mean(espcn_s)), "ssim_std": float(np.std(espcn_s))}
json.dump(rows, open(RESULTS / "interpolation_fidelity.json", "w"), indent=2)

# Figure: one Hot-Spot test image upscaled x4 by each method
i = [j for j in te if labels[j] == CLASS_TO_ID["Hot-Spot"]][3]
fig, ax = plt.subplots(1, 5, figsize=(11, 4.4))
ax[0].imshow(imgs[i], cmap="inferno", interpolation="nearest"); ax[0].set_title("original 40×24")
for a, name in zip(ax[1:], INTERP):
    a.imshow(upscale(imgs[i], name, 4), cmap="inferno", interpolation="nearest"); a.set_title(f"{name} ×4")
for a in ax: a.axis("off")
plt.tight_layout(); plt.savefig(FIGURES / "interpolation_examples.png", dpi=150)
