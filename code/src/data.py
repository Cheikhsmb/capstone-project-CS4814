"""Loading the images and the fixed stratified split."""
import json
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.model_selection import train_test_split
from .config import DATA_DIR, CACHE, SPLIT_CSV, SPLIT_SEED, CLASS_TO_ID


def build_cache():
    """Read every JPG once and store them as a uint8 array (N, 40, 24) with labels."""
    meta = json.load(open(DATA_DIR / "module_metadata.json"))
    ids = sorted(meta, key=int)
    imgs = np.stack([np.array(Image.open(DATA_DIR / meta[i]["image_filepath"]).convert("L")) for i in ids])
    labels = np.array([CLASS_TO_ID[meta[i]["anomaly_class"]] for i in ids])
    np.savez_compressed(CACHE, ids=np.array(ids, dtype=int), imgs=imgs, labels=labels)
    return imgs, labels


def make_split(labels, ids):
    """70 / 15 / 15 split, stratified so every class keeps its share in each set. Fixed seed."""
    idx = np.arange(len(labels))
    tr, rest = train_test_split(idx, test_size=0.30, stratify=labels, random_state=SPLIT_SEED)
    va, te = train_test_split(rest, test_size=0.50, stratify=labels[rest], random_state=SPLIT_SEED)
    sets = np.empty(len(labels), dtype=object)
    sets[tr], sets[va], sets[te] = "train", "val", "test"
    df = pd.DataFrame({"image_id": ids, "label": labels, "set": sets})
    SPLIT_CSV.parent.mkdir(exist_ok=True)
    df.to_csv(SPLIT_CSV, index=False)
    return df


def load():
    """Return images (N,40,24 uint8), labels (N,), and a dict of index arrays for train/val/test."""
    z = np.load(CACHE)
    df = pd.read_csv(SPLIT_CSV)
    assert (df.image_id.values == z["ids"]).all(), "split.csv does not match the image cache"
    parts = {s: np.where(df.set.values == s)[0] for s in ["train", "val", "test"]}
    return z["imgs"], z["labels"], parts
