"""Project-wide settings: paths, class names, seeds, image size."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "InfraredSolarModules"      # unzip the Raptor Maps dataset here
CACHE = ROOT / "data" / "cache.npz"                    # all 20,000 images as one array (made by 01_prepare.py)
SPLIT_CSV = ROOT / "splits" / "split.csv"
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"

H, W = 40, 24          # every image is 40 pixels tall and 24 pixels wide
SEEDS = [0, 1, 2]      # three seeds for every learned model
SPLIT_SEED = 0         # the train/val/test split is fixed once with this seed

CLASSES = ["No-Anomaly", "Cell", "Cell-Multi", "Cracking", "Diode", "Diode-Multi",
           "Hot-Spot", "Hot-Spot-Multi", "Offline-Module", "Shadowing", "Soiling", "Vegetation"]
CLASS_TO_ID = {c: i for i, c in enumerate(CLASSES)}

RESULTS.mkdir(exist_ok=True)
FIGURES.mkdir(exist_ok=True)
