"""Model constants from BUILD_PLAN Section 2.3-2.4 (thresholds are overridden by patchcore_summary.csv)."""
import os
from pathlib import Path

WEIGHTS_DIR = Path(__file__).resolve().parent.parent / "weights"
VIT_CKPT = WEIGHTS_DIR / "ViT" / "best_ema.pt"
# Each PatchCore set is self-contained: its memory banks and the patchcore_summary.csv they were
# calibrated with live in the same folder, so thresholds can never belong to another set.
# Choose with env PATCHCORE_SET=new|old (default new).
PATCHCORE_SET = os.environ.get("PATCHCORE_SET", "new").lower()
BANK_DIR = WEIGHTS_DIR / f"PatchCore_{PATCHCORE_SET}"
SUMMARY_CSV = BANK_DIR / "patchcore_summary.csv"
BANKS = ["Walking", "Jogging", "Sitting", "Standing_GettingUp"]

CLASSES = ["Walking_Slow", "Walking_Fast", "Jogging", "Stairs_Slow", "Stairs_Fast", "Sitting",
           "Collapse_Into_Chair", "Lying_Slow_SitAgain", "Lying_Fast_SitAgain", "Back_Lateral_Change",
           "Standing_KneeBend", "Standing_NoKneeBend", "Car_InOut", "Stumble_Walking", "Gentle_Jump"]

# Thesis-mode routing (notebook): other classes have no detector
THESIS_ROUTE = {"Walking_Slow": "Walking", "Walking_Fast": "Walking", "Jogging": "Jogging",
                "Sitting": "Sitting", "Collapse_Into_Chair": "Standing_GettingUp"}

IMAGENET_MEAN, IMAGENET_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
