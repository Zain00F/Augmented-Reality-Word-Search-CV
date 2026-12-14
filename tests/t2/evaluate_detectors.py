import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import json
import os
import cv2
import numpy as np
from common.config import PREPROCESS_CFG
from t1.preprocess import Preprocessor
from t2.grid_detector import GridDetector

folder = sys.argv[1] if len(sys.argv) > 1 else str(ROOT / "data" / "t2_samples")
gt_path = os.path.join(folder, "ground_truth.json")
with open(gt_path, encoding="utf-8") as f:
    gt = json.load(f)

prep = Preprocessor(PREPROCESS_CFG)
n_pos = n_neg = 0
n_found_pos = n_ok_size = 0
n_rejected_neg = 0

for name, t in sorted(gt.items()):
    img_path = os.path.join(folder, name)
    f = cv2.imread(img_path)
    if f is None:
        print(f"{name}: [SKIP] could not read image")
        continue

    h, w = f.shape[:2]
    packet = prep.process(f)

    label = t.get("label", "positive" if "corners_xy" in t else "negative")
    d = GridDetector()
    res = d.detect(packet)

    valid_cands = [c for c in d.candidates if c.valid]
    strength = max((c.regularity for c in valid_cands), default=0.0)

    if label == "negative":
        n_neg += 1
        if not res.found:
            n_rejected_neg += 1
            print(f"{name}: NEGATIVE -> correctly REJECTED ({res.rejection_reason})")
        else:
            print(f"{name}: NEGATIVE -> FALSE POSITIVE (est={res.rows}x{res.cols} reg={strength:.2f})")
        continue

    n_pos += 1
    corners_gt = t.get("corners_xy")
    inside = True
    if corners_gt is not None:
        inside = all(0 <= x < w and 0 <= y < h for x, y in corners_gt)

    if not res.found or res.corners_original is None:
        print(f"{name}: POSITIVE -> NOT FOUND ({res.rejection_reason})")
        continue

    n_found_pos += 1
    true_rows, true_cols = t.get("n_rows"), t.get("n_cols")
    ok = (res.rows, res.cols) == (true_rows, true_cols)
    n_ok_size += int(ok)

    err_str = ""
    if corners_gt is not None:
        err = np.linalg.norm(res.corners_original - np.array(corners_gt), axis=1)
        err_str = f" corner_err mean={err.mean():.1f}px max={err.max():.1f}px"

    print(
        f"{name}: est={res.rows}x{res.cols} true={true_rows}x{true_cols} "
        f"{'OK' if ok else 'WRONG'} strength={strength:.2f}{err_str}"
        f"{'' if inside else '  [unvalid sample: angle not available]'}"
    )

print(
    f"\nSummary -> Positives found: {n_found_pos}/{n_pos}, "
    f"correct size: {n_ok_size}/{n_pos}, "
    f"Negatives rejected: {n_rejected_neg}/{n_neg}"
)
