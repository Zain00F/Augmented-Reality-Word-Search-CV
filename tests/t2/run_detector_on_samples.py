"""
  python tests/t2/run_detector_on_samples.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import glob
import os
import cv2
import numpy as np
from common.config import PREPROCESS_CFG
from t1.preprocess import Preprocessor
from t2.grid_detector import GridDetector

OUT = "data/t2_evidence/03_candidates"
os.makedirs(OUT, exist_ok=True)
prep = Preprocessor(PREPROCESS_CFG)

for path in sorted(glob.glob("data/t2_samples/*.png")):
    name = os.path.splitext(os.path.basename(path))[0]
    frame = cv2.imread(path)
    if frame is None:
        continue

    packet = prep.process(frame)
    d = GridDetector()
    res = d.detect(packet)

    valid = [c for c in d.candidates if c.valid]
    best_cand = None
    if res.found and valid:
        best_score = max(c.score for c in valid)
        near = [c for c in valid if c.score >= best_score - 0.02]
        best_cand = min(near, key=lambda c: c.area)

    vis = packet.downscaled_bgr.copy()
    print(f"\n== {name}: {len(d.candidates)} candidates")
    for i, c in enumerate(d.candidates):
        col = (0, 200, 255) if c is not best_cand else (0, 255, 0)
        cv2.polylines(vis, [c.corners_detection.astype(np.int32)], True, col, 2)
        print(
            f"  #{i} area={c.area:.0f} est={c.n_rows_est}x{c.n_cols_est} reg={c.regularity:.2f} "
            f"valid={c.valid} {c.reason} {'<== SELECTED' if c is best_cand else ''}"
        )

    if best_cand is not None:
        for k, p in zip(["TL", "TR", "BR", "BL"], best_cand.corners_detection):
            cv2.putText(vis, k, tuple(int(v) for v in p), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

    cv2.imwrite(f"{OUT}/{name}_candidates.png", vis)
    if d._binary is not None:
        cv2.imwrite(f"{OUT}/{name}_binary.png", d._binary)
    print("  result:", f"found ({res.rows}x{res.cols})" if res.found else f"NO GRID ({res.rejection_reason})")
