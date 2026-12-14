"""
  python -m tests.run_detector_on_samples
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import glob, os
import cv2, numpy as np
from common import config as cfg
from t2.grid_detector import GridDetector

OUT = "data/t2_evidence/03_candidates"
os.makedirs(OUT, exist_ok=True)

for path in sorted(glob.glob("data/t2_samples/*.png")):
    name = os.path.splitext(os.path.basename(path))[0]
    frame = cv2.imread(path)
    s = cfg.DETECTION_MAX_SIDE / max(frame.shape[:2])
    det = cv2.resize(frame, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(det, cv2.COLOR_BGR2GRAY)
    d = GridDetector()
    best = d.detect(gray)
    vis = det.copy()
    print(f"\n== {name}: {len(d.candidates)} candidates")
    for i, c in enumerate(d.candidates):
        col = (0, 200, 255) if c is not best else (0, 255, 0)
        cv2.polylines(vis, [c.corners_detection.astype(np.int32)], True, col, 2)
        print(f"  #{i} area={c.area:.0f} est={c.n_rows_est}x{c.n_cols_est} reg={c.regularity:.2f} "
              f"valid={c.valid} {c.reason} {'<== SELECTED' if c is best else ''}")
    if best is not None:
        for k, p in zip(["TL", "TR", "BR", "BL"], best.corners_detection):
            cv2.putText(vis, k, tuple(int(v) for v in p), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
    cv2.imwrite(f"{OUT}/{name}_candidates.png", vis)
    cv2.imwrite(f"{OUT}/{name}_binary.png", d._binary)
    print("  result:", "found" if best else "NO GRID")