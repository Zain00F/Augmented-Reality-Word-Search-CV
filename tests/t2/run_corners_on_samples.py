import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
import glob, os
import cv2
import numpy as np
from common.config import PREPROCESS_CFG
from t1.preprocess import Preprocessor
from t2.grid_detector import GridDetector
from t2.corner_refiner import refine_corners, scales_from_packet, to_full_resolution

OUT = ROOT / "data" / "t2_evidence" / "04_corners"; OUT.mkdir(parents=True, exist_ok=True)
prep = Preprocessor(PREPROCESS_CFG)
for path in sorted(glob.glob(str(ROOT / "data" / "t2_samples" / "*.png")) + glob.glob(str(ROOT / "data" / "t2_samples" / "*.jpg"))):
    name = Path(path).stem
    if name.startswith("neg_"):
        continue
    f = cv2.imread(path); p = prep.process(f); d = GridDetector(); r = d.detect(p)
    best = d.select_grid_candidate(d.candidates)
    if not r.found or best is None:
        print(f"{name}: no grid"); continue
    sx, sy = scales_from_packet(p)
    raw = to_full_resolution(best.corners_detection, sx, sy)
    ref = refine_corners(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), best.corners_detection, sx, sy)
    v = f.copy(); R = max(4, f.shape[1] // 160)
    for k, (a, b) in enumerate(zip(raw, ref)):
        cv2.circle(v, tuple(int(round(x)) for x in a), 2 * R, (0, 0, 255), 2)
        cv2.circle(v, tuple(int(round(x)) for x in b), R, (0, 200, 0), -1)
        cv2.putText(v, ["TL", "TR", "BR", "BL"][k], (int(b[0]) + 3 * R, int(b[1]) - 3 * R), cv2.FONT_HERSHEY_SIMPLEX, f.shape[1] / 900, (255, 0, 0), 2)
    cv2.polylines(v, [ref.astype(np.int32)], True, (0, 200, 0), 2)
    cv2.imwrite(str(OUT / f"{name}_corners_before_after.png"), v)
    print(f"{name}: shift raw->refined = {np.linalg.norm(ref - raw, axis=1).mean():.2f}px")