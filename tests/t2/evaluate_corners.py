import json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
import cv2
import numpy as np
from common.config import PREPROCESS_CFG
from t1.preprocess import Preprocessor
from t2.grid_detector import GridDetector
from t2.corner_refiner import refine_corners, scales_from_packet, to_full_resolution

folder = ROOT / "data" / "t2_samples"
gt = json.loads((folder / "ground_truth.json").read_text(encoding="utf-8"))
prep = Preprocessor(PREPROCESS_CFG)
rows = []
for name, t in sorted(gt.items()):
    if "corners_xy" not in t:
        continue
    f = cv2.imread(str(folder / name))
    if f is None:
        continue
    h, w = f.shape[:2]
    if not all(0 <= x < w and 0 <= y < h for x, y in t["corners_xy"]):
        print(f"{name}: [skipped: ground-truth corner outside the image]"); continue
    p = prep.process(f); d = GridDetector(); res = d.detect(p)
    best = d.select_grid_candidate(d.candidates)
    if not res.found or best is None:
        print(f"{name}: NOT FOUND"); continue
    sx, sy = scales_from_packet(p)
    T = np.array(t["corners_xy"])
    raw_full = to_full_resolution(best.corners_detection, sx, sy)
    ref_full = refine_corners(cv2.cvtColor(p.full_bgr, cv2.COLOR_BGR2GRAY), best.corners_detection, sx, sy)

    e_raw = np.linalg.norm(raw_full - T, axis=1)
    e_cur = np.linalg.norm(res.corners_original - T, axis=1)
    e_ref = np.linalg.norm(ref_full - T, axis=1)
    rows.append((e_raw.mean(), e_cur.mean(), e_ref.mean()))
    print(f"{name}: raw={e_raw.mean():.2f}px  current={e_cur.mean():.2f}px  refined={e_ref.mean():.2f}px")

a = np.array(rows)
print(f"\nMEAN over {len(a)} valid samples: raw={a[:,0].mean():.2f}px  current={a[:,1].mean():.2f}px  refined={a[:,2].mean():.2f}px")
