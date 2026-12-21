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

folder = ROOT / "data" / "t2_rejection"; OUT = ROOT / "data" / "t2_evidence" / "09_rejection"; OUT.mkdir(parents=True, exist_ok=True)
gt = json.loads((folder / "ground_truth.json").read_text(encoding="utf-8")); prep = Preprocessor(PREPROCESS_CFG)

def is_clean_reject(r):
    return (not r.found and r.rows == 0 and r.cols == 0 and r.warped_grid is None and r.corners_original is None
            and r.H_original_to_warped is None and r.H_warped_to_original is None and r.cells is None
            and r.neighbors is None and bool(r.rejection_reason))

neg_ok = neg_n = pos_ok = pos_n = 0; unclean = 0; fp = []; fn = []
print(f"{'sample':38s} {'expected':9s} {'result':44s}")
for name, t in sorted(gt.items()):
    f = cv2.imread(str(folder / name)); p = prep.process(f); d = GridDetector(); r = d.detect(p)
    vis = p.downscaled_bgr.copy()
    for c in d.candidates:
        cv2.polylines(vis, [c.corners_detection.astype(np.int32)], True, (0, 200, 0) if c.valid else (0, 140, 255), 2)
    if t["label"] == "negative":
        neg_n += 1; ok = not r.found; neg_ok += ok; unclean += (not is_clean_reject(r)) if not r.found else 0
        res = f"{'REJECTED' if ok else 'FALSE POSITIVE ' + str(r.rows) + 'x' + str(r.cols)}" + (f" | {r.rejection_reason}" if ok else "")
        if not ok: fp.append(name)
        cv2.putText(vis, ("REJECTED: " + str(r.rejection_reason)) if ok else f"FALSE POSITIVE {r.rows}x{r.cols}", (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        print(f"{name:38s} {'neg':9s} {res:44s} {'' if (not r.found and is_clean_reject(r)) or r.found else '[UNCLEAN FIELDS]'}")
    else:
        info = t["pos_type"] == "occluded"
        if not info: pos_n += 1
        if not r.found:
            print(f"{name:38s} {'pos':9s} MISSED ({r.rejection_reason}){'  [info only]' if info else ''}")
            if not info: fn.append(name)
            cv2.putText(vis, f"MISSED: {r.rejection_reason}", (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        else:
            T = np.array(t["corners_xy"]); q = T
            area = 0.5 * abs(np.sum(q[:, 0] * np.roll(q[:, 1], -1) - np.roll(q[:, 0], -1) * q[:, 1])); cell = np.sqrt(area / (t["n_rows"] * t["n_cols"]))
            e = np.linalg.norm(r.corners_original - T, axis=1).max() / cell * 100
            size_ok = (r.rows, r.cols) == (t["n_rows"], t["n_cols"]); good = size_ok and e < 25
            if not info: pos_ok += good; (fn.append(name) if not good else None)
            print(f"{name:38s} {'pos':9s} found {r.rows}x{r.cols} {'OK' if size_ok else 'WRONG SIZE'}, worst corner err {e:.1f}% cell{'  [info only]' if info else ''}")
            cv2.putText(vis, f"ACCEPTED {r.rows}x{r.cols}", (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 160, 0), 2)
    cv2.imwrite(str(OUT / (Path(name).stem + ".png")), vis)
print(f"\nNegatives rejected: {neg_ok}/{neg_n} (unclean reject results: {unclean}) | Positives accepted & correct: {pos_ok}/{pos_n}")
if fp: print("false positives:", fp)
if fn: print("positives failed:", fn)