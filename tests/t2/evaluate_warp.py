import json, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
import cv2
import numpy as np
from common import config as cfg
from common.config import PREPROCESS_CFG
from t1.preprocess import Preprocessor
from t2.grid_detector import GridDetector
from t2.perspective import transform_points, validate_homographies, verify_warped_grid, destination_rect

folder = ROOT / "data" / "t2_samples"
OUT = ROOT / "data" / "t2_evidence" / "05_warp"; OUT.mkdir(parents=True, exist_ok=True)
gt = json.loads((folder / "ground_truth.json").read_text(encoding="utf-8"))
prep = Preprocessor(PREPROCESS_CFG)
S = cfg.WARP_CELL_PX
names = sorted(p.name for p in folder.iterdir() if p.suffix.lower() in (".png", ".jpg") and not p.name.startswith("neg_"))
print(f"{'sample':20s} {'size':7s} {'finite/rt_err':>14s} {'GT-corner err':>14s} {'period x/y (px)':>17s} {'x/y ratio':>9s} {'ms':>6s}")
rows = []
for name in names:
    t = gt.get(name, {})
    f = cv2.imread(str(folder / name))
    p = prep.process(f); d = GridDetector()
    t0 = time.perf_counter(); r = d.detect(p); ms = (time.perf_counter() - t0) * 1000
    if not r.found:
        print(f"{name:20s} NOT FOUND ({r.rejection_reason})"); continue
    ok, why, rt = validate_homographies(r.H_original_to_warped, r.H_warped_to_original, r.corners_original, r.rows, r.cols, S)
    v = verify_warped_grid(r.warped_grid, r.rows, r.cols, S)
    gt_err = ""
    if "corners_xy" in t and all(0 <= x < f.shape[1] and 0 <= y < f.shape[0] for x, y in t["corners_xy"]):
        dst, _ = destination_rect(r.rows, r.cols, S)
        e = np.linalg.norm(transform_points(r.H_original_to_warped, t["corners_xy"]) - dst, axis=1)
        gt_err = f"{e.max()/S*100:.1f}% cell"; rows.append(e.max() / S)
    print(f"{name:20s} {r.rows}x{r.cols:<4d} {('ok' if ok else why):>5s}/{rt:.0e} {gt_err:>14s} {v['period_x']:7.2f}/{v['period_y']:<7.2f} {v['period_x']/v['period_y']:9.3f} {ms:6.1f}")

    vis = r.warped_grid.copy()
    for k in range(1, r.cols): cv2.line(vis, (k * S - 1, 0), (k * S - 1, vis.shape[0]), (0, 0, 255), 1)
    for k in range(1, r.rows): cv2.line(vis, (0, k * S - 1), (vis.shape[1], k * S - 1), (0, 0, 255), 1)
    cv2.imwrite(str(OUT / f"{Path(name).stem}_warped_with_lines.png"), vis)
if rows:
    print(f"\nGT-corner alignment after warp: mean={np.mean(rows)*100:.1f}% of a cell, worst={np.max(rows)*100:.1f}%  (n={len(rows)})")