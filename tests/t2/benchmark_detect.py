import argparse, sys, time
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
from t2.corner_refiner import refine_corners, scales_from_packet
from t2 import perspective as P
from t2.grid_structure import attach_structure

ap = argparse.ArgumentParser(); ap.add_argument("--runs", type=int, default=50); ap.add_argument("--threads", type=int, default=-1)
a = ap.parse_args()
if a.threads >= 0:
    cv2.setNumThreads(a.threads)
print(f"opencv {cv2.__version__} | threads={cv2.getNumThreads()} | optimized={cv2.useOptimized()} | runs={a.runs}")

def stats(fn, runs):
    for _ in range(5): fn()                     
    t = []
    for _ in range(runs):
        s = time.perf_counter(); fn(); t.append((time.perf_counter() - s) * 1000)
    return float(np.median(t)), float(np.percentile(t, 95))

folder = ROOT / "data" / "t2_samples"
paths = [p for p in sorted(folder.iterdir()) if p.suffix.lower() in (".png", ".jpg") and not p.name.startswith("neg_") and p.stem != "example_3"]
print(f"{'sample':20s} {'frame':10s} {'candidates':>10s} {'refine':>7s} {'warp':>6s} {'verify+ink':>10s} {'structure':>9s} | {'detect() total median':>22s} {'p95':>6s}")
totals = []
for p in paths:
    img = cv2.imread(str(p)); pk = Preprocessor(PREPROCESS_CFG).process(img); d = GridDetector()
    best = d.detect_from_gray(pk.denoised, pk.binary)
    if best is None: continue
    sx, sy = scales_from_packet(pk); R, C = best.n_rows_est, best.n_cols_est
    corners = refine_corners(cv2.cvtColor(pk.full_bgr, cv2.COLOR_BGR2GRAY), best.corners_detection, sx, sy)
    H, Hi, size = P.compute_homographies(corners, R, C, cfg.WARP_CELL_PX); warped = P.warp_grid(pk.full_bgr, H, size)
    res = P.build_grid_result(pk.full_bgr, corners, R, C)
    c, _ = stats(lambda: GridDetector().detect_from_gray(pk.denoised, pk.binary), a.runs)
    r, _ = stats(lambda: refine_corners(cv2.cvtColor(pk.full_bgr, cv2.COLOR_BGR2GRAY), best.corners_detection, sx, sy), a.runs)
    w, _ = stats(lambda: P.warp_grid(pk.full_bgr, H, size), a.runs)
    v, _ = stats(lambda: (P.verify_warped_grid(warped, R, C, cfg.WARP_CELL_PX), P.cells_with_ink_fraction(warped, R, C, cfg.WARP_CELL_PX)), a.runs)
    s_, _ = stats(lambda: attach_structure(res), a.runs)
    tot, p95 = stats(lambda: GridDetector().detect(pk), a.runs); totals.append(tot)
    print(f"{p.name:20s} {img.shape[1]}x{img.shape[0]:<5d} {c:10.2f} {r:7.2f} {w:6.2f} {v:10.2f} {s_:9.2f} | {tot:22.2f} {p95:6.2f}")
print(f"\nمتوسط الوسيط عبر العيّنات: {np.mean(totals):.1f} ms  (أعلى عيّنة: {max(totals):.1f} ms)")