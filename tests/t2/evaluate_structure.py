import csv, json, sys, time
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
from t2.grid_structure import GridStructure

folder = ROOT / "data" / "t2_samples"; OUT = ROOT / "data" / "t2_evidence" / "06_structure"; OUT.mkdir(parents=True, exist_ok=True)
gt = json.loads((folder / "ground_truth.json").read_text(encoding="utf-8"))
prep = Preprocessor(PREPROCESS_CFG); S = cfg.WARP_CELL_PX
names = sorted(p.name for p in folder.iterdir() if p.suffix.lower() in (".png", ".jpg") and not p.name.startswith("neg_"))

def plot_profile(p, lines, horizontal):
    L = len(p); h = 120; img = np.full((h, L, 3), 255, np.uint8)
    for x in lines: cv2.line(img, (int(round(x)), 0), (int(round(x)), h), (0, 140, 255), 1)
    pts = np.array([[i, h - 4 - int((h - 8) * v / (p.max() + 1e-9))] for i, v in enumerate(p)], np.int32)
    cv2.polylines(img, [pts], False, (150, 60, 0), 1)
    return img

print(f"{'sample':20s} {'true':7s} {'found':7s} {'cells':>5s} {'ctr err px':>10s} {'ctr err %cell':>13s} {'bias x/y %':>12s} {'ms':>5s}")
table = []; ms_list = []
for name in names:
    t = gt.get(name, {}); f = cv2.imread(str(folder / name))
    p = prep.process(f); d = GridDetector()
    t0 = time.perf_counter(); r = d.detect(p); ms = (time.perf_counter() - t0) * 1000; ms_list.append(ms)
    true = f"{t['n_rows']}x{t['n_cols']}" if "n_rows" in t else "?"
    if not r.found:
        print(f"{name:20s} {true:7s} NOT FOUND ({r.rejection_reason})"); table.append((name, true, "none", "", "")); continue
    gs = GridStructure(r.rows, r.cols, S); binary = gs.binarize(r.warped_grid); st = gs.alignment_stats(binary)
    ncell = sum(len(row) for row in r.cells)
    err_s = pct_s = ""
    if "cell_centers_xy" in t and all(0 <= x < f.shape[1] and 0 <= y < f.shape[0] for x, y in t["corners_xy"]):
        G = np.array(t["cell_centers_xy"]); M = np.array([[c.center_original for c in row] for row in r.cells])
        e = np.linalg.norm(M - G, axis=2); q = r.corners_original.astype(np.float64)
        area = 0.5 * abs(np.sum(q[:, 0] * np.roll(q[:, 1], -1) - np.roll(q[:, 0], -1) * q[:, 1])); s_orig = np.sqrt(area / (r.rows * r.cols))
        err_s = f"{e.mean():.2f}/{e.max():.2f}"; pct_s = f"{e.mean()/s_orig*100:.1f}/{e.max()/s_orig*100:.1f}"
    print(f"{name:20s} {true:7s} {r.rows}x{r.cols:<4d} {ncell:5d} {err_s:>10s} {pct_s:>13s} {st['bias_x_pct']:5.1f}/{st['bias_y_pct']:<5.1f} {ms:5.1f}")
    table.append((name, true, f"{r.rows}x{r.cols}", "yes" if true in ("?", f"{r.rows}x{r.cols}") else "NO", ncell))
    # --- أدلة ---
    stem = Path(name).stem; yl, xl = gs.detect_grid_lines()
    cv2.imwrite(str(OUT / f"{stem}_binary.png"), binary)
    pc, pr = gs.compute_projection_profiles(binary)
    cv2.imwrite(str(OUT / f"{stem}_projection_cols.png"), plot_profile(pc, xl, False))
    cv2.imwrite(str(OUT / f"{stem}_projection_rows.png"), plot_profile(pr, yl, True))
    vis = cv2.copyMakeBorder(r.warped_grid, 34, 0, 34, 0, cv2.BORDER_CONSTANT, value=(255, 255, 255))
    for x in xl: cv2.line(vis, (int(round(x + .5)) + 34, 34), (int(round(x + .5)) + 34, vis.shape[0]), (0, 0, 255), 1)
    for y in yl: cv2.line(vis, (34, int(round(y + .5)) + 34), (vis.shape[1], int(round(y + .5)) + 34), (0, 0, 255), 1)
    for c in range(r.cols): cv2.putText(vis, str(c), (34 + c * S + S // 2 - 8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 0, 0), 1)
    for rr in range(r.rows): cv2.putText(vis, str(rr), (4, 34 + rr * S + S // 2 + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 0, 0), 1)
    cv2.imwrite(str(OUT / f"{stem}_lines_numbered.png"), vis)
    wc = r.warped_grid.copy()
    for row in r.cells:
        for c in row:
            cv2.circle(wc, (int(round(c.center_warped[0])), int(round(c.center_warped[1]))), 3, (0, 0, 255), -1)
            cv2.rectangle(wc, (c.bounds_warped[0], c.bounds_warped[1]), (c.bounds_warped[2] - 1, c.bounds_warped[3] - 1), (0, 160, 0), 1)
    cv2.imwrite(str(OUT / f"{stem}_cells_centers_warped.png"), wc)
    o = f.copy(); k = max(3, f.shape[1] // 250)
    corner_set = {(0, 0), (0, r.cols - 1), (r.rows - 1, 0), (r.rows - 1, r.cols - 1)}
    for row in r.cells:
        for c in row:
            col = (0, 0, 255) if (c.row, c.col) in corner_set else ((255, 0, 0) if (c.row, c.col) == (r.rows // 2, r.cols // 2) else (0, 200, 0))
            cv2.circle(o, (int(round(c.center_original[0])), int(round(c.center_original[1]))), k * (2 if col != (0, 200, 0) else 1), col, -1)
    cv2.imwrite(str(OUT / f"{stem}_centers_on_original.png"), o)
    for tag, (rc, cc) in (("interior", (r.rows // 2, r.cols // 2)), ("corner", (0, r.cols - 1))):
        nv = r.warped_grid.copy(); x0, y0, x1, y1 = r.cells[rc][cc].bounds_warped
        cv2.rectangle(nv, (x0, y0), (x1 - 1, y1 - 1), (0, 0, 255), 3)
        for (a, b) in r.neighbors[(rc, cc)]:
            x0, y0, x1, y1 = r.cells[a][b].bounds_warped; cv2.rectangle(nv, (x0 + 2, y0 + 2), (x1 - 3, y1 - 3), (0, 200, 0), 2)
        cv2.putText(nv, f"{tag} ({rc},{cc}): {len(r.neighbors[(rc, cc)])} neighbors", (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)
        cv2.imwrite(str(OUT / f"{stem}_neighbors_{tag}.png"), nv)
with open(OUT / "size_table.csv", "w", newline="") as fh:
    w = csv.writer(fh); w.writerow(["sample", "true_size", "detected_size", "match", "n_cells"]); w.writerows(table)
print(f"\nmedian detect() incl. warp+cells+neighbors: {np.median(ms_list):.1f} ms (n={len(ms_list)}, first call includes warm-up)")