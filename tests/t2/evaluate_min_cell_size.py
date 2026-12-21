import argparse, csv, random, string, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
import cv2
import numpy as np
from collections import Counter, defaultdict
from make_rejection_cases import apply_rotation_and_perspective, lighting_noise
from common.config import PREPROCESS_CFG
from t1.preprocess import Preprocessor
from t2.grid_detector import GridDetector

ap = argparse.ArgumentParser(); ap.add_argument("--trials", type=int, default=12); a = ap.parse_args()
OUT = ROOT / "data" / "t2_evidence" / "10_min_cell"; OUT.mkdir(parents=True, exist_ok=True)
FONT = cv2.FONT_HERSHEY_SIMPLEX
CELLS = [56, 48, 40, 34, 30, 26, 23, 20, 17, 14, 12, 10, 8]
SHAPES = [(8, 8), (12, 12), (16, 16), (10, 15)]
CONDS = {"sharp": (0, (2, 4)), "soft": (3, (4, 8))}

def render(rows, cols, ci):
    m = int(round(1.5 * ci)); gw, gh = cols * ci, rows * ci
    p = np.full((gh + 2 * m, gw + 2 * m, 3), random.randint(238, 250), np.uint8)
    th = max(2, int(round(0.10 * ci)))
    cv2.rectangle(p, (m - th // 2, m - th // 2), (m + gw + th // 2, m + gh + th // 2), (25, 25, 25), th, cv2.LINE_AA)
    fs = ci / 65.0; tk = max(1, int(ci / 24))
    for r in range(rows):
        for c in range(cols):
            ch = random.choice(string.ascii_uppercase); (tw, thh), _ = cv2.getTextSize(ch, FONT, fs, tk)
            cv2.putText(p, ch, (m + c * ci + (ci - tw) // 2, m + r * ci + (ci + thh) // 2), FONT, fs, (20, 20, 20), tk, cv2.LINE_AA)
    inner = np.float32([[m, m], [m + gw, m], [m + gw, m + gh], [m, m + gh]]) + np.float32([[1, 1], [-1, 1], [-1, -1], [1, -1]]) * (th / 2.0)
    return p, inner

def make_canvas(rows, cols, cell_target, blur_k, noise_rng):
    ci = max(8, int(round(cell_target / 0.85)))       
    p, inner = render(rows, cols, ci)
    for _ in range(40):
        w, mask, c = apply_rotation_and_perspective(p, inner, random.uniform(-25, 25), random.uniform(0.04, 0.10))
        ys, xs = np.where(mask > 0)
        if len(ys) and all(0 <= x < p.shape[1] and 0 <= y < p.shape[0] and mask[int(y), int(x)] > 0 for x, y in c): break
    else:
        return None
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    reg = w[y0:y1, x0:x1]; mk = mask[y0:y1, x0:x1]
    if reg.shape[0] > 700 or reg.shape[1] > 1260: return None
    canvas = np.full((720, 1280, 3), random.randint(95, 130), np.uint8); canvas = canvas + np.random.randint(0, 10, canvas.shape, dtype=np.uint8)
    ox, oy = (1280 - reg.shape[1]) // 2, (720 - reg.shape[0]) // 2
    sub = canvas[oy:oy + reg.shape[0], ox:ox + reg.shape[1]]; sub[mk > 0] = reg[mk > 0]
    canvas = lighting_noise(canvas, random.uniform(0.1, 0.3), blur_k, random.uniform(*noise_rng))
    cc = c - np.float32([x0, y0]) + np.float32([ox, oy])
    q = cc.astype(np.float64); area = 0.5 * abs(np.sum(q[:, 0] * np.roll(q[:, 1], -1) - np.roll(q[:, 0], -1) * q[:, 1]))
    return canvas, cc.astype(np.float64), float(np.sqrt(area / (rows * cols)))

def classify(res, detector, rows, cols, gt, cell_real):
    if res.found:
        if (res.rows, res.cols) != (rows, cols): return "WRONG SIZE accepted"
        e = np.linalg.norm(res.corners_original - gt, axis=1).max() / cell_real * 100
        return "ok" if e < 25 else "corner error >25%"
    r = res.rejection_reason or ""
    if not detector.candidates: return "no quad candidate (contour stage)"
    if "size mismatch" in r: return "size mismatch after warp"
    if "no letters" in r: return "no letters check"
    if "weak periodicity" in r: return "weak periodicity"
    if "periodic structure of" in r or "ambiguous" in r: return "size out of range / ambiguous"
    return "no regular periodic pattern"

def main():
    random.seed(11); np.random.seed(11)
    prep = Preprocessor(PREPROCESS_CFG); rows_csv = []; fails = defaultdict(Counter); table = {}
    scale_det = PREPROCESS_CFG.detect_width / 1280.0
    for (R, C) in SHAPES:
        for cond, (bk, nr) in CONDS.items():
            for cell in CELLS:
                ok = n = 0; reals = []
                for t in range(a.trials):
                    s = make_canvas(R, C, cell, bk, nr)
                    if s is None: continue
                    canvas, gt, cell_real = s; n += 1; reals.append(cell_real)
                    d = GridDetector(); res = d.detect(prep.process(canvas)); k = classify(res, d, R, C, gt, cell_real)
                    ok += (k == "ok")
                    if k != "ok": fails[(R, C, cond)][k] += 1
                    if t == 0 and k != "ok" and not (OUT / f"fail_{R}x{C}_{cond}_{cell}.png").exists():
                        cv2.imwrite(str(OUT / f"fail_{R}x{C}_{cond}_{cell}.png"), canvas)
                if n:
                    table[(R, C, cond, cell)] = (ok, n, float(np.mean(reals)))
                    rows_csv.append([f"{R}x{C}", cond, cell, round(float(np.mean(reals)), 1), round(float(np.mean(reals)) * scale_det, 1), ok, n])
    with open(OUT / "min_cell_results.csv", "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["grid", "condition", "cell_target_px", "cell_measured_px", "cell_at_detection_px", "ok", "n"]); w.writerows(rows_csv)

    print(f"نجاح (ok/n) لكل حجم خلية بالبكسل في الإطار الكامل 1280x720   [الخلية عند الكشف = ×{scale_det:.2f}]   trials={a.trials}")
    for cond in CONDS:
        print(f"\n=== {cond} ===")
        print(f"{'grid':7s} " + " ".join(f"{c:>6d}" for c in CELLS))
        for (R, C) in SHAPES:
            cells = []
            for c in CELLS:
                v = table.get((R, C, cond, c)); cells.append(f"{v[0]}/{v[1]}".rjust(6) if v else "   --")
            print(f"{R}x{C:<5d} " + " ".join(cells))
    print("\n=== أنماط الفشل (مجموع كل الظروف والأحجام) ===")
    tot = Counter()
    for k, v in fails.items(): tot.update(v)
    for k, v in tot.most_common(): print(f"  {k:36s} {v}")


if __name__ == "__main__":
    main()