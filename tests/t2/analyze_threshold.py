import json
import sys
from pathlib import Path
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from common import config as cfg
from t2.grid_detector import GridDetector


def prepare_gray(img_path: Path) -> np.ndarray | None:
    frame = cv2.imread(str(img_path))
    if frame is None:
        return None
    scale = cfg.DETECTION_MAX_SIDE / max(frame.shape[:2])
    det = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(det, cv2.COLOR_BGR2GRAY)


def summarize(values: list[float], name: str):
    if not values:
        print(f"  {name}: no values")
        return
    arr = np.array(values, dtype=np.float64)
    print(
        f"  {name} (n={len(arr)}): "
        f"min={arr.min():.3f}, p10={np.percentile(arr, 10):.3f}, "
        f"median={np.median(arr):.3f}, p90={np.percentile(arr, 90):.3f}, max={arr.max():.3f}"
    )


def main():
    samples_dir = ROOT / "data" / "t2_samples"
    gt_path = samples_dir / "ground_truth.json"
    if not gt_path.exists():
        print(f"Missing {gt_path}")
        return

    with open(gt_path, "r", encoding="utf-8") as f:
        gt = json.load(f)

    pos_max_regs = []
    neg_max_regs = []

    print("=== Per-Sample Candidate Regularity Summary ===")
    for filename, meta in sorted(gt.items()):
        img_path = samples_dir / filename
        if not img_path.exists():
            continue
        gray = prepare_gray(img_path)
        if gray is None:
            print(f"[SKIP] {filename}")
            continue

        label = meta.get("label", "positive" if "n_rows" in meta else "negative")
        detector = GridDetector()
        selected = detector.detect(gray)

        regs = [c.regularity for c in detector.candidates]
        max_reg = max(regs) if regs else 0.0
        sel_reg = selected.regularity if selected is not None else 0.0

        if label == "positive":
            pos_max_regs.append(max_reg)
        else:
            neg_max_regs.append(max_reg)

        extra = f"neg_type={meta.get('neg_type')}" if label == "negative" else f"true={meta.get('n_rows')}x{meta.get('n_cols')}"
        print(
            f"{filename:28s} | {label:8s} | cands={len(detector.candidates):2d} | "
            f"max_reg={max_reg:.3f} | sel_reg={sel_reg:.3f} | {extra}"
        )

    print("\n=== Distribution Summary (max regularity per image) ===")
    summarize(pos_max_regs, "Positives")
    summarize(neg_max_regs, "Negatives")

    # البحث عن عتبة تقيس معدل الخطأ عبر مجال [0.05 .. 0.95]
    best_th = cfg.MIN_PERIODICITY_STRENGTH
    best_acc = -1.0
    for th in np.linspace(0.05, 0.95, 181):
        tp = sum(1 for v in pos_max_regs if v >= th)
        fn = len(pos_max_regs) - tp
        fp = sum(1 for v in neg_max_regs if v >= th)
        tn = len(neg_max_regs) - fp
        acc = (tp + tn) / max(1, tp + tn + fp + fn)
        if acc > best_acc:
            best_acc = acc
            best_th = float(th)

    print(f"\nCurrent MIN_PERIODICITY_STRENGTH = {cfg.MIN_PERIODICITY_STRENGTH}")
    print(f"Suggested threshold on current set = {best_th:.3f} (acc={best_acc:.3f})")


if __name__ == "__main__":
    main()
