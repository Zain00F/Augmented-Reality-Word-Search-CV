import json
import sys
import time
from pathlib import Path
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from common import config as cfg
from common.config import PREPROCESS_CFG
from common.models import FramePacket
from t1.preprocess import Preprocessor
from t2.grid_detector import GridDetector


def make_packet(img_path: Path, prep: Preprocessor) -> FramePacket | None:
    frame = cv2.imread(str(img_path))
    if frame is None:
        return None
    return prep.process(frame)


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

    prep = Preprocessor(PREPROCESS_CFG)
    pos_max_regs = []
    neg_max_regs = []

    extra_examples = sorted(
        p.name for p in samples_dir.iterdir()
        if p.is_file() and p.stem.startswith("example_") and p.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"}
    )
    all_filenames = sorted(set(gt.keys()) | set(extra_examples))

    print("=== Per-Sample Candidate Regularity Summary ===")
    for filename in all_filenames:
        img_path = samples_dir / filename
        if not img_path.exists():
            continue
        packet = make_packet(img_path, prep)
        if packet is None:
            print(f"[SKIP] {filename}")
            continue

        meta = gt.get(filename, {})
        if filename.startswith("example_"):
            label = "positive"
        else:
            label = meta.get("label", "positive" if "n_rows" in meta else "negative")
        detector = GridDetector()
        res = detector.detect(packet)

        in_range_cands = [
            c for c in detector.candidates
            if (cfg.GRID_MIN_ROWS <= c.n_rows_est <= cfg.GRID_MAX_ROWS)
            and (cfg.GRID_MIN_COLS <= c.n_cols_est <= cfg.GRID_MAX_COLS)
        ]

        max_reg = max((c.regularity for c in in_range_cands), default=0.0)
        valid_cands = [c for c in detector.candidates if c.valid]
        sel_reg = max((c.regularity for c in valid_cands), default=0.0) if res.found else 0.0

        if label == "positive":
            pos_max_regs.append(max_reg)
        else:
            neg_max_regs.append(max_reg)

        extra = (
            f"neg_type={meta.get('neg_type')}"
            if label == "negative"
            else f"true={meta.get('n_rows', '?')}x{meta.get('n_cols', '?')}"
        )
        print(
            f"{filename:28s} | {label:8s} | cands={len(detector.candidates):2d} | "
            f"max_reg={max_reg:.3f} | sel_reg={sel_reg:.3f} | found={res.found} | {extra}"
        )

    print("\n=== Distribution Summary (max regularity per image) ===")
    summarize(pos_max_regs, "Positives")
    summarize(neg_max_regs, "Negatives")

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
