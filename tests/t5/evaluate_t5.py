import csv
import json
import statistics
import sys
import time
from pathlib import Path
import cv2 as cv
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from common.config import AR_CFG
from common.models import StageTimings, TrackerState, TrackingResult, WordResult
from t5.ar_overlay import AROverlayRenderer
from t5.status_bar import draw_status_bar


def evaluate_t5_suite(
    samples_dir: Path = ROOT / "data" / "t5_samples",
    out_dir: Path = ROOT / "imgs" / "tests" / "t5" / "suite",
) -> None:
    gt_path = samples_dir / "ground_truth.json"
    if not gt_path.exists():
        raise FileNotFoundError(f"Missing {gt_path}. Run tests/t5/generate_t5_samples.py first.")

    gt = json.loads(gt_path.read_text(encoding="utf-8"))
    out_dir.mkdir(parents=True, exist_ok=True)

    rows_csv: list[dict] = []
    print(f"{'case':28s} {'grid':6s} {'reproj':>8s} {'cache':>6s} {'occ_leak':>9s} {'ms':>6s} {'status'}")

    failures = 0
    for img_name, meta in sorted(gt.items()):
        frame = cv.imread(str(samples_dir / img_name))
        assert frame is not None, f"Failed to read {img_name}"

        corners = np.array(meta["corners_xy"], dtype=np.float32)
        words = [
            WordResult(
                word=m["word"],
                found=m["found"],
                path=[tuple(c) for c in m["cells"]],
                uncertain=m["uncertain"],
            )
            for m in meta["word_matches"]
        ]
        occ_mode = meta["occ_mode"]
        occ_input = None
        occ_gt = None
        if meta["occ_file"]:
            occ_img = cv.imread(str(samples_dir / meta["occ_file"]), cv.IMREAD_GRAYSCALE)
            if occ_mode in ("full", "warped"):
                occ_input = occ_img
                occ_gt = occ_img if occ_mode == "full" else None
            elif occ_mode == "fallback":
                occ_gt = occ_img

        tracking = TrackingResult(state=TrackerState.TRACK, corners_original=corners)
        grid_shape = (meta["rows"], meta["cols"])

        renderer = AROverlayRenderer(AR_CFG)
        renderer.render(frame, tracking, words, grid_shape=grid_shape, occlusion_mask=occ_input, in_place=False)

        t0 = time.perf_counter()
        out = renderer.render(frame, tracking, words, grid_shape=grid_shape, occlusion_mask=occ_input, in_place=False)
        t5_ms = (time.perf_counter() - t0) * 1000.0
        stats = renderer.last_stats

        occ_leak = 0
        if occ_mode == "full" and occ_gt is not None:
            occ_leak = int(np.count_nonzero(np.any(out[occ_gt > 0] != frame[occ_gt > 0], axis=1)))
        elif occ_mode == "fallback" and occ_gt is not None:
            total_occ = max(1, int(np.count_nonzero(occ_gt > 0)))
            modified_occ = int(np.count_nonzero(np.any(out[occ_gt > 0] != frame[occ_gt > 0], axis=1)))
            occ_leak = modified_occ if (modified_occ / total_occ) > 0.10 else 0

        has_found = any(w.found for w in words)
        cache_ok = stats.overlay_cache_hit if has_found else True
        ok = (stats.reprojection_error_px < 1.0) and cache_ok and (occ_leak == 0)
        if not ok:
            failures += 1

        vis = draw_status_bar(
            out, words, TrackerState.TRACK, 30.0, 30.0, StageTimings(t5_ms=t5_ms),
            debug_mode=(img_name.startswith("07_")), stats=stats,
        )
        cv.imwrite(str(out_dir / f"{Path(img_name).stem}_result.png"), vis)

        print(
            f"{Path(img_name).stem:28s} {meta['rows']}x{meta['cols']:<3d} "
            f"{stats.reprojection_error_px:6.3f}px {str(cache_ok):>6s} "
            f"{occ_leak:9d} {t5_ms:6.2f} {'OK' if ok else 'FAIL'}"
        )
        rows_csv.append({
            "case": Path(img_name).stem,
            "grid": f"{meta['rows']}x{meta['cols']}",
            "occ_mode": occ_mode,
            "reproj_px": round(stats.reprojection_error_px, 4),
            "cache_hit": cache_ok,
            "occ_leak_px": occ_leak,
            "render_ms": round(t5_ms, 3),
            "status": "OK" if ok else "FAIL",
        })

    rng = np.random.default_rng(0)
    base_quad = np.array([[340, 100], [920, 120], [960, 620], [310, 595]], dtype=np.float32)
    frame = np.full((720, 1280, 3), 240, dtype=np.uint8)
    words = [WordResult("CAMERA", True, (4, 0), (0, 1), [(4, c) for c in range(6)])]
    renderer = AROverlayRenderer(AR_CFG)
    raw_errs, smooth_errs = [], []
    for _ in range(30):
        noisy = base_quad + rng.normal(0.0, 3.0, (4, 2)).astype(np.float32)
        renderer.render(frame, TrackingResult(TrackerState.TRACK, corners_original=noisy), words, grid_shape=(10, 10))
        raw_errs.append(float(np.linalg.norm(noisy - base_quad, axis=1).mean()))
        smooth_errs.append(float(np.linalg.norm(renderer.smoother._corners - base_quad, axis=1).mean()))
    jitter_ok = statistics.mean(smooth_errs) < statistics.mean(raw_errs)

    jumped = base_quad + 60.0
    renderer.render(frame, TrackingResult(TrackerState.TRACK, corners_original=jumped), words, grid_shape=(10, 10))
    snap_ok = renderer.last_stats.reprojection_error_px < 1.0

    renderer.render(frame, TrackingResult(TrackerState.LOST), words, grid_shape=(10, 10))
    reset_ok = renderer.smoother._corners is None

    print(
        f"\nTemporal Pose Check -> raw_jitter={statistics.mean(raw_errs):.2f}px "
        f"smoothed={statistics.mean(smooth_errs):.2f}px (damped={jitter_ok}) | "
        f"jump_snap={snap_ok} | lost_reset={reset_ok}"
    )

    with (out_dir / "summary.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows_csv[0].keys()))
        w.writeheader()
        w.writerows(rows_csv)

    if failures or not (jitter_ok and snap_ok and reset_ok):
        sys.exit(1)
    print(f"All {len(rows_csv)} cases + temporal checks PASSED. Outputs saved to '{out_dir}'.")


if __name__ == "__main__":
    evaluate_t5_suite()