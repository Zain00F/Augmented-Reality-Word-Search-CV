import csv
import json
import time
from dataclasses import replace
from datetime import datetime
from pathlib import Path
import cv2 as cv
import numpy as np

from common.config import BENCHMARK_CFG, BENCHMARKS_DIR, PREPROCESS_CFG, BenchmarkConfig
from t1.preprocess import Preprocessor


def add_gaussian_noise(gray: np.ndarray, sigma: float = 20.0, seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    noisy = gray.astype(np.float32) + rng.normal(0.0, sigma, gray.shape)
    return np.clip(noisy, 0, 255).astype(np.uint8)


def add_salt_pepper_noise(gray: np.ndarray, prob: float = 0.02, seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    out = gray.copy()
    r = rng.random(gray.shape)
    out[r < prob / 2] = 0
    out[r > 1.0 - prob / 2] = 255
    return out


def add_uneven_lighting(gray: np.ndarray, strength: float = 0.6) -> np.ndarray:
    h, w = gray.shape
    gx = np.linspace(1.0 - strength, 1.0 + strength * 0.2, w, dtype=np.float32)
    gy = np.linspace(1.0 - strength * 0.3, 1.0 + strength * 0.2, h, dtype=np.float32)
    mask = np.outer(gy, gx)
    return np.clip(gray.astype(np.float32) * mask, 0, 255).astype(np.uint8)


def add_motion_blur(gray: np.ndarray, kernel_size: int = 11, angle_deg: float = 15.0) -> np.ndarray:
    k = np.zeros((kernel_size, kernel_size), dtype=np.float32)
    k[kernel_size // 2, :] = 1.0
    rot = cv.getRotationMatrix2D((kernel_size / 2.0, kernel_size / 2.0), angle_deg, 1.0)
    k = cv.warpAffine(k, rot, (kernel_size, kernel_size))
    k /= k.sum() + 1e-8
    return cv.filter2D(gray, -1, k)


def binary_iou(pred: np.ndarray, target: np.ndarray) -> float:
    p = pred > 0
    t = target > 0
    inter = int(np.logical_and(p, t).sum())
    union = int(np.logical_or(p, t).sum())
    return inter / union if union > 0 else 1.0


def benchmark_denoise_methods(
    clean_gray: np.ndarray,
    noise_type: str = "gaussian",
    cfg: BenchmarkConfig = BENCHMARK_CFG,
) -> list[dict]:
    noisy = (
        add_salt_pepper_noise(clean_gray, cfg.salt_pepper_prob)
        if noise_type == "salt_pepper"
        else add_gaussian_noise(clean_gray, cfg.gaussian_noise_sigma)
    )
    gt_binary = Preprocessor(replace(PREPROCESS_CFG, denoise_method="none")).threshold(clean_gray)

    rows = []
    for method in ("none", "gaussian", "median", "bilateral"):
        prep = Preprocessor(replace(PREPROCESS_CFG, denoise_method=method))
        t0 = time.perf_counter()
        out = noisy
        for _ in range(cfg.runs):
            out = prep.denoise(noisy)
        avg_ms = (time.perf_counter() - t0) * 1000.0 / cfg.runs
        pred_bin = prep.threshold(out)
        rows.append(
            {
                "noise": noise_type,
                "filter": method,
                "psnr_db": round(float(cv.PSNR(clean_gray, out)), 2),
                "stroke_iou": round(binary_iou(pred_bin, gt_binary), 4),
                "avg_ms": round(avg_ms, 3),
            }
        )
    return rows


def benchmark_denoise_letter_impact(
    clean_bgr: np.ndarray,
    noise_type: str = "gaussian",
    cfg: BenchmarkConfig = BENCHMARK_CFG,
) -> list[dict]:
    """Measures how each T1 denoise filter affects T3 letter-reading accuracy on a word-search grid."""
    from t2.grid_detector import GridDetector
    from t3_recognition.letter_reader import analyze
    from t3_recognition.template_matcher import TemplateMatcher

    det = GridDetector()
    matcher = TemplateMatcher()
    clean_pkt = Preprocessor(replace(PREPROCESS_CFG, denoise_method="none")).process(clean_bgr)
    clean_grid = det.detect(clean_pkt)
    if not clean_grid.found:
        return []
    clean_out = analyze(clean_grid, [], tolerant=False, matcher=matcher)
    if clean_out is None:
        return []
    gt_letters = clean_out[0].letters
    rows_n, cols_n = len(gt_letters), len(gt_letters[0])
    total_cells = rows_n * cols_n

    clean_gray = cv.cvtColor(clean_bgr, cv.COLOR_BGR2GRAY)
    noisy_gray = (
        add_salt_pepper_noise(clean_gray, cfg.salt_pepper_prob)
        if noise_type == "salt_pepper"
        else add_gaussian_noise(clean_gray, cfg.gaussian_noise_sigma)
    )

    rows = []
    for method in ("none", "gaussian", "median", "bilateral"):
        prep = Preprocessor(replace(PREPROCESS_CFG, denoise_method=method))
        t0 = time.perf_counter()
        denoised = prep.denoise(noisy_gray)
        denoise_ms = (time.perf_counter() - t0) * 1000.0
        psnr_db = float(cv.PSNR(clean_gray, denoised))

        denoised_bgr = cv.cvtColor(denoised, cv.COLOR_GRAY2BGR)
        pkt = prep.process(denoised_bgr)
        g = det.detect(pkt)
        matched_cells = 0
        mean_conf = 0.0
        weak_cells = total_cells
        grid_found = bool(g.found and g.rows == rows_n and g.cols == cols_n)
        if grid_found:
            res = analyze(g, [], tolerant=False, matcher=matcher)
            if res is not None:
                lg = res[0]
                matched_cells = sum(
                    1 for r in range(rows_n) for c in range(cols_n) if lg.letters[r][c] == gt_letters[r][c]
                )
                confs = [float(lg.confidence[r][c]) for r in range(rows_n) for c in range(cols_n)]
                mean_conf = sum(confs) / max(1, len(confs))
                weak_cells = sum(
                    1
                    for r in range(rows_n)
                    for c in range(cols_n)
                    if lg.letters[r][c] == "?" or float(lg.confidence[r][c]) < 0.55
                )

        rows.append(
            {
                "noise": noise_type,
                "filter": method,
                "psnr_db": round(psnr_db, 2),
                "denoise_ms": round(denoise_ms, 3),
                "grid_found": grid_found,
                "matched_cells": matched_cells,
                "total_cells": total_cells,
                "letter_accuracy": round(matched_cells / max(1, total_cells), 4),
                "mean_confidence": round(mean_conf, 4),
                "weak_cells": weak_cells,
            }
        )
    return rows


def benchmark_threshold_methods(
    clean_gray: np.ndarray,
    cfg: BenchmarkConfig = BENCHMARK_CFG,
) -> list[dict]:
    uneven = add_uneven_lighting(clean_gray, cfg.uneven_lighting_strength)
    gt_binary = Preprocessor(replace(PREPROCESS_CFG, threshold_method="otsu")).threshold(clean_gray)

    methods = ("otsu", "adaptive_gaussian", "adaptive_mean", "clahe_adaptive", "bg_norm_adaptive")
    rows = []
    for method in methods:
        prep = Preprocessor(replace(PREPROCESS_CFG, threshold_method=method))
        t0 = time.perf_counter()
        mask = uneven
        for _ in range(cfg.runs):
            mask = prep.threshold(uneven)
        avg_ms = (time.perf_counter() - t0) * 1000.0 / cfg.runs
        rows.append(
            {
                "threshold": method,
                "stroke_iou": round(binary_iou(mask, gt_binary), 4),
                "avg_ms": round(avg_ms, 3),
            }
        )
    return rows


def benchmark_motion_blur(
    clean_gray: np.ndarray,
    cfg: BenchmarkConfig = BENCHMARK_CFG,
) -> list[dict]:
    gt_binary = Preprocessor(replace(PREPROCESS_CFG, denoise_method="none")).threshold(clean_gray)
    prep = Preprocessor(PREPROCESS_CFG)

    rows = [
        {
            "kernel_size": 0,
            "blur_score": round(float(cv.Laplacian(clean_gray, cv.CV_64F).var()), 2),
            "stroke_iou": 1.0,
        }
    ]
    for k in cfg.motion_blur_kernels:
        blurred = add_motion_blur(clean_gray, kernel_size=k, angle_deg=cfg.motion_blur_angle)
        mask = prep.threshold(prep.denoise(blurred))
        rows.append(
            {
                "kernel_size": k,
                "blur_score": round(float(cv.Laplacian(blurred, cv.CV_64F).var()), 2),
                "stroke_iou": round(binary_iou(mask, gt_binary), 4),
            }
        )
    return rows


def export_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def export_json(path: Path, payload: dict) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path


def run_all_benchmarks(image_path: str | Path, out_dir: Path = BENCHMARKS_DIR) -> Path:
    bgr = cv.imread(str(image_path))
    if bgr is None:
        raise FileNotFoundError(f"Could not read '{image_path}'")
    gray = cv.cvtColor(bgr, cv.COLOR_BGR2GRAY)

    filter_rows = benchmark_denoise_methods(gray, "gaussian") + benchmark_denoise_methods(gray, "salt_pepper")
    letter_impact_rows = (
        benchmark_denoise_letter_impact(bgr, "gaussian")
        + benchmark_denoise_letter_impact(bgr, "salt_pepper")
    )
    thresh_rows = benchmark_threshold_methods(gray)
    blur_rows = benchmark_motion_blur(gray)

    export_csv(out_dir / "t1_filter_comparison.csv", filter_rows)
    export_csv(out_dir / "t1_threshold_comparison.csv", thresh_rows)
    export_csv(out_dir / "t1_motion_blur.csv", blur_rows)

    return export_json(
        out_dir / "t1_benchmarks.json",
        {
            "task": "T1",
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "source_image": str(image_path),
            "resolution": [int(bgr.shape[1]), int(bgr.shape[0])],
            "denoise_comparison": filter_rows,
            "denoise_letter_reading_impact": letter_impact_rows,
            "threshold_uneven_lighting": thresh_rows,
            "motion_blur_degradation": blur_rows,
        },
    )