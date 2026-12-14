import csv
import time
from dataclasses import replace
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
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def run_all_benchmarks(image_path: str | Path, out_dir: Path = BENCHMARKS_DIR) -> None:
    gray = cv.imread(str(image_path), cv.IMREAD_GRAYSCALE)
    if gray is None:
        raise FileNotFoundError(f"Could not read '{image_path}'")

    filter_rows = benchmark_denoise_methods(gray, "gaussian") + benchmark_denoise_methods(gray, "salt_pepper")
    thresh_rows = benchmark_threshold_methods(gray)
    blur_rows = benchmark_motion_blur(gray)

    export_csv(out_dir / "t1_filter_comparison.csv", filter_rows)
    export_csv(out_dir / "t1_threshold_comparison.csv", thresh_rows)
    export_csv(out_dir / "t1_motion_blur.csv", blur_rows)