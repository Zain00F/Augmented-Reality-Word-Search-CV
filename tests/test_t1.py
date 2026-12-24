import atexit
from dataclasses import replace
from datetime import datetime
import json
import os
from pathlib import Path
import statistics
import time
import cv2 as cv
import numpy as np
import pytest

from common.config import BENCHMARKS_DIR, PREPROCESS_CFG, VIDEO_CFG
from t1.benchmarks import (
    benchmark_denoise_letter_impact,
    benchmark_denoise_methods,
    benchmark_motion_blur,
    benchmark_threshold_methods,
    export_json,
)
from t1.preprocess import Preprocessor
from t1.video_capture import Video

TARGET_IMAGE_PATH: str | None = "imgs/2.jpg"
OUTPUT_DIR = Path("imgs/tests/t1.2")
JSON_OUTPUT_PATH = BENCHMARKS_DIR / "t1_test_results.json"

_T1_REPORT: dict = {
    "task": "T1_video_and_preprocessing",
    "timestamp": datetime.now().isoformat(timespec="seconds"),
    "source": None,
    "tests": {},
    "benchmarks": {
        "preprocessor_combos": [],
        "denoise_gaussian": [],
        "denoise_salt_pepper": [],
        "denoise_letter_impact": [],
        "threshold_uneven_lighting": [],
        "motion_blur_degradation": [],
        "latency_720p": {},
    },
}


def _flush_t1_json() -> None:
    if not _T1_REPORT["tests"]:
        return
    passed = sum(1 for v in _T1_REPORT["tests"].values() if v.get("passed"))
    total = len(_T1_REPORT["tests"])
    _T1_REPORT["summary"] = {
        "total_tests": total,
        "passed_tests": passed,
        "failed_tests": total - passed,
        "all_passed": passed == total,
    }
    export_json(JSON_OUTPUT_PATH, _T1_REPORT)


atexit.register(_flush_t1_json)


def _record_test(name: str, passed: bool, **metrics) -> None:
    _T1_REPORT["tests"][name] = {"passed": passed, **metrics}


def save_annotated_image(
    img: np.ndarray,
    filename: str,
    title: str,
    details: list[str] | None = None,
) -> Path:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    vis = cv.cvtColor(img, cv.COLOR_GRAY2BGR) if img.ndim == 2 else img.copy()
    lines = [title] + (details or [])
    line_h = 22
    banner_h = 12 + len(lines) * line_h

    min_w = 520
    if vis.shape[1] < min_w:
        vis = cv.copyMakeBorder(vis, 0, 0, 0, min_w - vis.shape[1], cv.BORDER_CONSTANT, value=(30, 30, 30))

    canvas = np.zeros((vis.shape[0] + banner_h, vis.shape[1], 3), dtype=np.uint8)
    canvas[:banner_h, :] = (20, 20, 20)
    canvas[banner_h:, :] = vis

    for idx, text in enumerate(lines):
        y = 22 + idx * line_h
        color = (0, 255, 0) if idx == 0 else (210, 240, 210)
        scale = 0.58 if idx == 0 else 0.50
        thickness = 2 if idx == 0 else 1
        cv.putText(canvas, text, (10, y), cv.FONT_HERSHEY_SIMPLEX, scale, color, thickness, cv.LINE_AA)

    out_path = OUTPUT_DIR / filename
    cv.imwrite(str(out_path), canvas)
    return out_path


def make_synthetic_wordsearch(width: int = 640, height: int = 480, grid_n: int = 8) -> np.ndarray:
    img = np.full((height, width, 3), 240, dtype=np.uint8)
    x0, y0, size = 140, 60, 360
    cv.rectangle(img, (x0, y0), (x0 + size, y0 + size), (20, 20, 20), 4)

    letters = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    step = size // grid_n
    for r in range(grid_n):
        for c in range(grid_n):
            ch = letters[(r * grid_n + c) % len(letters)]
            org = (x0 + c * step + 12, y0 + (r + 1) * step - 12)
            cv.putText(img, ch, org, cv.FONT_HERSHEY_SIMPLEX, 0.8, (25, 25, 25), 2, cv.LINE_AA)
    return img


def load_chosen_image() -> tuple[np.ndarray, str]:
    chosen = os.getenv("T1_TEST_IMAGE") or TARGET_IMAGE_PATH
    if chosen:
        path = Path(chosen)
        if not path.exists():
            raise FileNotFoundError(f"Chosen test image not found: {path.resolve()}")
        img = cv.imread(str(path))
        if img is None:
            raise ValueError(f"Failed to decode image file: {path.resolve()}")
        return img, path.name
    return make_synthetic_wordsearch(), "synthetic_wordsearch.png"


@pytest.fixture(scope="module")
def sample_info() -> tuple[np.ndarray, str]:
    bgr, source_name = load_chosen_image()
    _T1_REPORT["source"] = {
        "name": source_name,
        "width": int(bgr.shape[1]),
        "height": int(bgr.shape[0]),
    }
    save_annotated_image(
        bgr,
        "00_input_source.png",
        f"Source: {source_name}",
        [f"Resolution: {bgr.shape[1]}x{bgr.shape[0]}"],
    )
    return bgr, source_name


@pytest.fixture(scope="module")
def sample_bgr(sample_info: tuple[np.ndarray, str]) -> np.ndarray:
    return sample_info[0]


@pytest.fixture(scope="module")
def sample_gray(sample_bgr: np.ndarray) -> np.ndarray:
    return cv.cvtColor(sample_bgr, cv.COLOR_BGR2GRAY)


@pytest.fixture(scope="module")
def is_custom_image(sample_info: tuple[np.ndarray, str]) -> bool:
    return sample_info[1] != "synthetic_wordsearch.png"


def test_video_single_image_and_restart(tmp_path: Path, sample_bgr: np.ndarray) -> None:
    img_path = tmp_path / "sheet.png"
    cv.imwrite(str(img_path), sample_bgr)

    with Video(str(img_path), VIDEO_CFG) as src:
        assert src.is_single_image
        frames_first = list(src)
        assert len(frames_first) == 1
        assert list(src) == []

        src.restart()
        frames_second = list(src)
        assert len(frames_second) == 1
        assert frames_second[0].shape == sample_bgr.shape

    _record_test("video_single_image_and_restart", True, frames_read=1, restart_ok=True)


def test_video_folder_and_restart(tmp_path: Path, sample_bgr: np.ndarray) -> None:
    for i in range(3):
        cv.imwrite(str(tmp_path / f"img_{i:02d}.png"), sample_bgr)

    with Video(str(tmp_path), VIDEO_CFG) as src:
        assert not src.is_single_image
        assert len(list(src)) == 3
        src.restart()
        assert len(list(src)) == 3

    _record_test("video_folder_and_restart", True, frames_read=3, restart_ok=True)


def test_video_file_read_and_restart(tmp_path: Path) -> None:
    vid_path = tmp_path / "clip.avi"
    writer = cv.VideoWriter(str(vid_path), cv.VideoWriter_fourcc(*"MJPG"), 15.0, (320, 240))
    for i in range(5):
        frame = np.full((240, 320, 3), 40 * i, dtype=np.uint8)
        writer.write(frame)
    writer.release()

    with Video(str(vid_path), VIDEO_CFG) as src:
        assert not src.is_single_image
        first = list(src)
        assert len(first) == 5
        src.restart()
        second = list(src)
        assert len(second) == 5

    _record_test("video_file_read_and_restart", True, frames_read=5, restart_ok=True)


def test_video_invalid_source_raises() -> None:
    with pytest.raises(ValueError):
        Video("non_existent_path_12345.mp4", VIDEO_CFG)
    _record_test("video_invalid_source_raises", True)


@pytest.mark.parametrize("denoise", ["none", "gaussian", "median", "bilateral"])
@pytest.mark.parametrize(
    "thresh", ["otsu", "adaptive_gaussian", "adaptive_mean", "clahe_adaptive", "bg_norm_adaptive"]
)
def test_preprocessor_contract(
    sample_info: tuple[np.ndarray, str], denoise: str, thresh: str
) -> None:
    sample_bgr, source_name = sample_info
    detect_w = min(640, sample_bgr.shape[1])
    cfg = replace(
        PREPROCESS_CFG,
        detect_width=detect_w,
        denoise_method=denoise,
        threshold_method=thresh,
    )
    prep = Preprocessor(cfg)
    t0 = time.perf_counter()
    packet = prep.process(sample_bgr)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    denoised_bgr = cv.cvtColor(packet.denoised, cv.COLOR_GRAY2BGR)
    binary_bgr = cv.cvtColor(packet.binary, cv.COLOR_GRAY2BGR)
    combined = np.hstack([denoised_bgr, binary_bgr])

    save_annotated_image(
        combined,
        f"combo_{denoise}__{thresh}.png",
        f"Denoise: {denoise} | Threshold: {thresh}",
        [
            f"Source: {source_name} | Scale: {packet.scale_factor:.2f} ({packet.gray.shape[1]}x{packet.gray.shape[0]})",
            f"Blur score (Laplacian var): {packet.blur_score:.1f} | Left: denoised, Right: binary",
        ],
    )

    assert packet.full_bgr.shape == sample_bgr.shape
    assert packet.downscaled_bgr.shape[1] == detect_w
    assert packet.scale_factor == pytest.approx(detect_w / sample_bgr.shape[1])
    assert packet.binary.shape == packet.gray.shape
    assert set(np.unique(packet.binary)).issubset({0, 255})
    assert packet.blur_score > 0.0

    _T1_REPORT["benchmarks"]["preprocessor_combos"].append(
        {
            "denoise": denoise,
            "threshold": thresh,
            "scale_factor": round(float(packet.scale_factor), 4),
            "blur_score": round(float(packet.blur_score), 2),
            "process_ms": round(elapsed_ms, 3),
        }
    )
    _record_test(
        "preprocessor_contract_all_20_combos",
        True,
        combos_verified=len(_T1_REPORT["benchmarks"]["preprocessor_combos"]),
    )


def _save_benchmark_images(rows: list[dict], prefix: str, source_name: str) -> None:
    for idx, row in enumerate(rows):
        label_parts = [f"{k}={v}" for k, v in row.items() if not isinstance(v, np.ndarray)]
        for key, val in row.items():
            if isinstance(val, np.ndarray):
                tag = row.get("filter") or row.get("threshold") or row.get("kernel") or idx
                save_annotated_image(
                    val,
                    f"{prefix}_{tag}_{key}.png",
                    f"{prefix} | {tag} ({key})",
                    [f"Source: {source_name}", " | ".join(label_parts)],
                )


def _strip_arrays(rows: list[dict]) -> list[dict]:
    return [{k: v for k, v in r.items() if not isinstance(v, np.ndarray)} for r in rows]


def test_compare_denoise_filters_gaussian_and_sp(
    sample_info: tuple[np.ndarray, str], sample_gray: np.ndarray, is_custom_image: bool
) -> None:
    _, source_name = sample_info
    g_rows = benchmark_denoise_methods(sample_gray, noise_type="gaussian")
    sp_rows = benchmark_denoise_methods(sample_gray, noise_type="salt_pepper")

    _save_benchmark_images(g_rows, "bench_denoise_gaussian", source_name)
    _save_benchmark_images(sp_rows, "bench_denoise_sp", source_name)

    g_clean = _strip_arrays(g_rows)
    sp_clean = _strip_arrays(sp_rows)
    _T1_REPORT["benchmarks"]["denoise_gaussian"] = g_clean
    _T1_REPORT["benchmarks"]["denoise_salt_pepper"] = sp_clean

    if not is_custom_image:
        g_by_name = {r["filter"]: r for r in g_clean}
        sp_by_name = {r["filter"]: r for r in sp_clean}
        for name in ("gaussian", "median", "bilateral"):
            assert g_by_name[name]["psnr_db"] > g_by_name["none"]["psnr_db"]
        assert sp_by_name["median"]["psnr_db"] > sp_by_name["gaussian"]["psnr_db"]

    best_g = max(g_clean, key=lambda r: r["psnr_db"])["filter"]
    best_sp = max(sp_clean, key=lambda r: r["psnr_db"])["filter"]
    _record_test("compare_denoise_filters", True, best_gaussian=best_g, best_salt_pepper=best_sp)


def test_t1_denoise_impact_on_letter_reading() -> None:
    """PDF T1 requirement: measure how Gaussian/Median/Bilateral affect T3 letter reading."""
    grid_sample = Path("data/t5_samples/01_upright_10x10.png")
    bgr = cv.imread(str(grid_sample)) if grid_sample.exists() else make_synthetic_wordsearch()
    assert bgr is not None

    g_impact = benchmark_denoise_letter_impact(bgr, noise_type="gaussian")
    sp_impact = benchmark_denoise_letter_impact(bgr, noise_type="salt_pepper")
    assert len(g_impact) == 4 and len(sp_impact) == 4

    _T1_REPORT["benchmarks"]["denoise_letter_impact"] = g_impact + sp_impact
    best_g = max(g_impact, key=lambda r: r["letter_accuracy"])
    best_sp = max(sp_impact, key=lambda r: r["letter_accuracy"])
    assert best_g["letter_accuracy"] >= 0.80
    assert best_sp["letter_accuracy"] >= 0.80

    _record_test(
        "denoise_impact_on_letter_reading",
        True,
        best_gaussian_filter=best_g["filter"],
        best_gaussian_acc=best_g["letter_accuracy"],
        best_sp_filter=best_sp["filter"],
        best_sp_acc=best_sp["letter_accuracy"],
    )


def test_compare_thresholding_under_uneven_lighting(
    sample_info: tuple[np.ndarray, str], sample_gray: np.ndarray, is_custom_image: bool
) -> None:
    _, source_name = sample_info
    rows = benchmark_threshold_methods(sample_gray)
    _save_benchmark_images(rows, "bench_threshold_lighting", source_name)

    clean_rows = _strip_arrays(rows)
    _T1_REPORT["benchmarks"]["threshold_uneven_lighting"] = clean_rows

    if not is_custom_image:
        by_name = {r["threshold"]: r for r in clean_rows}
        assert by_name["adaptive_gaussian"]["stroke_iou"] > by_name["otsu"]["stroke_iou"]
        assert by_name["bg_norm_adaptive"]["stroke_iou"] > by_name["otsu"]["stroke_iou"]

    best = max(clean_rows, key=lambda r: r["stroke_iou"])
    _record_test(
        "compare_thresholding_uneven_lighting",
        True,
        best_method=best["threshold"],
        best_stroke_iou=best["stroke_iou"],
    )


def test_motion_blur_degrades_blur_score(
    sample_info: tuple[np.ndarray, str], sample_gray: np.ndarray
) -> None:
    _, source_name = sample_info
    rows = benchmark_motion_blur(sample_gray)
    _save_benchmark_images(rows, "bench_motion_blur", source_name)

    clean_rows = _strip_arrays(rows)
    _T1_REPORT["benchmarks"]["motion_blur_degradation"] = clean_rows
    assert clean_rows[-1]["blur_score"] < clean_rows[0]["blur_score"] * 0.5

    _record_test(
        "motion_blur_degrades_blur_score",
        True,
        clean_blur_score=clean_rows[0]["blur_score"],
        max_kernel_blur_score=clean_rows[-1]["blur_score"],
    )


def test_t1_preprocess_latency_720p() -> None:
    frame_720p = make_synthetic_wordsearch(width=1280, height=720, grid_n=10)
    prep = Preprocessor(PREPROCESS_CFG)
    prep.process(frame_720p)

    latencies_ms: list[float] = []
    for _ in range(50):
        t0 = time.perf_counter()
        prep.process(frame_720p)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    s = sorted(latencies_ms)
    med_ms = statistics.median(s)
    p95_ms = s[int(0.95 * (len(s) - 1))]
    max_ms = s[-1]
    assert med_ms < 10.0

    stats = {
        "resolution": "1280x720",
        "runs": len(s),
        "median_ms": round(med_ms, 3),
        "p95_ms": round(p95_ms, 3),
        "max_ms": round(max_ms, 3),
        "implied_fps": round(1000.0 / max(med_ms, 1e-6), 1),
    }
    _T1_REPORT["benchmarks"]["latency_720p"] = stats
    _record_test("preprocess_latency_720p", True, **stats)