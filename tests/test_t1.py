from dataclasses import replace
import os
from pathlib import Path
import cv2 as cv
import numpy as np
import pytest

from common.config import PREPROCESS_CFG, VIDEO_CFG
from t1.benchmarks import (
    benchmark_denoise_methods,
    benchmark_motion_blur,
    benchmark_threshold_methods,
)
from t1.preprocess import Preprocessor
from t1.video_capture import Video

# ============================================================================
# CONFIGURATION: Set this to your chosen image path (e.g. "data/sample.jpg"),
# or set the T1_TEST_IMAGE env var. Leave as None to use the synthetic grid.
# ============================================================================
TARGET_IMAGE_PATH: str | None = "imgs/2.jpg"
OUTPUT_DIR = Path("imgs/tests/t1.2")

# TARGET_IMAGE_PATH: str | None = "data/t2_samples/example_1.png"
# OUTPUT_DIR = Path("data/t1_evidence")



def save_annotated_image(
    img: np.ndarray,
    filename: str,
    title: str,
    details: list[str] | None = None,
) -> Path:
    """Saves an image to imgs/tests/t1 with a top banner containing test details."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    if img.ndim == 2:
        vis = cv.cvtColor(img, cv.COLOR_GRAY2BGR)
    else:
        vis = img.copy()

    lines = [title] + (details or [])
    line_h = 22
    banner_h = 12 + len(lines) * line_h

    # Ensure minimum width so text never clips on small test images
    min_w = 520
    if vis.shape[1] < min_w:
        pad_right = min_w - vis.shape[1]
        vis = cv.copyMakeBorder(vis, 0, 0, 0, pad_right, cv.BORDER_CONSTANT, value=(30, 30, 30))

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
    """Generates a clean synthetic printed word-search frame (BGR)."""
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
    """Loads TARGET_IMAGE_PATH (or T1_TEST_IMAGE), falling back to synthetic image."""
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


# --- Video source tests ---
def test_video_single_image_and_restart(tmp_path: Path, sample_bgr: np.ndarray) -> None:
    img_path = tmp_path / "sheet.png"
    cv.imwrite(str(img_path), sample_bgr)

    with Video(str(img_path), VIDEO_CFG) as src:
        assert src.is_single_image
        frames_first = list(src)
        assert len(frames_first) == 1
        assert list(src) == []          # Exhausted until restarted

        src.restart()
        frames_second = list(src)
        assert len(frames_second) == 1
        assert frames_second[0].shape == sample_bgr.shape


def test_video_folder_and_restart(tmp_path: Path, sample_bgr: np.ndarray) -> None:
    for i in range(3):
        cv.imwrite(str(tmp_path / f"img_{i:02d}.png"), sample_bgr)

    with Video(str(tmp_path), VIDEO_CFG) as src:
        assert not src.is_single_image
        assert len(list(src)) == 3
        src.restart()
        assert len(list(src)) == 3


def test_video_invalid_source_raises() -> None:
    with pytest.raises(ValueError):
        Video("non_existent_path_12345.mp4", VIDEO_CFG)


# --- Preprocessor contract & visual dump tests ---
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
    packet = prep.process(sample_bgr)

    # Save side-by-side [Denoised | Binary] with metadata banner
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


# --- Algorithm comparison tests ---
def _save_benchmark_images(rows: list[dict], prefix: str, source_name: str) -> None:
    """Saves any image arrays attached to benchmark row dicts (e.g. 'image', 'denoised', 'binary')."""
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


def test_compare_denoise_filters_gaussian_and_sp(
    sample_info: tuple[np.ndarray, str], sample_gray: np.ndarray, is_custom_image: bool
) -> None:
    _, source_name = sample_info
    g_rows = benchmark_denoise_methods(sample_gray, noise_type="gaussian")
    sp_rows = benchmark_denoise_methods(sample_gray, noise_type="salt_pepper")

    _save_benchmark_images(g_rows, "bench_denoise_gaussian", source_name)
    _save_benchmark_images(sp_rows, "bench_denoise_sp", source_name)

    print("\n--- Denoise Comparison (Gaussian Noise) ---")
    for r in g_rows:
        print({k: v for k, v in r.items() if not isinstance(v, np.ndarray)})
    print("\n--- Denoise Comparison (Salt & Pepper Noise) ---")
    for r in sp_rows:
        print({k: v for k, v in r.items() if not isinstance(v, np.ndarray)})

    if not is_custom_image:
        g_by_name = {r["filter"]: r for r in g_rows}
        sp_by_name = {r["filter"]: r for r in sp_rows}
        for name in ("gaussian", "median", "bilateral"):
            assert g_by_name[name]["psnr_db"] > g_by_name["none"]["psnr_db"]
        assert sp_by_name["median"]["psnr_db"] > sp_by_name["gaussian"]["psnr_db"]


def test_compare_thresholding_under_uneven_lighting(
    sample_info: tuple[np.ndarray, str], sample_gray: np.ndarray, is_custom_image: bool
) -> None:
    _, source_name = sample_info
    rows = benchmark_threshold_methods(sample_gray)
    _save_benchmark_images(rows, "bench_threshold_lighting", source_name)

    print("\n--- Thresholding Comparison (Uneven Lighting) ---")
    for r in rows:
        print({k: v for k, v in r.items() if not isinstance(v, np.ndarray)})

    if not is_custom_image:
        by_name = {r["threshold"]: r for r in rows}
        assert by_name["adaptive_gaussian"]["stroke_iou"] > by_name["otsu"]["stroke_iou"]
        assert by_name["bg_norm_adaptive"]["stroke_iou"] > by_name["otsu"]["stroke_iou"]


def test_motion_blur_degrades_blur_score(
    sample_info: tuple[np.ndarray, str], sample_gray: np.ndarray
) -> None:
    _, source_name = sample_info
    rows = benchmark_motion_blur(sample_gray)
    _save_benchmark_images(rows, "bench_motion_blur", source_name)

    print("\n--- Motion Blur Degradation ---")
    for r in rows:
        print({k: v for k, v in r.items() if not isinstance(v, np.ndarray)})

    assert rows[-1]["blur_score"] < rows[0]["blur_score"] * 0.5