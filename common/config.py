# This file contains the shared configuration settings of the project,
# such as video dimensions, preprocessing parameters, detection thresholds,
# and tracking settings. Its purpose is to keep all adjustable values
# in one place, making them easy to manage and modify.
from dataclasses import dataclass, field
from pathlib import Path

# --- Paths ---
BASE_DIR = Path(__file__).resolve().parent.parent
IMGS_DIR = BASE_DIR / "imgs"
SNAPSHOTS_DIR = IMGS_DIR / "snapshots"
BENCHMARKS_DIR = BASE_DIR / "benchmarks"

VIDEOSOURCE_DIR = [
    "0",                        # 0: Default webcam
    str(IMGS_DIR),              # 1: Image folder
    str(IMGS_DIR / "1_solution.png"),  # 2: Single image
    str(IMGS_DIR / "2_solution.jpg"),  # 2: Single image
]

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp"}


@dataclass(frozen=True)
class VideoConfig:
    width: int = 1280
    height: int = 720
    mirror: bool = False
    buffer_size: int = 1
    hold_on_end: bool = True


@dataclass(frozen=True)
class PreprocessConfig:
    detect_width: int = 640 # frame downscaled to this width for detection, might add one for height but didn't see the need for it yet.
    # Denoising: "none" | "gaussian" | "median" | "bilateral"
    denoise_method: str = "gaussian"
    gaussian_ksize: int = 5
    median_ksize: int = 5
    bilateral_d: int = 5
    bilateral_sigma_color: float = 50.0
    bilateral_sigma_space: float = 50.0
    # Thresholding: "otsu" | "adaptive_gaussian" | "adaptive_mean" | "clahe_adaptive" | "bg_norm_adaptive"
    threshold_method: str = "adaptive_gaussian"
    adaptive_block_size: int = 21
    adaptive_c: int = 10
    clahe_clip_limit: float = 2.0
    clahe_tile_grid: tuple[int, int] = (8, 8)
    bg_norm_ksize: int = 31
    blur_threshold: float = 100.0

# for unit tests
@dataclass(frozen=True)
class BenchmarkConfig:
    runs: int = 20
    gaussian_noise_sigma: float = 20.0
    salt_pepper_prob: float = 0.02
    uneven_lighting_strength: float = 0.6
    motion_blur_kernels: tuple[int, ...] = (5, 9, 15, 21)
    motion_blur_angle: float = 15.0


@dataclass(frozen=True)
class KeyBindings:
    quit_keys: tuple[int, ...] = (27, ord("q"))  # ESC or q
    pause: int = ord(" ")
    restart: int = ord("r")
    snapshot: int = ord("s")
    debug: int = ord("d")

@dataclass(frozen=True)
class UIConfig:
    window_name: str = "AR Word Search Solver"
    fps_window_size: int = 60
    toast_duration_sec: float = 1.0
    debug_inset_size: tuple[int, int] = (1280, 720)
    keys: KeyBindings = field(default_factory=KeyBindings)


@dataclass(frozen=True)
class PipelineConfig:
    target_median_fps: float = 15.0
    grid_min_size: int = 8
    grid_max_size: int = 16


# Default active instances (edit values above to change behavior project-wide)
VIDEO_CFG = VideoConfig()
PREPROCESS_CFG = PreprocessConfig()
BENCHMARK_CFG = BenchmarkConfig()
UI_CFG = UIConfig()
PIPELINE_CFG = PipelineConfig()

# T2 — Grid Detection
GRID_MIN_ROWS = 8
GRID_MAX_ROWS = 16
GRID_MIN_COLS = 8
GRID_MAX_COLS = 16

DETECTION_MAX_SIDE = 640       
MIN_CONTOUR_AREA_RATIO = 0.02    
POLYGON_APPROX_EPSILON = 0.02    
PROVISIONAL_WARP_SIDE = 400     
SCORING_INNER_MARGIN = 0.03       
MIN_PERIODICITY_STRENGTH = 0.5    

WARP_CELL_PX = 48



# =============================================================================
# T4 - Tracking & Robustness  (APPEND-ONLY: paste this block as-is at the very
# bottom of common/config.py)
# =============================================================================
from dataclasses import dataclass
from typing import Tuple


@dataclass(frozen=True)
class TrackingConfig:
    """All T4 constants in one place.

    The whole set (tracker + state machine + stabilizer) is declared at once so
    that this shared file does not need to be edited again by T4.
    """

    # ---- Tracking image preprocessing (applied to packet.gray, width 640) ----
    normalize_exposure: bool = True        # global mean/std normalization (sudden exposure changes)
    normalize_target_std: float = 48.0
    use_clahe: bool = True                 # local contrast normalization (uneven light / shadows)
    clahe_clip: float = 2.0
    clahe_grid: Tuple[int, int] = (8, 8)

    # ---- Feature selection (goodFeaturesToTrack) ----
    max_features: int = 300
    min_init_points: int = 40              # minimum number of points required to start tracking
    feature_quality: float = 0.01
    min_feature_distance: int = 8          # px, on the downscaled image
    feature_block_size: int = 7
    mask_margin_px: int = 6                # shrink the grid mask to avoid the paper edge / background

    # ---- Lucas-Kanade optical flow ----
    lk_win_size: Tuple[int, int] = (21, 21)
    lk_max_level: int = 3
    lk_max_iter: int = 20
    lk_eps: float = 0.03
    fb_max_error: float = 1.5              # forward-backward consistency check (downscaled px)

    # ---- RANSAC / homography ----
    ransac_thresh_px: float = 3.0          # downscaled px
    ransac_max_iters: int = 500
    ransac_confidence: float = 0.995
    min_homography_points: int = 12

    # ---- Quality gates -> needs_redetection ----
    min_inliers: int = 25
    min_inlier_ratio: float = 0.30         # tolerates ~25% occlusion with a safety margin
    max_reproj_error_px: float = 4.0       # full-resolution px (1280x720)
    min_coverage: float = 0.25             # convex-hull area of inliers / quad area

    # ---- Feature replenishment ----
    replenish_below: int = 150
    replenish_interval: int = 3            # minimum frames between two replenishments
    occlusion_exclusion_radius_px: int = 24  # no new features near recently rejected points (downscaled px)
    occlusion_memory_frames: int = 30      # how long a rejected point keeps its area excluded

    # ---- Geometric sanity checks on the tracked quad (full-resolution frame) ----
    min_area_ratio: float = 0.01           # quad area / frame area
    max_area_ratio: float = 2.0
    max_area_change: float = 1.6           # max frame-to-frame area ratio
    max_edge_ratio: float = 3.5            # max ratio between opposite edges (tilt limit)
    min_edge_px: float = 30.0
    max_offscreen_ratio: float = 0.5       # how far corners may leave the frame (fraction of its size)

    # ---- State machine / temporal stabilizer (used by later T4 files) ----
    blur_threshold: float = PREPROCESS_CFG.blur_threshold
    stable_motion_px: float = 2.0          # mean corner displacement between frames (full-res px)
    stable_frames_required: int = 5
    lock_timeout_frames: int = 60
    read_timeout_frames: int = 150         # READ without settled letters -> LOST -> SEARCH
    vote_window: int = 7
    vote_min_frames: int = 3
    swap_cell_diff_ratio: float = 0.40     # fraction of differing cells that signals a new sheet
    swap_confirm_frames: int = 3

    # ---- Re-anchoring (cancel accumulated LK drift with a fresh T2 detection) ----
    reanchor_interval_frames: int = 90     # re-run T2 at least this often while tracking
    reanchor_rotation_deg: float = 45.0    # ... or when the sheet rotated this much since the last anchor
    reanchor_cooldown_frames: int = 15     # min frames between two T2 attempts (success or failure);
                                           # bounds the T2 share to ~1/15 even if T2 keeps failing


TRACKING_CFG = TrackingConfig()