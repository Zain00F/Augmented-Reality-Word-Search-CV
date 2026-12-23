# This file contains the shared configuration settings of the project,
# such as video dimensions, preprocessing parameters, detection thresholds,
# and tracking settings. Its purpose is to keep all adjustable values
# in one place, making them easy to manage and modify.

from dataclasses import dataclass, field
from pathlib import Path


# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent
IMGS_DIR = BASE_DIR / "imgs"
SNAPSHOTS_DIR = IMGS_DIR / "snapshots"
BENCHMARKS_DIR = BASE_DIR / "benchmarks"
TEST_DIR = BASE_DIR / "data/t5_samples"

VIDEOSOURCE_DIR = [
    "0",         
    TEST_DIR,# 0: Default webcam
    str(IMGS_DIR),                        # 1: Image folder
    str(IMGS_DIR / "1_solution.png"),     # 2: Single image
    str(IMGS_DIR / "2_solution.jpg"),     # 3: Single image
]

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp"}


# ---------------------------------------------------------------------------
# T1 — Video configuration
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class VideoConfig:
    width: int = 1280
    height: int = 720
    mirror: bool = False
    buffer_size: int = 1
    hold_on_end: bool = True


# ---------------------------------------------------------------------------
# T1 — Preprocessing configuration
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class PreprocessConfig:
    detect_width: int = 640

    # Denoising: "none" | "gaussian" | "median" | "bilateral"
    denoise_method: str = "gaussian"
    gaussian_ksize: int = 5
    median_ksize: int = 5
    bilateral_d: int = 5
    bilateral_sigma_color: float = 50.0
    bilateral_sigma_space: float = 50.0

    # Thresholding:
    # "otsu" | "adaptive_gaussian" | "adaptive_mean"
    # | "clahe_adaptive" | "bg_norm_adaptive"
    threshold_method: str = "adaptive_gaussian"
    adaptive_block_size: int = 21
    adaptive_c: int = 10
    clahe_clip_limit: float = 2.0
    clahe_tile_grid: tuple[int, int] = (8, 8)
    bg_norm_ksize: int = 31
    blur_threshold: float = 100.0


# ---------------------------------------------------------------------------
# Benchmark configuration
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class BenchmarkConfig:
    runs: int = 20
    gaussian_noise_sigma: float = 20.0
    salt_pepper_prob: float = 0.02
    uneven_lighting_strength: float = 0.6
    motion_blur_kernels: tuple[int, ...] = (5, 9, 15, 21)
    motion_blur_angle: float = 15.0


# ---------------------------------------------------------------------------
# UI configuration
# ---------------------------------------------------------------------------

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


# ---------------------------------------------------------------------------
# Pipeline configuration
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class PipelineConfig:
    target_median_fps: float = 15.0
    grid_min_size: int = 8
    grid_max_size: int = 16


# ---------------------------------------------------------------------------
# Default active instances
# ---------------------------------------------------------------------------

VIDEO_CFG = VideoConfig()
PREPROCESS_CFG = PreprocessConfig()
BENCHMARK_CFG = BenchmarkConfig()
UI_CFG = UIConfig()
PIPELINE_CFG = PipelineConfig()


# ---------------------------------------------------------------------------
# T2 — Grid Detection
# ---------------------------------------------------------------------------

GRID_MIN_ROWS = 8
GRID_MAX_ROWS = 16
GRID_MIN_COLS = 8
GRID_MAX_COLS = 16

DETECTION_MAX_SIDE = 640
MIN_CONTOUR_AREA_RATIO = 0.005
POLYGON_APPROX_EPSILON = 0.02
PROVISIONAL_WARP_SIDE = 400
SCORING_INNER_MARGIN = 0.03
MIN_PERIODICITY_STRENGTH = 0.5

# T2 — Final warped cell size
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
    detect_during_lock: bool = True
    stable_frames_required: int = 5
    lock_timeout_frames: int = 60
    read_timeout_frames: int = 150         # READ without settled letters -> LOST -> SEARCH
    vote_window: int = 4
    vote_min_frames: int = 2
    swap_cell_diff_ratio: float = 0.40     # fraction of differing cells that signals a new sheet
    swap_confirm_frames: int = 3

    # ---- Re-anchoring (cancel accumulated LK drift with a fresh T2 detection) ----
    reanchor_interval_frames: int = 90     # re-run T2 at least this often while tracking
    reanchor_rotation_deg: float = 45.0    # ... or when the sheet rotated this much since the last anchor
    reanchor_cooldown_frames: int = 15     # min frames between two T2 attempts (success or failure);
                                           # bounds the T2 share to ~1/15 even if T2 keeps failing


TRACKING_CFG = TrackingConfig()
CELL_INK_MIN_FRACTION = 0.02
MIN_CELLS_WITH_INK = 0.65
HULL_MIN_SIDE_EDGE_CONSISTENCY = 0.2


# ---------------------------------------------------------------------------
# T3 — Letter Recognition and Word Search
# ---------------------------------------------------------------------------

SEARCH_TOP_K = 5
NEAR_TIE_MARGIN = 0.12

# Canonical glyph canvas. Templates and cell glyphs both land here
# so normalized cross-correlation compares shapes, not pixel sizes.
GLYPH_SIZE = 32

# Blank pixels kept around the ink inside the canvas.
GLYPH_BORDER_PX = 1

# Fraction of each full cell (T2 bounds, no margin) discarded on every side
# before thresholding, so the black frame line never becomes part of the glyph.
CELL_INNER_MARGIN_RATIO = 0.10

# A cell whose top score is below this may be substituted during tolerant search.
# Confident mistakes are NOT substituted.
LOW_CONFIDENCE_THRESHOLD = 0.55

# Hard cap. The search also caps substitutions at
# len(word) // TOLERANT_LENGTH_DIVISOR.
MAX_TOLERANT_SUBSTITUTIONS = 2
TOLERANT_LENGTH_DIVISOR = 3

# Penalty when one shape is closed (has a hole) and the other is open.
HOLE_MISMATCH_PENALTY = 0.08

# Smaller penalty when both shapes are closed/open but their hole counts differ.
HOLE_COUNT_MISMATCH_PENALTY = 0.05

# Hole counts within this distance are treated as the same.
HOLE_COUNT_TOLERANCE = 0.75

# Inner contours smaller than this fraction of the ink area are noise, not holes.
HOLE_MIN_AREA_RATIO = 0.04

# Mild penalty when the ink bounding-box aspect ratio disagrees.
ASPECT_PENALTY = 0.08
ASPECT_FREE_REL = 0.25

# Penalty weight for the Q-tail asymmetry feature.
TAIL_PENALTY = 0.50
TAIL_REGION_START = 0.58

# Left-stem feature.
STEM_PENALTY = 0.30
STEM_BAND = 0.10
STEM_TOLERANCE_PX = 1

# Number of ranked candidates returned by the matcher.
TOP_K = 3

# Light blur applied to both glyph and template before NCC.
# ksize must be odd.
MATCH_BLUR_KSIZE = 3
MATCH_BLUR_SIGMA = 0.8

# Stroke widths used when rasterising each template font.
TEMPLATE_STROKE_RATIOS = (0.07, 0.10, 0.14)
TEMPLATE_FONT_SCALE = 3.0
TEMPLATE_CANVAS_PAD = 24

# Resize threshold: pixels at least this gray value stay ink.
INK_RESIZE_THRESHOLD = 0.35


# ---------------------------------------------------------------------------
# T3 — Cell segmentation
# ---------------------------------------------------------------------------

PREPROCESS_BLUR_KSIZE = 3
FLAT_CELL_STD = 5.0
LOW_CONTRAST_STD = 22.0
ADAPTIVE_BLOCK = 11
ADAPTIVE_C = 4
MIN_COMPONENT_AREA_RATIO = 0.015

# A component touching the crop border is kept only if its centre of mass
# lies within this fraction of the crop size from the crop centre.
BORDER_TOUCH_CENTER_FRACTION = 0.30
COMPONENT_CENTER_RADIUS = 0.46

GRID_LINE_OPEN_FRACTION = 0.35
GRID_LINE_MIN_CELLS = 1.6
ALIGN_WINDOW_EXPAND = 0.30
ALIGN_MAX_SHIFT = 0.45
ALIGN_MIN_VALID_FRACTION = 0.40


# ---------------------------------------------------------------------------
# T3 — Running inside the pipeline
# ---------------------------------------------------------------------------

# One word per line. Put the words printed under the puzzle here.
WORDS_PATH = BASE_DIR / "data" / "words.txt"

# main.py reads the grid once, keeps the result, and reads again every N frames.
T3_REREAD_EVERY_FRAMES = 15






# ---------------------------------------------------------------------------
# T5 — AR Overlay & Status Bar
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class AROverlayConfig:
    alpha: float = 0.42
    line_thickness_ratio: float = 0.72
    pose_ema_alpha: float = 0.35
    pose_snap_px: float = 25.0
    occlusion_fallback: bool = True
    status_bar_alpha: float = 0.78
    palette_bgr: tuple[tuple[int, int, int], ...] = (
        (60, 76, 231),    # Red
        (219, 152, 52),   # Blue
        (113, 204, 46),   # Green
        (18, 156, 243),   # Orange
        (182, 89, 155),   # Purple
        (156, 188, 26),   # Teal
        (128, 70, 235),   # Pink
        (60, 140, 175),   # Olive/Gold
        (220, 190, 50),   # Cyan
        (90, 110, 210),   # Coral
    )
    not_found_bg_bgr: tuple[int, int, int] = (75, 70, 85)
    not_found_border_bgr: tuple[int, int, int] = (80, 90, 220)


AR_CFG = AROverlayConfig()
