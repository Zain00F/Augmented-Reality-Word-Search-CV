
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

VIDEOSOURCE_DIR = [
    "0",                                  # 0: Default webcam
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
