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
MIN_CONTOUR_AREA_RATIO = 0.005   
POLYGON_APPROX_EPSILON = 0.02    
PROVISIONAL_WARP_SIDE = 400     
SCORING_INNER_MARGIN = 0.03       
MIN_PERIODICITY_STRENGTH = 0.5    

WARP_CELL_PX = 48
CELL_INK_MIN_FRACTION = 0.02
MIN_CELLS_WITH_INK = 0.65
HULL_MIN_SIDE_EDGE_CONSISTENCY = 0.2
