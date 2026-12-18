# This file contains the shared data structures (classes and dataclasses)
# used to exchange information between different project modules.
# Its purpose is to define a consistent structure for data and results,
# ensuring that all team members use the same format.
from dataclasses import dataclass
from typing import Optional
import numpy as np

@dataclass(slots=True)
class StageTimings:
    t1_ms: float = 0.0
    t2_ms: float = 0.0
    t3_ms: float = 0.0
    t4_ms: float = 0.0
    t5_ms: float = 0.0

    @property
    def total_ms(self) -> float:
        return self.t1_ms + self.t2_ms + self.t3_ms + self.t4_ms + self.t5_ms


# --- T1 -> T2 ---
@dataclass(slots=True)
class FramePacket:
    frame_id: int
    timestamp: float
    scale_factor: float             # downscaled_width / full_width
    full_bgr: np.ndarray            # Full-res frame
    downscaled_bgr: np.ndarray      # Smaller frame for fast T2 grid detection
    gray: np.ndarray                # Downscaled grayscale (T2 contour/quad detection)
    denoised: np.ndarray            # Downscaled denoised grayscale
    binary: np.ndarray              # Downscaled adaptive-thresholded mask
    blur_score: float               # Laplacian variance (low = motion blur)

# T2
@dataclass
class Candidate:
    corners_detection: np.ndarray           # 4x2، بإحداثيات detection_frame مرتبة TL,TR,BR,BL
    area: float
    n_cols_est: int = 0
    n_rows_est: int = 0
    regularity: float = 0.0
    score: float = 0.0
    valid: bool = False
    reason: str = ""

@dataclass
class CellInfo:
    row: int
    col: int
    bounds_warped: tuple     # (x0, y0, x1, y1)، x1, y1 : crop = warped[y0:y1, x0:x1]
    center_warped: tuple     #Warped Grid
    center_original: tuple   # Original Grid 


@dataclass
class GridResult:
    found: bool
    rows: int = 0
    cols: int = 0
    warped_grid: Optional[np.ndarray] = None
    corners_original: Optional[np.ndarray] = None
    H_original_to_warped: Optional[np.ndarray] = None
    H_warped_to_original: Optional[np.ndarray] = None
    cells: Optional[list] = None
    neighbors: Optional[dict] = None
    rejection_reason: Optional[str] = None
