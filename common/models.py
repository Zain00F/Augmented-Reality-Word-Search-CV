# This file contains the shared data structures (classes and dataclasses)
# used to exchange information between different project modules.
# Its purpose is to define a consistent structure for all stages.

from dataclasses import dataclass, field
from typing import Optional

import numpy as np


# ---------------------------------------------------------------------------
# Pipeline timing
# ---------------------------------------------------------------------------

@dataclass(slots=True)
class StageTimings:
    t1_ms: float = 0.0
    t2_ms: float = 0.0
    t3_ms: float = 0.0
    t4_ms: float = 0.0
    t5_ms: float = 0.0
    t3_worker_ms: Optional[float] = None
    t3_status: str = "idle"
    frame_interval_ms: float = 0.0

    @property
    def total_ms(self) -> float:
        return (
            self.t1_ms
            + self.t2_ms
            + self.t3_ms
            + self.t4_ms
            + self.t5_ms
        )


# ---------------------------------------------------------------------------
# T1 -> T2
# ---------------------------------------------------------------------------

@dataclass(slots=True)
class FramePacket:
    frame_id: int
    timestamp: float
    scale_factor: float
    full_bgr: np.ndarray
    downscaled_bgr: np.ndarray
    gray: np.ndarray
    denoised: Optional[np.ndarray]
    binary: Optional[np.ndarray]
    blur_score: float


# ---------------------------------------------------------------------------
# T2 — Grid Detection
# ---------------------------------------------------------------------------

@dataclass
class Candidate:
    corners_detection: np.ndarray  # 4x2, TL, TR, BR, BL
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
    bounds_warped: tuple  # (x0, y0, x1, y1)
    center_warped: tuple  # Center in warped grid
    center_original: tuple  # Center in original image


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


# =============================================================================
# T4 - Tracking & Robustness  (APPEND-ONLY: paste this block as-is at the very
# bottom of common/models.py)
# Note: LetterGrid is NOT defined here (owned by T3). T4 uses duck typing
# (.letters / .confidence) instead.
# =============================================================================
from enum import Enum
from typing import Any

import numpy as np


class TrackerState(str, Enum):
    """The five explicit pipeline states.

    Always display a state through `.value`. __str__ is overridden as well so
    that str()/f-strings give "SEARCH" instead of "TrackerState.SEARCH" on
    Python 3.11+, where the formatting of mixed-in enums changed.
    """
    SEARCH = "SEARCH"
    LOCK = "LOCK"
    READ = "READ"
    TRACK = "TRACK"
    LOST = "LOST"

    def __str__(self) -> str:
        return self.value


@dataclass(slots=True)
class TrackingResult:
    """T4 output for every frame; consumed by main.py and T5."""
    state: TrackerState
    # ---- Current paper pose (ORIGINAL_FRAME = full_bgr pixel coordinates) ----
    corners_original: Optional[np.ndarray] = None         # (4, 2) float32, [TL, TR, BR, BL]
    H_track: Optional[np.ndarray] = None                   # 3x3, frame_{t-1} -> frame_t
    H_warped_to_original: Optional[np.ndarray] = None      # 3x3, updated = H_track @ H_w2o_prev
    H_original_to_warped: Optional[np.ndarray] = None      # 3x3, its inverse
    # ---- Tracking quality ----
    tracked_points: int = 0                                # RANSAC inliers
    reprojection_error: float = 0.0                        # px, full-resolution frame
    paper_motion_px: float = 0.0                           # mean corner displacement between frames
    needs_redetection: bool = False
    # ---- Stability and reading ----
    is_stable: bool = False
    is_sharp: bool = False
    letters: Optional[Any] = None                          # stabilized letter matrix (duck-typed)
    grid_changed: bool = False                             # True only when the stabilized matrix changed
    paper_swapped: bool = False
    message: str = ""                                      # last transition / failure reason (debug HUD)
# ---------------------------------------------------------------------------
# T3 -> T4 / T5
# ---------------------------------------------------------------------------

@dataclass
class LetterCandidate:
    letter: str
    confidence: float


@dataclass
class LetterGrid:
    letters: list[list[str]]  # "?" = unreadable cell
    confidence: list[list[float]]  # Per-cell confidence, 0..1
    candidates: list[list[list[LetterCandidate]]]  # Top-3 per cell

    # Number of CCW quarter-turns (np.rot90) that make the grid upright.
    # letters / confidence / candidates remain in T2's original
    # (row, col) indexing.
    orientation: int = 0


@dataclass
class WordResult:
    word: str
    found: bool

    # T2 (row, col) indexing
    start_cell: Optional[tuple[int, int]] = None

    # (row_step, col_step), same indexing
    direction: Optional[tuple[int, int]] = None

    # [(row, col), ...] from first letter to last
    path: list = field(default_factory=list)

    # True if found only through tolerant search
    uncertain: bool = False


# ---------------------------------------------------------------------------
# T5 — AR Overlay Diagnostics
# ---------------------------------------------------------------------------

@dataclass(slots=True)
class RenderStats:
    reprojection_error_px: float = 0.0
    overlay_cache_hit: bool = False
    roi_area_ratio: float = 0.0
    occluded_ratio: float = 0.0
