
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
    denoised: np.ndarray
    binary: np.ndarray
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
