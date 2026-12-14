# This file contains the shared data structures (classes and dataclasses)
# used to exchange information between different project modules.
# Its purpose is to define a consistent structure for data and results,
# ensuring that all team members use the same format.

from dataclasses import dataclass, field
from typing import Optional, List
import numpy as np

# T1
@dataclass
class FrameData:
    frame: np.ndarray                      
    frame_id: int = 0
    detection_frame: Optional[np.ndarray] = None  
    scale_x: float = 1.0                    # full / detection
    scale_y: float = 1.0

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