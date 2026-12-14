# This file contains the shared data structures (classes and dataclasses)
# used to exchange information between different project modules.
# Its purpose is to define a consistent structure for data and results,
# ensuring that all team members use the same format.
from dataclasses import dataclass
from enum import Enum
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