import cv2
import numpy as np
from typing import Dict, List, Optional, Tuple

from common import config as cfg
from common.models import CellInfo, GridResult
from t2.perspective import transform_points, flatten_illumination

DIRECTIONS = {"NW": (-1, -1), "N": (-1, 0), "NE": (-1, 1), "W": (0, -1),
              "E": (0, 1), "SW": (1, -1), "S": (1, 0), "SE": (1, 1)}
NEIGHBOR_OFFSETS = tuple(DIRECTIONS.values())


class GridStructure:
    def __init__(self, rows: int, cols: int, cell_px: int):
        self.rows, self.cols, self.cell_px = rows, cols, cell_px
        self.cells: Optional[List[List[CellInfo]]] = None
        self.neighbors: Optional[Dict[Tuple[int, int], List[Tuple[int, int]]]] = None

    @staticmethod
    def binarize(warped: np.ndarray) -> np.ndarray:
        g = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY) if warped.ndim == 3 else warped
        g = flatten_illumination(g)
        g = cv2.GaussianBlur(g, (3, 3), 0)
        _, ink = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        return ink

    @staticmethod
    def compute_projection_profiles(binary_grid: np.ndarray):
        """(col_profile, row_profile): كثافة الحبر (0..1) على كل عمود / صف."""
        b = (binary_grid > 0).astype(np.float64)
        return b.mean(axis=0), b.mean(axis=1)

    @staticmethod
    def infer_dimensions(binary_grid: np.ndarray):
        from t2.grid_detector import estimate_count_by_period   
        pc, pr = GridStructure.compute_projection_profiles(binary_grid)
        n_c, s_c = estimate_count_by_period(pc, cfg.GRID_MIN_COLS, cfg.GRID_MAX_COLS)
        n_r, s_r = estimate_count_by_period(pr, cfg.GRID_MIN_ROWS, cfg.GRID_MAX_ROWS)
        if not (cfg.GRID_MIN_ROWS <= n_r <= cfg.GRID_MAX_ROWS and cfg.GRID_MIN_COLS <= n_c <= cfg.GRID_MAX_COLS):
            return None
        return n_r, n_c, s_r, s_c

    def detect_grid_lines(self):
        S = self.cell_px
        return (np.arange(self.rows + 1) * S - 0.5, np.arange(self.cols + 1) * S - 0.5)

    def alignment_stats(self, binary_grid: np.ndarray):
        S = self.cell_px; lo, hi = int(round(0.2 * S)), int(round(0.8 * S)); mid = (lo + hi - 1) / 2.0
        b = (binary_grid > 0).astype(np.float64); xs = np.arange(lo, hi, dtype=np.float64)
        dx, dy = [], []
        for r in range(self.rows):
            for c in range(self.cols):
                blk = b[r * S + lo:r * S + hi, c * S + lo:c * S + hi]; m = blk.sum()
                if m < 1: continue
                dx.append(((blk.sum(axis=0) * (xs - lo)).sum() / m - (mid - lo)) / S)
                dy.append(((blk.sum(axis=1) * (xs - lo)).sum() / m - (mid - lo)) / S)
        dx, dy = np.array(dx) * 100, np.array(dy) * 100
        return {"n_cells": len(dx), "bias_x_pct": float(dx.mean()), "bias_y_pct": float(dy.mean()),
                "abs_x_pct": float(np.abs(dx).mean()), "abs_y_pct": float(np.abs(dy).mean())}

    def build_cells(self, H_warped_to_original: np.ndarray):
        S, R, C = self.cell_px, self.rows, self.cols
        cw = np.array([[((c + 0.5) * S - 0.5, (r + 0.5) * S - 0.5) for c in range(C)] for r in range(R)], np.float64)
        co = transform_points(H_warped_to_original, cw.reshape(-1, 2)).reshape(R, C, 2)
        self.cells = [[CellInfo(row=r, col=c, bounds_warped=(c * S, r * S, (c + 1) * S, (r + 1) * S),
                                center_warped=(float(cw[r, c, 0]), float(cw[r, c, 1])),
                                center_original=(float(co[r, c, 0]), float(co[r, c, 1])))
                       for c in range(C)] for r in range(R)]
        return self.cells

    def get_cell(self, row: int, col: int) -> CellInfo:
        return self.cells[row][col]

    def build_neighbors(self):
        R, C = self.rows, self.cols
        self.neighbors = {(r, c): [(r + dr, c + dc) for dr, dc in NEIGHBOR_OFFSETS
                                   if 0 <= r + dr < R and 0 <= c + dc < C]
                          for r in range(R) for c in range(C)}
        return self.neighbors


def attach_structure(result: GridResult) -> GridResult:
    if not result.found:
        return result
    S = result.warped_grid.shape[1] // result.cols
    gs = GridStructure(result.rows, result.cols, S)
    result.cells = gs.build_cells(result.H_warped_to_original)
    result.neighbors = gs.build_neighbors()
    return result