"""Quick visual check of T3's answer on the camera image (dev tool, not T5).

Draws one line per found word through the cell centres T2 gives in the ORIGINAL
image (``center_original``), and lists the words in a corner. T5 will replace
this with the real AR rendering.
"""

from __future__ import annotations

import cv2
import numpy as np

from common.models import GridResult, WordResult

_PALETTE = [
    (60, 200, 60), (230, 160, 40), (60, 120, 240), (200, 60, 200),
    (40, 200, 220), (240, 90, 90), (120, 220, 120), (180, 140, 255),
]
_UNCERTAIN = (0, 140, 255)       # orange: found only through the tolerant search


def _cell(grid: GridResult, row: int, col: int):
    cells = grid.cells
    if cells and isinstance(cells[0], (list, tuple)):
        return cells[row][col]
    return cells[row * grid.cols + col]


def _centre(cell) -> tuple[float, float]:
    for name in ("center_original", "center"):
        value = cell.get(name) if isinstance(cell, dict) else getattr(cell, name, None)
        if value is not None:
            return float(value[0]), float(value[1])
    raise ValueError("Cell has no 'center_original' or 'center'.")


def draw_t3_overlay(
    frame_bgr: np.ndarray,
    grid: GridResult,
    word_results: list[WordResult],
) -> np.ndarray:
    out = frame_bgr.copy()
    if not grid.found or grid.cells is None:
        return out
    for index, result in enumerate(word_results):
        if not result.found or not result.path:
            continue
        colour = _UNCERTAIN if result.uncertain else _PALETTE[index % len(_PALETTE)]
        points = np.array([_centre(_cell(grid, r, c)) for r, c in result.path], dtype=np.float32)
        cv2.polylines(out, [points.astype(np.int32).reshape(-1, 1, 2)], False, colour, 7, cv2.LINE_AA)
        start = tuple(int(v) for v in points[0])
        cv2.circle(out, start, 11, colour, -1, cv2.LINE_AA)
        cv2.circle(out, start, 11, (0, 0, 0), 2, cv2.LINE_AA)

    # Word list, bottom left: [x] found, [?] found with doubt, [ ] not found.
    line_h = 24
    top = out.shape[0] - 14 - line_h * len(word_results)
    for i, result in enumerate(word_results):
        mark = "[?]" if (result.found and result.uncertain) else "[x]" if result.found else "[ ]"
        y = top + i * line_h + 16
        cv2.putText(out, f"{mark} {result.word}", (14, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(out, f"{mark} {result.word}", (14, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    (255, 255, 255), 1, cv2.LINE_AA)
    return out
