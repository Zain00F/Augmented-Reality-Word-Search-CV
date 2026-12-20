"""Protect T3 against an imperfect warped grid (classical OpenCV/NumPy only).

T2 hands over the paper warped to 48 px cells, but a strong tilt, blur or a
slightly wrong corner leaves the picture a little off: the grid lines are not at
multiples of 48 and the drift grows towards the right and bottom edges. Cutting
fixed boxes then catches a thick grid line next to the letter (read as "I") or
only half a letter. Two steps fix most of it:

1. ``remove_grid_lines``: delete the long dark lines between the cells.
2. ``estimate_cell_shifts``: measure where the letters really sit in each cell,
   fit a smooth drift (a plane in row and column), and shift every cell box by it.

Neither step touches a clean grid: no long lines means nothing is removed, and
centred letters give shifts of about zero.
"""

from __future__ import annotations

import cv2
import numpy as np

from common.config import (
    ALIGN_MAX_SHIFT,
    ALIGN_MIN_VALID_FRACTION,
    ALIGN_WINDOW_EXPAND,
    GRID_LINE_MIN_CELLS,
    GRID_LINE_OPEN_FRACTION,
    MIN_COMPONENT_AREA_RATIO,
)


def _odd(value: float, minimum: int = 3) -> int:
    n = max(minimum, int(round(value)))
    return n if n % 2 else n + 1


def typical_cell_px(bounds: dict[tuple[int, int], tuple[int, int, int, int]]) -> float:
    widths = [b[2] - b[0] for b in bounds.values()]
    heights = [b[3] - b[1] for b in bounds.values()]
    return float(np.median(widths + heights))


def remove_grid_lines(gray: np.ndarray, cell_px: float) -> np.ndarray:
    """Paint the long horizontal and vertical lines with the paper colour.

    A line is a thin dark run that stays straight for at least
    ``GRID_LINE_MIN_CELLS`` cells. A letter stroke is shorter than one cell, so
    it is never taken for a line, even when it touches one.
    """
    block = _odd(cell_px, 15)
    ink = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, block, 12)
    run = max(7, int(round(GRID_LINE_OPEN_FRACTION * cell_px)))
    min_length = GRID_LINE_MIN_CELLS * cell_px
    lines = np.zeros_like(ink)
    for horizontal in (True, False):
        shape = (run, 1) if horizontal else (1, run)
        segments = cv2.morphologyEx(ink, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, shape))
        gap = max(3, run // 2)
        bridge = (gap, 1) if horizontal else (1, gap)
        joined = cv2.morphologyEx(segments, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, bridge))
        count, labels, stats, _ = cv2.connectedComponentsWithStats(joined, connectivity=8)
        for label in range(1, count):
            length = stats[label, cv2.CC_STAT_WIDTH if horizontal else cv2.CC_STAT_HEIGHT]
            if length >= min_length:
                lines[(labels == label) & (segments > 0)] = 255
    if not lines.any():
        return gray
    lines = cv2.dilate(lines, np.ones((3, 3), np.uint8))
    # Paper brightness under the line: a big closing removes every dark stroke.
    paper = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (_odd(0.6 * cell_px, 9),) * 2))
    cleaned = gray.copy()
    cleaned[lines > 0] = paper[lines > 0]
    return cleaned


def _letter_box(window: np.ndarray, centre: tuple[float, float], cell_px: float):
    """Bounding box (x, y, w, h) of the ink blob nearest to ``centre``, or None."""
    if window.size == 0 or int(window.max()) - int(window.min()) < 40:
        return None
    blurred = cv2.GaussianBlur(window, (3, 3), 0)
    _, binary = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    count, _, stats, centroids = cv2.connectedComponentsWithStats(binary, connectivity=8)
    best, best_score = None, 0.0
    min_area = MIN_COMPONENT_AREA_RATIO * cell_px * cell_px
    for label in range(1, count):
        x, y, w, h, area = (int(v) for v in stats[label])
        if area < min_area or w > 1.1 * cell_px or h > 1.1 * cell_px:
            continue
        distance = float(np.hypot(centroids[label][0] - centre[0], centroids[label][1] - centre[1]))
        if distance > 0.55 * cell_px:
            continue
        score = area / (1.0 + distance / cell_px)           # big and close to the cell centre wins
        if score > best_score:
            best, best_score = (x, y, w, h), score
    return best


def _fit_plane(rows: np.ndarray, cols: np.ndarray, values: np.ndarray) -> np.ndarray | None:
    """Robust least-squares fit of v = a + b*col + c*row + d*row*col."""
    design = np.stack([np.ones_like(cols), cols, rows, rows * cols], axis=1).astype(np.float64)
    keep = np.ones(len(values), dtype=bool)
    coef = None
    for _ in range(4):
        if keep.sum() < 8:
            return None
        coef, *_ = np.linalg.lstsq(design[keep], values[keep], rcond=None)
        residual = values - design @ coef
        spread = max(2.5, 2.5 * 1.4826 * float(np.median(np.abs(residual[keep] - np.median(residual[keep])))))
        new_keep = np.abs(residual) <= spread
        if new_keep.sum() < 8 or np.array_equal(new_keep, keep):
            break
        keep = new_keep
    return coef


def estimate_cell_shifts(
    gray: np.ndarray,
    bounds: dict[tuple[int, int], tuple[int, int, int, int]],
    rows: int,
    cols: int,
) -> dict[tuple[int, int], tuple[int, int]]:
    """Smooth (dx, dy) in pixels that centres each box on its letter.

    The raw shift of a cell is "where the letter's box is" minus "where the cell
    centre is". Single cells are noisy (an I is thin, a letter can be cut by the
    picture edge), so a plane is fitted to all of them and the plane is used.
    Returns zero shifts when too few cells have a letter or the fit looks wrong.
    """
    cell_px = typical_cell_px(bounds)
    height, width = gray.shape[:2]
    expand = int(round(ALIGN_WINDOW_EXPAND * cell_px))
    seen_rows, seen_cols, seen_dx, seen_dy = [], [], [], []
    for (row, col), (x0, y0, x1, y1) in bounds.items():
        wx0, wy0 = max(0, x0 - expand), max(0, y0 - expand)
        wx1, wy1 = min(width, x1 + expand), min(height, y1 + expand)
        centre = ((x0 + x1) / 2.0 - wx0, (y0 + y1) / 2.0 - wy0)
        box = _letter_box(gray[wy0:wy1, wx0:wx1], centre, cell_px)
        if box is None:
            continue
        x, y, w, h = box
        seen_rows.append(row)
        seen_cols.append(col)
        seen_dx.append(x + w / 2.0 - centre[0])
        seen_dy.append(y + h / 2.0 - centre[1])
    zero = {key: (0, 0) for key in bounds}
    if len(seen_rows) < ALIGN_MIN_VALID_FRACTION * rows * cols:
        return zero
    r = np.asarray(seen_rows, dtype=np.float64)
    c = np.asarray(seen_cols, dtype=np.float64)
    fit_x = _fit_plane(r, c, np.asarray(seen_dx))
    fit_y = _fit_plane(r, c, np.asarray(seen_dy))
    if fit_x is None or fit_y is None:
        return zero
    limit = ALIGN_MAX_SHIFT * cell_px
    shifts = {}
    for (row, col) in bounds:
        terms = np.array([1.0, col, row, row * col])
        dx = float(np.clip(terms @ fit_x, -limit, limit))
        dy = float(np.clip(terms @ fit_y, -limit, limit))
        shifts[(row, col)] = (int(round(dx)), int(round(dy)))
    return shifts
