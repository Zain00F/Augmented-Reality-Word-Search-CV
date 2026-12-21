"""Synthetic word-search grids that look like T2's output (T3 dev tool).

T2 is not finished, so T3 is developed against a fake ``GridResult``. The
generator draws an upright letter grid with OpenCV's Hershey fonts, optionally
rotates the whole "warped" image by quarter-turns (what T2 may hand over when
the paper is not upright), degrades it, and returns the ground truth in T2's
indexing.

Two rules keep the tests honest:

* The expected paths are computed from PIXEL coordinates (where each upright
  cell centre lands after the rotation), not with the index trick that
  ``map_cell_to_original`` uses. If both agree, the mapping is right.
* "Absent" words are verified by brute force to be absent from the matrix
  before the image is drawn, so a "found" report for them is a real false
  positive.

Only Python, OpenCV and NumPy are used.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import string
import sys

import cv2
import numpy as np

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from common.models import GridResult  # noqa: E402

ALPHABET = string.ascii_uppercase

# Same eight directions as the engine, but written here on purpose: the test
# helper must not depend on the code under test.
_DIRS = [(0, 1), (1, 1), (1, 0), (1, -1), (0, -1), (-1, -1), (-1, 0), (-1, 1)]

# Offset that fakes "where the grid sits in the camera frame".
_FRAME_OFFSET = (100.0, 80.0)

IN_TEMPLATE_FONTS = {
    "SIMPLEX": cv2.FONT_HERSHEY_SIMPLEX,
    "DUPLEX": cv2.FONT_HERSHEY_DUPLEX,
    "COMPLEX": cv2.FONT_HERSHEY_COMPLEX,
    "TRIPLEX": cv2.FONT_HERSHEY_TRIPLEX,
}
HELD_OUT_FONTS = {
    "PLAIN": cv2.FONT_HERSHEY_PLAIN,
    "COMPLEX_SMALL": cv2.FONT_HERSHEY_COMPLEX_SMALL,
}


@dataclass
class SyntheticCell:
    """What T2's cell objects look like for T3: row, col, centre in the ORIGINAL
    image, and the box in the warped grid. (T2 may use another type; T3's adapter
    also accepts dicts and bare boxes, see ``cell_style`` below.)"""
    row: int
    col: int
    center: tuple
    bounds: tuple


@dataclass
class SyntheticGrid:
    grid_result: GridResult
    rows: int                      # T2 dimensions (swapped for odd rotation)
    cols: int
    rotation_k: int                # CCW quarter-turns applied to the upright paper
    expected_orientation: int      # k T3 must report: (-rotation_k) % 4
    truth_letters: list            # T2 indexing: the upright letter in each cell
    present: dict                  # word -> all occurrences (paths, T2 indexing)
    absent: list                   # words verified not to be in the grid
    cell_px: int
    cell_bounds: dict              # (row, col) -> (x0, y0, x1, y1) in T2 indexing
    occluded_cells: tuple = ()     # T2 indexing; these cells were painted over


# --------------------------------------------------------------------------
# Letter matrix with planted words
# --------------------------------------------------------------------------

def find_all_occurrences(matrix: list[list[str]], word: str) -> list[list[tuple[int, int]]]:
    """Brute force, independent of the engine. Palindromes count once."""
    rows, cols = len(matrix), len(matrix[0])
    seen: set[frozenset] = set()
    found = []
    for r in range(rows):
        for c in range(cols):
            for dr, dc in _DIRS:
                path = [(r + i * dr, c + i * dc) for i in range(len(word))]
                if any(not (0 <= a < rows and 0 <= b < cols) for a, b in path):
                    continue
                if all(matrix[a][b] == ch for (a, b), ch in zip(path, word)):
                    key = frozenset(path)
                    if key not in seen:
                        seen.add(key)
                        found.append(path)
    return found


def _plant(matrix, word, rng, tries=400) -> bool:
    rows, cols = len(matrix), len(matrix[0])
    for _ in range(tries):
        dr, dc = _DIRS[int(rng.integers(8))]
        r0 = int(rng.integers(rows))
        c0 = int(rng.integers(cols))
        path = [(r0 + i * dr, c0 + i * dc) for i in range(len(word))]
        if any(not (0 <= a < rows and 0 <= b < cols) for a, b in path):
            continue
        # Crossing is allowed when the shared cell holds the same letter.
        if any(matrix[a][b] not in (None, ch) for (a, b), ch in zip(path, word)):
            continue
        for (a, b), ch in zip(path, word):
            matrix[a][b] = ch
        return True
    return False


def make_upright_matrix(rows, cols, plant_words, absent_words, rng, filler=ALPHABET) -> list[list[str]]:
    for _ in range(100):
        matrix = [[None] * cols for _ in range(rows)]
        for word in plant_words:
            if not _plant(matrix, word, rng):
                raise RuntimeError(f"Could not plant {word!r} in {rows}x{cols}.")
        filled = [
            [cell if cell is not None else filler[int(rng.integers(len(filler)))] for cell in row]
            for row in matrix
        ]
        if all(not find_all_occurrences(filled, w) for w in absent_words):
            return filled
    raise RuntimeError("Could not build a grid that keeps the absent words absent.")


# --------------------------------------------------------------------------
# Rendering
# --------------------------------------------------------------------------

_SUPERSAMPLE = 4


def _thin_letter_box(letter, font, scale):
    """Ink box of a 1-px Hershey letter relative to the text origin: (x0, x1, y0, y1)."""
    pad = int(40 * scale) + 20
    (w, h), base = cv2.getTextSize(letter, font, scale, 1)
    canvas = np.full((h + base + 2 * pad, w + 2 * pad), 255, np.uint8)
    cv2.putText(canvas, letter, (pad, pad + h), font, scale, 0, 1, cv2.LINE_8)
    ys, xs = np.where(canvas < 128)
    return xs.min() - pad, xs.max() - pad, ys.min() - (pad + h), ys.max() - (pad + h)


def render_upright(matrix, cell_px=64, font=cv2.FONT_HERSHEY_SIMPLEX, stroke_ratio=0.09,
                   ink=25, paper=235, frame_px=3, letter_height=0.56) -> np.ndarray:
    """Draw the letters (BGR image, dark ink on light paper, black frame at
    the image edge so border cells contain frame pixels like real T2 output).

    Version-independent on purpose: OpenCV 4.x and 5.x draw different strokes
    for the same ``thickness``. So each letter is drawn as a 1-px Hershey line
    at 4x size, thickened by a dilation to ``stroke_ratio`` x cap height, and
    averaged down (INTER_AREA) for soft anti-aliased edges. The measured ink
    height of "H" fixes the scale, so ``letter_height`` is what the image
    really contains.
    """
    rows, cols = len(matrix), len(matrix[0])
    ss = _SUPERSAMPLE
    unit = _thin_letter_box("H", font, 1.0)
    unit_cap = unit[3] - unit[2] + 1
    scale = letter_height * cell_px * ss / float(unit_cap)
    cap_px = letter_height * cell_px * ss
    width = max(1, int(round(stroke_ratio * cap_px)))
    width += 1 - width % 2
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (width, width))
    h_box = _thin_letter_box("H", font, scale)
    cap_center = (h_box[2] + h_box[3]) / 2.0          # vertical centre of capitals vs origin
    tile = cell_px * ss
    image = np.full((rows * cell_px, cols * cell_px), paper, dtype=np.uint8)
    boxes = {}
    for r in range(rows):
        for c in range(cols):
            letter = matrix[r][c]
            if letter not in boxes:
                boxes[letter] = _thin_letter_box(letter, font, scale)
            x0, x1, _, _ = boxes[letter]
            origin = (int(round(tile / 2.0 - (x0 + x1) / 2.0)), int(round(tile / 2.0 - cap_center)))
            canvas = np.full((tile, tile), 255, np.uint8)
            cv2.putText(canvas, letter, origin, font, scale, 0, 1, cv2.LINE_8)
            mask = cv2.dilate(np.where(canvas < 128, 255, 0).astype(np.uint8), kernel)
            soft = cv2.resize(mask, (cell_px, cell_px), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
            cell = paper + (ink - paper) * soft
            image[r * cell_px:(r + 1) * cell_px, c * cell_px:(c + 1) * cell_px] = np.round(cell).astype(np.uint8)
    out = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    cv2.rectangle(out, (0, 0), (out.shape[1] - 1, out.shape[0] - 1), (ink, ink, ink), frame_px)
    return out


def _rotate_point_ccw(y: float, x: float, height: int, width: int):
    """Where a continuous point goes under one ``np.rot90(img, 1)``."""
    return width - x, y, width, height   # new_y, new_x, new_H, new_W


def _truth_after_rotation(rows, cols, cell_px, k):
    """For every upright cell, the T2 cell where its centre lands."""
    mapping = {}
    for r in range(rows):
        for c in range(cols):
            y, x = (r + 0.5) * cell_px, (c + 0.5) * cell_px
            height, width = rows * cell_px, cols * cell_px
            for _ in range(k):
                y, x, height, width = _rotate_point_ccw(y, x, height, width)
            mapping[(r, c)] = (int(y // cell_px), int(x // cell_px))
    return mapping


# --------------------------------------------------------------------------
# Degradations (applied to the warped image, after rotation)
# --------------------------------------------------------------------------

def degrade(image: np.ndarray, *, noise_sigma=0.0, salt_pepper=0.0, motion_blur=0,
            motion_angle=0.0, gauss_blur=0.0, illumination=0.0, contrast=1.0,
            seed=0) -> np.ndarray:
    """Noise, blur, uneven light and low contrast. All parameters default to
    "off". ``illumination`` is the fraction of brightness lost at the darkest
    corner of a diagonal gradient."""
    rng = np.random.default_rng(seed)
    out = image.astype(np.float32)
    if contrast != 1.0:
        out = 128.0 + (out - 128.0) * contrast
    if illumination > 0:
        h, w = out.shape[:2]
        ramp = (np.linspace(0, 1, w)[None, :] + np.linspace(0, 1, h)[:, None]) / 2.0
        out *= (1.0 - illumination * ramp)[..., None]
    if gauss_blur > 0:
        out = cv2.GaussianBlur(out, (0, 0), gauss_blur)
    if motion_blur >= 2:
        kernel = np.zeros((motion_blur, motion_blur), np.float32)
        kernel[motion_blur // 2, :] = 1.0
        centre = (motion_blur / 2.0 - 0.5, motion_blur / 2.0 - 0.5)
        rot = cv2.getRotationMatrix2D(centre, motion_angle, 1.0)
        kernel = cv2.warpAffine(kernel, rot, (motion_blur, motion_blur))
        kernel /= max(float(kernel.sum()), 1e-6)
        out = cv2.filter2D(out, -1, kernel)
    if noise_sigma > 0:
        out += rng.normal(0.0, noise_sigma, out.shape).astype(np.float32)
    if salt_pepper > 0:
        mask = rng.random(out.shape[:2])
        out[mask < salt_pepper / 2] = 0
        out[mask > 1 - salt_pepper / 2] = 255
    return np.clip(out, 0, 255).astype(np.uint8)


def occlude_cells(image, cell_bounds, cells, color=(150, 170, 200)) -> np.ndarray:
    """Cover whole cells with a flat colour (a hand over the paper)."""
    out = image.copy()
    for cell in cells:
        x0, y0, x1, y1 = cell_bounds[cell]
        out[y0:y1, x0:x1] = color
    return out


# --------------------------------------------------------------------------
# Public entry point
# --------------------------------------------------------------------------

def make_synthetic_grid(rows=10, cols=10, plant_words=("PYTHON", "RADAR", "CAMERA", "LEVEL", "VISION"),
                        absent_words=("ZEBRA",), cell_px=64, font=cv2.FONT_HERSHEY_SIMPLEX,
                        stroke_ratio=0.09, rotation_k=0, seed=0, degradation=None,
                        occluded_upright_cells=(), filler=ALPHABET, letter_height=0.56,
                        cell_style="object") -> SyntheticGrid:
    """Build a mock T2 result plus ground truth.

    ``rows`` x ``cols`` is the UPRIGHT paper. With an odd ``rotation_k`` the
    returned ``GridResult`` has them swapped, exactly like a rotated paper.
    ``occluded_upright_cells`` are given in upright indexing for convenience.
    ``filler`` is the alphabet used for the non-word cells; ``letter_height`` is
    the capital height as a fraction of the cell. ``cell_style`` picks how
    ``GridResult.cells`` is laid out: "object" (flat list of SyntheticCell),
    "dict" (flat list of dicts with ``bounds_warped``), "dict_no_index" (dicts
    without row/col, row-major), "nested" (cells[r][c] objects), "boxes" (flat
    list of bare boxes, row-major) or "nested_boxes".
    """
    rng = np.random.default_rng(seed)
    matrix = make_upright_matrix(rows, cols, list(plant_words), list(absent_words), rng, filler)
    image = render_upright(matrix, cell_px, font, stroke_ratio, letter_height=letter_height)
    k = rotation_k % 4
    warped = np.ascontiguousarray(np.rot90(image, k))
    t2_rows, t2_cols = (rows, cols) if k % 2 == 0 else (cols, rows)

    to_t2 = _truth_after_rotation(rows, cols, cell_px, k)
    truth = [[None] * t2_cols for _ in range(t2_rows)]
    for (r, c), (tr, tc) in to_t2.items():
        truth[tr][tc] = matrix[r][c]

    bounds = {(r, c): (c * cell_px, r * cell_px, (c + 1) * cell_px, (r + 1) * cell_px)
              for r in range(t2_rows) for c in range(t2_cols)}
    occluded = tuple(to_t2[c] for c in occluded_upright_cells)
    if occluded:
        warped = occlude_cells(warped, bounds, occluded)
    if degradation:
        warped = degrade(warped, seed=seed, **degradation)

    present = {}
    for word in list(plant_words) + list(absent_words):
        occurrences = find_all_occurrences(matrix, word)
        present[word] = [[to_t2[p] for p in path] for path in occurrences]
    absent = [w for w in present if not present[w]]
    present = {w: p for w, p in present.items() if p}

    ox, oy = _FRAME_OFFSET
    width, height = t2_cols * cell_px, t2_rows * cell_px
    corners = np.array([[ox, oy], [ox + width, oy], [ox + width, oy + height], [ox, oy + height]],
                       dtype=np.float32)                       # TL, TR, BR, BL
    homography = np.array([[1, 0, -ox], [0, 1, -oy], [0, 0, 1]], dtype=np.float64)
    cells = []
    neighbors = {}
    for (r, c), (x0, y0, x1, y1) in bounds.items():
        cells.append(SyntheticCell(row=r, col=c, center=((x0 + x1) / 2.0 + ox, (y0 + y1) / 2.0 + oy),
                                   bounds=(x0, y0, x1, y1)))
        neighbors[(r, c)] = [(r + dr, c + dc) for dr, dc in _DIRS
                             if 0 <= r + dr < t2_rows and 0 <= c + dc < t2_cols]
    cells = _layout_cells(cells, t2_rows, t2_cols, cell_style)
    grid = GridResult(found=True, rows=t2_rows, cols=t2_cols, warped_grid=warped,
                      corners_original=corners, H_original_to_warped=homography,
                      H_warped_to_original=np.linalg.inv(homography),
                      cells=cells, neighbors=neighbors)
    return SyntheticGrid(grid_result=grid, rows=t2_rows, cols=t2_cols, rotation_k=k,
                         expected_orientation=(-k) % 4, truth_letters=truth, present=present,
                         absent=absent, cell_px=cell_px, cell_bounds=bounds,
                         occluded_cells=occluded)


def _layout_cells(cells, rows, cols, style):
    """Re-package the flat row-major list of SyntheticCell in the requested style."""
    if style == "object":
        return cells
    if style == "dict":
        return [{"row": c.row, "col": c.col, "center": c.center, "bounds_warped": c.bounds} for c in cells]
    if style == "dict_no_index":
        return [{"bounds": c.bounds} for c in cells]
    if style == "nested":
        return [cells[r * cols:(r + 1) * cols] for r in range(rows)]
    if style == "boxes":
        return [c.bounds for c in cells]
    if style == "nested_boxes":
        return [[c.bounds for c in cells[r * cols:(r + 1) * cols]] for r in range(rows)]
    raise ValueError(f"Unknown cell_style {style!r}")

