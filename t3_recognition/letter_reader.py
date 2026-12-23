"""Turn a warped grid into a letter matrix and the words found on it.

T2 indexes cells on the warped image, which may still be rotated (the warp
makes cells square; it does not know which way is "up"). T5 draws lines through
the cell centre in the original image (``cells[...].center``), so every path this module returns stays in that same
indexing. Internally we try four orientations:

    k = 0, 1, 2, 3 counter-clockwise quarter-turns (``np.rot90(glyph, k)``).

Each cell is segmented once. Orientation k reuses that glyph, rotated, and
produces ``R_k[r][c]`` — the best letter of the rotated glyph, still stored
at the original cell ``(r, c)``. The upright matrix is

    U_k = np.rot90(R_k, k)

which swaps rows and columns when k is odd. Word search runs on ``U_k``.
A cell ``(r', c')`` of ``U_k`` maps back with

    idx = arange(rows * cols).reshape(rows, cols)
    idx_k = np.rot90(idx, k)
    original (r, c) = divmod(idx_k[r', c'], cols)

implemented by ``map_cell_to_original``. The winning k is the orientation
where exact search finds the most list-words. Total found-letter count breaks
ties, then mean confidence. Confidence alone is never enough: N, S, Z, H and O
still look like themselves after a half-turn, so a confidence vote would
happily accept an upside-down grid. If no orientation finds any word exactly,
the same comparison is repeated with tolerant-search counts.
"""

from __future__ import annotations

from functools import lru_cache
import logging

import cv2
import numpy as np

from common.config import (
    ADAPTIVE_BLOCK,
    ADAPTIVE_C,
    CELL_INNER_MARGIN_RATIO,
    BORDER_TOUCH_CENTER_FRACTION,
    COMPONENT_CENTER_RADIUS,
    FLAT_CELL_STD,
    GLYPH_SIZE,
    LOW_CONTRAST_STD,
    MIN_COMPONENT_AREA_RATIO,
    PREPROCESS_BLUR_KSIZE,
    SEARCH_TOP_K,
    TOP_K,
)
from common.models import GridResult, LetterCandidate, LetterGrid, WordResult
from .grid_cleanup import estimate_cell_shifts, remove_grid_lines, typical_cell_px
from .template_matcher import TemplateMatcher, count_holes, normalize_glyph
from .word_search_engine import find_words

logger = logging.getLogger(__name__)

# T2's cell box is (x0, y0, x1, y1) in warped-grid pixels. Switch this one
# constant to "xywh" if a future T2 stores (x, y, width, height) instead.
BOUNDS_FORMAT = "xyxy"

_MISSING = object()


def map_cell_to_original(r: int, c: int, rows: int, cols: int, k: int) -> tuple[int, int]:
    """Map an upright-matrix cell ``(r, c)`` back to T2's ``(row, col)``.

    ``rows`` and ``cols`` are the warped grid's size (the shape of ``R_k``),
    not the shape of the upright matrix. ``k`` is the number of
    counter-clockwise quarter-turns that were applied to make the grid upright.
    """
    index = _rotated_index(int(rows), int(cols), int(k) % 4)
    flat = int(index[int(r), int(c)])
    return divmod(flat, int(cols))


@lru_cache(maxsize=16)
def _rotated_index(rows: int, cols: int, k: int) -> np.ndarray:
    """Cache ``np.rot90(arange(rows*cols).reshape(rows, cols), k)``.

    The array is fully determined by ``(rows, cols, k)`` and is never written
    to. Rebuilding it for every cell of every word was the expensive part of
    an otherwise cheap index remap.
    """
    flat = np.arange(rows * cols, dtype=np.int32).reshape(rows, cols)
    return np.ascontiguousarray(np.rot90(flat, k))


def choose_orientation(
    exact_counts: list[int],
    exact_lengths: list[int],
    mean_confidences: list[float],
    tolerant_counts: list[int] | None = None,
) -> int:
    """Pick k in 0..3.

    Primary key: how many list-words exact search found.
    Tie-break: total length of those words, then mean cell confidence.
    A full tie keeps the smallest k.

    ``tolerant_counts`` is consulted only when every exact count is zero.
    Passing them in does not let a fuzzy match overturn a real one.
    """
    if len(exact_counts) != 4 or len(exact_lengths) != 4 or len(mean_confidences) != 4:
        raise ValueError("Orientation scores must contain exactly 4 entries.")
    if any(count > 0 for count in exact_counts):
        def key(k: int) -> tuple:
            return (exact_counts[k], exact_lengths[k], mean_confidences[k], -k)
    else:
        fuzzy = tolerant_counts if tolerant_counts is not None else [0, 0, 0, 0]
        if len(fuzzy) != 4:
            raise ValueError("tolerant_counts must contain exactly 4 entries.")

        def key(k: int) -> tuple:
            return (fuzzy[k], mean_confidences[k], -k)

    return max(range(4), key=key)


def _attr(obj, name: str, default=_MISSING):
    if isinstance(obj, dict):
        if name in obj:
            return obj[name]
    elif hasattr(obj, name):
        return getattr(obj, name)
    if default is _MISSING:
        raise ValueError(f"Cell is missing {name!r}.")
    return default


def _decode_bounds(raw, width: int, height: int) -> tuple[int, int, int, int]:
    try:
        a, b, c, d = (int(round(float(value))) for value in raw)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Cell bounds must be four numbers, got {raw!r}.") from exc
    if BOUNDS_FORMAT == "xyxy":
        x0, y0, x1, y1 = a, b, c, d
    elif BOUNDS_FORMAT == "xywh":
        x0, y0 = a, b
        x1, y1 = a + c, b + d
    else:
        raise ValueError(f"Unknown BOUNDS_FORMAT {BOUNDS_FORMAT!r}. Use 'xyxy' or 'xywh'.")
    x0 = min(max(x0, 0), width)
    x1 = min(max(x1, 0), width)
    y0 = min(max(y0, 0), height)
    y1 = min(max(y1, 0), height)
    return x0, y0, x1, y1


def _is_bounds_like(value) -> bool:
    """True for a bare box such as ``(x0, y0, x1, y1)`` (four plain numbers)."""
    if not isinstance(value, (list, tuple, np.ndarray)) or len(value) != 4:
        return False
    return all(isinstance(v, (int, float, np.integer, np.floating)) for v in value)


def _iter_cell_objects(cells, rows: int, cols: int):
    """Yield ``(row, col, cell)`` for the cell layouts T2 may hand over.

    * a flat list of cell objects or dicts with ``row`` and ``col``;
    * the same without ``row``/``col``: then the list is read row by row;
    * a nested ``cells[row][col]``;
    * any of these where a cell is just its bare four-number box.
    """
    if cells is None:
        raise ValueError(
            "GridResult.cells is None. T3 needs one entry per cell with its "
            "box in the warped grid (see _get_cell_bounds)."
        )
    if len(cells) == 0:
        if rows * cols != 0:
            raise ValueError(
                f"Expected {rows * cols} cells for a {rows}x{cols} grid, got 0."
            )
        return
    nested = isinstance(cells[0], (list, tuple)) and not _is_bounds_like(cells[0])
    if nested:
        total = sum(len(row) for row in cells)
        if len(cells) != rows or total != rows * cols or any(len(row) != cols for row in cells):
            raise ValueError(
                f"Expected {rows * cols} cells for a {rows}x{cols} grid, got {total}."
            )
        for row_index, row in enumerate(cells):
            for col_index, cell in enumerate(row):
                yield row_index, col_index, cell
        return
    if len(cells) != rows * cols:
        raise ValueError(
            f"Expected {rows * cols} cells for a {rows}x{cols} grid, got {len(cells)}."
        )
    for index, cell in enumerate(cells):
        row = col = None
        if not _is_bounds_like(cell):
            row = _attr(cell, "row", None)
            col = _attr(cell, "col", None)
        if row is None or col is None:
            row, col = divmod(index, cols)        # no indices given: row-major order
        yield int(row), int(col), cell


# Attribute / key names under which T2 may store the box of a cell in the warped grid.
_BOUNDS_NAMES = ("bounds", "bounds_warped", "warped_bounds")


def _get_cell_bounds(grid: GridResult) -> dict[tuple[int, int], tuple[int, int, int, int]]:
    """The only function that reads ``grid.cells``.

    Accepts a flat list or a nested ``cells[row][col]`` of objects or dicts that
    carry the box under ``bounds`` / ``bounds_warped`` / ``warped_bounds``, or of
    bare four-number boxes. Bounds are clamped to the warped image. The layout
    is ``BOUNDS_FORMAT`` (default ``xyxy``).
    """
    if grid.warped_grid is None:
        raise ValueError("warped_grid is required when found is True.")
    image = grid.warped_grid
    height, width = int(image.shape[0]), int(image.shape[1])
    rows, cols = int(grid.rows), int(grid.cols)
    if rows <= 0 or cols <= 0:
        raise ValueError(f"Grid size must be positive, got {rows}x{cols}.")

    bounds: dict[tuple[int, int], tuple[int, int, int, int]] = {}
    expected = {(r, c) for r in range(rows) for c in range(cols)}
    for row, col, cell in _iter_cell_objects(grid.cells, rows, cols):
        key = (int(row), int(col))
        if key in bounds:
            raise ValueError(f"Duplicate cell {key}.")
        if key not in expected:
            raise ValueError(f"Cell {key} is outside the {rows}x{cols} grid.")
        raw = cell if _is_bounds_like(cell) else None
        for name in _BOUNDS_NAMES:
            if raw is not None:
                break
            raw = _attr(cell, name, None)
        if raw is None:
            raise ValueError(f"Cell {key} has none of {_BOUNDS_NAMES}.")
        bounds[key] = _decode_bounds(raw, width, height)
    if set(bounds) != expected:
        missing = sorted(expected - set(bounds))
        raise ValueError(
            f"Expected {rows * cols} cells for a {rows}x{cols} grid, "
            f"got {len(bounds)}. Missing {missing[:3]}."
        )
    return bounds


def _as_gray_u8(image: np.ndarray) -> np.ndarray:
    if image.ndim == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image
    if gray.dtype != np.uint8:
        values = gray.astype(np.float32)
        if float(values.max()) <= 1.5:
            values = values * 255.0
        gray = np.clip(values, 0, 255).astype(np.uint8)
    return gray


def _odd_block(size: int, requested: int) -> int:
    block = min(requested, size if size % 2 == 1 else size - 1)
    if block < 3:
        block = 3
    if block % 2 == 0:
        block -= 1
    return max(3, block)


def _binarize(gray: np.ndarray) -> np.ndarray | None:
    """Ink = white. Otsu when the cell has contrast; adaptive when it is flat
    but not empty. A near-constant crop (blank paper, or a fully covered cell)
    returns ``None`` instead of a salt-and-pepper mask.
    """
    std = float(gray.std())
    if std < FLAT_CELL_STD:
        return None
    if std < LOW_CONTRAST_STD:
        block = _odd_block(min(gray.shape), ADAPTIVE_BLOCK)
        binary = cv2.adaptiveThreshold(
            gray, 255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY_INV,
            block,
            ADAPTIVE_C,
        )
    else:
        _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        # THRESH_BINARY keeps the bright background as white. Flip so the dark
        # ink is the foreground, then correct below if that guess was wrong.
        binary = cv2.bitwise_not(binary)
    ink_fraction = float(np.count_nonzero(binary)) / float(binary.size)
    # Printed letters are the dark minority. If the "ink" is most of the cell,
    # the polarity was backwards (or the cell is a dark occlusion).
    if ink_fraction > 0.5:
        binary = cv2.bitwise_not(binary)
    return binary


def _foreground_mask(binary: np.ndarray) -> np.ndarray | None:
    """Keep the ink components that belong to the letter.

    A component that touches the crop border is dropped only when its centre
    of mass also sits near that border: that is the grid line or a
    neighbour's stroke leaking in. A big letter (W, M, a tall font) can touch
    the border too, but its centre of mass stays in the middle of the cell, so
    it is kept. Without this distinction, letters that fill more than about 75%
    of the cell were all dropped and the whole grid read as "?". Tiny
    components are noise. What remains is merged: a broken stroke (motion blur,
    a thin font) is still one letter if every piece sits near the centre.
    """
    count, labels, stats, centroids = cv2.connectedComponentsWithStats(binary, connectivity=8)
    if count <= 1:
        return None
    height, width = binary.shape
    min_area = MIN_COMPONENT_AREA_RATIO * float(height * width)
    center_x = width / 2.0
    center_y = height / 2.0
    radius = COMPONENT_CENTER_RADIUS * float(max(height, width))
    radius_sq = radius * radius
    kept: list[int] = []
    for label in range(1, count):
        x, y, box_w, box_h, area = (int(v) for v in stats[label])
        if area < min_area:
            continue
        cx, cy = float(centroids[label][0]), float(centroids[label][1])
        touches_border = x <= 0 or y <= 0 or x + box_w >= width or y + box_h >= height
        if touches_border and (
            abs(cx - center_x) > BORDER_TOUCH_CENTER_FRACTION * width
            or abs(cy - center_y) > BORDER_TOUCH_CENTER_FRACTION * height
        ):
            continue
        if (cx - center_x) ** 2 + (cy - center_y) ** 2 > radius_sq:
            continue
        kept.append(label)
    if not kept:
        return None
    mask = np.zeros((height, width), dtype=np.uint8)
    for label in kept:
        mask[labels == label] = 255
    return mask


def extract_glyph(cell_img: np.ndarray) -> np.ndarray | None:
    """Segment one cell image into a normalized glyph, or ``None`` if empty.

    ``cell_img`` is the full cell (frame included). The inner margin is removed
    here, not by T2. ``None`` means the reader should store "?" with confidence
    0: the cell is blank, or the ink was only the frame / an occlusion.
    """
    gray = _as_gray_u8(cell_img)
    height, width = gray.shape[:2]
    margin_x = int(width * CELL_INNER_MARGIN_RATIO)
    margin_y = int(height * CELL_INNER_MARGIN_RATIO)
    if width - 2 * margin_x < 4:
        margin_x = max(0, (width - 4) // 2)
    if height - 2 * margin_y < 4:
        margin_y = max(0, (height - 4) // 2)
    y1 = height - margin_y if margin_y else height
    x1 = width - margin_x if margin_x else width
    crop = gray[margin_y:y1, margin_x:x1]
    if crop.size == 0 or min(crop.shape[:2]) < 3:
        return None
    if min(crop.shape) >= PREPROCESS_BLUR_KSIZE:
        crop = cv2.GaussianBlur(crop, (PREPROCESS_BLUR_KSIZE, PREPROCESS_BLUR_KSIZE), 0)
    binary = _binarize(crop)
    if binary is None:
        return None
    mask = _foreground_mask(binary)
    if mask is None:
        return None
    glyph = normalize_glyph(mask)
    if not np.any(glyph > 0.5):
        return None
    return glyph


def _rotate_matrix(matrix: list[list], k: int) -> list[list]:
    """``np.rot90`` on a rectangular nested list, including lists of candidates.

    A plain ``np.array`` would turn a grid of equal-length candidate lists into
    a 3-D array and rotate the wrong axis. An object array rotates the cells
    and leaves each cell's value untouched.
    """
    rows = len(matrix)
    cols = len(matrix[0])
    arr = np.empty((rows, cols), dtype=object)
    for r in range(rows):
        for c in range(cols):
            arr[r, c] = matrix[r][c]
    rotated = np.rot90(arr, int(k) % 4)
    return [
        [rotated[r, c] for c in range(rotated.shape[1])]
        for r in range(rotated.shape[0])
    ]


def _empty_grids(rows: int, cols: int):
    letters = [["?" for _ in range(cols)] for _ in range(rows)]
    confidence = [[0.0 for _ in range(cols)] for _ in range(rows)]
    candidates: list[list[list[LetterCandidate]]] = [
        [[] for _ in range(cols)] for _ in range(rows)
    ]
    return letters, confidence, candidates


def _fill_from_matches(rows: int, cols: int, valid: list[bool], matched: list[list[LetterCandidate]]):
    letters, confidence, candidates = _empty_grids(rows, cols)
    for row in range(rows):
        for col in range(cols):
            index = row * cols + col
            if not valid[index]:
                continue
            top = matched[index]
            letters[row][col] = top[0].letter
            confidence[row][col] = float(top[0].confidence)
            candidates[row][col] = top
    return letters, confidence, candidates


def _mean_confidence(confidence: list[list[float]]) -> float:
    total = 0.0
    count = 0
    for row in confidence:
        for value in row:
            total += float(value)
            count += 1
    if count == 0:
        return 0.0
    return total / count


def _exact_summary(results: list[WordResult]) -> tuple[int, int]:
    found = [item for item in results if item.found]
    return len(found), sum(len(item.word) for item in found)


def _map_result(result: WordResult, rows: int, cols: int, k: int) -> WordResult:
    if not result.found or not result.path:
        return WordResult(word=result.word, found=False, uncertain=False)
    path = [map_cell_to_original(r, c, rows, cols, k) for r, c in result.path]
    if len(path) >= 2:
        direction = (path[1][0] - path[0][0], path[1][1] - path[0][1])
    else:
        direction = (0, 0)
    return WordResult(
        word=result.word,
        found=True,
        start_cell=path[0],
        direction=direction,
        path=path,
        uncertain=result.uncertain,
    )


def _normalize_words(words: list[str]) -> list[str]:
    cleaned: list[str] = []
    for raw in words:
        word = str(raw).strip().upper()
        if word and all("A" <= ch <= "Z" for ch in word):
            cleaned.append(word)
        else:
            logger.warning("Dropping non A-Z word passed to analyze: %r", raw)
    return cleaned


def analyze(
    grid_result: GridResult,
    words: list[str],
    use_secondary_features: bool = True,
    tolerant: bool = True,
    all_occurrences: bool = False,
    matcher: TemplateMatcher | None = None,
    search_results: bool = True,
) -> tuple[LetterGrid, list[WordResult]] | None:
    """Read ``grid_result`` and search ``words``.

    Returns ``None`` when ``found`` is false, without reading any other field.
    Otherwise ``(LetterGrid, word results)`` in T2's original cell indexing.
    ``LetterGrid.orientation`` is the k that uprights the grid. The upright
    letter matrix is ``np.rot90(letters, orientation)``.
    """
    if not grid_result.found:
        return None

    rows = int(grid_result.rows)
    cols = int(grid_result.cols)
    bounds = _get_cell_bounds(grid_result)
    image = grid_result.warped_grid
    assert image is not None

    # Clean the picture first: remove the grid lines and move every box onto its
    # letter, so a warp that is a few pixels off does not cut letters in half.
    gray = _as_gray_u8(image)
    cell_px = typical_cell_px(bounds)
    gray = remove_grid_lines(gray, cell_px)
    shifts = estimate_cell_shifts(gray, bounds, rows, cols)
    height, width = gray.shape[:2]

    glyphs: list[np.ndarray | None] = []
    valid: list[bool] = []
    hole_counts = np.zeros(rows * cols, dtype=np.float32)
    for row in range(rows):
        for col in range(cols):
            x0, y0, x1, y1 = bounds[(row, col)]
            dx, dy = shifts[(row, col)]
            x0, x1 = max(0, x0 + dx), min(width, x1 + dx)
            y0, y1 = max(0, y0 + dy), min(height, y1 + dy)
            cell = gray[y0:y1, x0:x1]
            glyph = extract_glyph(cell) if cell.size else None
            glyphs.append(glyph)
            valid.append(glyph is not None)
            if glyph is not None:
                hole_counts[row * cols + col] = float(count_holes(glyph))

    base = np.zeros((rows * cols, GLYPH_SIZE, GLYPH_SIZE), dtype=np.float32)
    for index, glyph in enumerate(glyphs):
        if glyph is not None:
            base[index] = glyph
    batch = np.concatenate([np.rot90(base, k, axes=(1, 2)) for k in range(4)])
    holes_batch = np.concatenate([hole_counts, hole_counts, hole_counts, hole_counts])

    if matcher is None:
        matcher = TemplateMatcher(use_secondary_features=use_secondary_features)
    elif matcher.use_secondary_features != use_secondary_features:
        matcher = TemplateMatcher(use_secondary_features=use_secondary_features)
    matched = matcher.match_batch(batch, hole_counts=holes_batch, top_k=SEARCH_TOP_K)

    per_k: list[dict] = []
    n_cells = rows * cols
    for k in range(4):
        slice_k = matched[k * n_cells: (k + 1) * n_cells]
        letters, confidence, candidates = _fill_from_matches(rows, cols, valid, slice_k)
        per_k.append({
            "letters": letters,
            "confidence": confidence,
            "candidates": candidates,
            "upright_letters": _rotate_matrix(letters, k),
            "upright_confidence": _rotate_matrix(confidence, k),
            "upright_candidates": _rotate_matrix(candidates, k),
            "mean_confidence": _mean_confidence(confidence),
        })

    search_words = _normalize_words(list(words))
    exact_counts: list[int] = []
    exact_lengths: list[int] = []
    for k in range(4):
        exact = find_words(per_k[k]["upright_letters"], search_words, tolerant=False)
        count, length = _exact_summary(exact)
        exact_counts.append(count)
        exact_lengths.append(length)

    tolerant_counts = None
    if tolerant and max(exact_counts) == 0:
        tolerant_counts = []
        for k in range(4):
            fuzzy = find_words(
                per_k[k]["upright_letters"],
                search_words,
                candidates=per_k[k]["upright_candidates"],
                confidence=per_k[k]["upright_confidence"],
                tolerant=True,
            )
            tolerant_counts.append(sum(item.found for item in fuzzy))

    k_star = choose_orientation(
        exact_counts,
        exact_lengths,
        [item["mean_confidence"] for item in per_k],
        tolerant_counts,
    )
    logger.debug(
        "Orientation k=%d exact_counts=%s lengths=%s",
        k_star, exact_counts, exact_lengths,
    )

    chosen = per_k[k_star]
    final = find_words(
        chosen["upright_letters"],
        search_words,
        candidates=chosen["upright_candidates"],
        confidence=chosen["upright_confidence"],
        tolerant=tolerant,
        all_occurrences=all_occurrences,
    ) if search_results else []
    mapped = [_map_result(item, rows, cols, k_star) for item in final]
    letter_grid = LetterGrid(
        letters=chosen["letters"],
        confidence=chosen["confidence"],
        # The search used SEARCH_TOP_K candidates; the output keeps the documented top TOP_K.
        candidates=[[cell[:TOP_K] for cell in row] for row in chosen["candidates"]],
        orientation=k_star,
    )
    return letter_grid, mapped
