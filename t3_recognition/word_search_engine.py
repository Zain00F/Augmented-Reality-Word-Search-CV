"""Eight-direction word search on a letter matrix.

This module does not know about images or orientations. The reader hands it
the upright matrix; mapping the path back to T2's indexing is the reader's job.

Palindromes (RADAR, LEVEL) match in both directions and cover the same cells.
Those two hits are one occurrence. The one we keep is deterministic: walk
start cells in row-major order, try ``DIRECTIONS`` from east going clockwise,
and keep the first hit whose set of cells has not been seen yet. For a
left-to-right palindrome that means we report east, because its start cell is
visited before the west-going start cell.

Tolerant search runs only after exact search has failed for that word. A
substitution is allowed only in a cell whose confidence is below
``LOW_CONFIDENCE_THRESHOLD``, and only to a letter that is already in that
cell's top candidates. "?" (empty or occluded) is a wildcard and costs one
substitution. The budget depends on the word length (``substitution_budget``),
so a short word cannot be rewritten into something else. Hits are ranked by
fewer substitutions, then by the sum of the candidate confidences that were
used. Anything that would require editing a confident cell is rejected: that
is the guarantee that we do not announce a word that is not there.
"""

from __future__ import annotations

from pathlib import Path
import logging

from common.config import (
    LOW_CONFIDENCE_THRESHOLD,
    MAX_TOLERANT_SUBSTITUTIONS,
    NEAR_TIE_MARGIN,
    NEAR_TIE_MARGIN_LONG,
    TOLERANT_LONG_LENGTH,
    TOLERANT_MIN_LENGTH,
)
from common.models import LetterCandidate, WordResult

logger = logging.getLogger(__name__)

# Clockwise from east. Order matters: it is the palindrome tie-break.
DIRECTIONS: tuple[tuple[int, int], ...] = (
    (0, 1),
    (1, 1),
    (1, 0),
    (1, -1),
    (0, -1),
    (-1, -1),
    (-1, 0),
    (-1, 1),
)


def substitution_budget(word: str) -> int:
    """How many letters the tolerant search may change in this word.

    Short words have too many chance matches: with one letter free, about 5% of
    random 3-letter words that are NOT in a grid would be found. So words of
    fewer than TOLERANT_MIN_LENGTH letters are matched exactly only, words of
    TOLERANT_MIN_LENGTH letters may change one, and from TOLERANT_LONG_LENGTH
    on up to MAX_TOLERANT_SUBSTITUTIONS.
    """
    if len(word) < TOLERANT_MIN_LENGTH:
        return 0
    if len(word) < TOLERANT_LONG_LENGTH:
        return 1
    return MAX_TOLERANT_SUBSTITUTIONS


def near_tie_margin_for(word: str) -> float:
    """Longer words can afford a wider near-tie margin: more letters must match exactly."""
    return NEAR_TIE_MARGIN_LONG if len(word) >= TOLERANT_LONG_LENGTH else NEAR_TIE_MARGIN


def _is_az(word: str) -> bool:
    return len(word) > 0 and all("A" <= ch <= "Z" for ch in word)


def load_words(path: str | Path) -> list[str]:
    """Load a word list: strip, uppercase, drop blanks, drop non A–Z lines.

    Duplicates are removed and the first occurrence keeps its place, so the
    search result follows the file the student prepared.
    """
    text = Path(path).read_text(encoding="utf-8")
    seen: set[str] = set()
    words: list[str] = []
    for line in text.splitlines():
        raw = line.strip()
        if not raw:
            continue
        word = raw.upper()
        if not _is_az(word):
            logger.warning("Dropping non A-Z word-list entry: %r", raw)
            continue
        if word in seen:
            continue
        seen.add(word)
        words.append(word)
    return words


def _as_matrix(matrix) -> list[list[str]]:
    rows: list[list[str]] = []
    for row in matrix:
        rows.append([str(ch).upper() for ch in row])
    if not rows or not rows[0]:
        raise ValueError("The letter matrix is empty.")
    width = len(rows[0])
    if any(len(row) != width for row in rows):
        raise ValueError("The letter matrix must be rectangular.")
    return rows


def _first_letter_index(matrix: list[list[str]]) -> dict[str, list[tuple[int, int]]]:
    """Map each letter to the cells that contain it, in row-major order.

    Exact search only starts at cells equal to the first letter, which is
    what keeps a 16x16 grid cheap. Tolerant search cannot use this index,
    because the first letter itself may be the corrupted cell.
    """
    index: dict[str, list[tuple[int, int]]] = {}
    for row_index, row in enumerate(matrix):
        for col_index, letter in enumerate(row):
            index.setdefault(letter, []).append((row_index, col_index))
    return index


def _walk_exact(
    matrix: list[list[str]],
    start_row: int,
    start_col: int,
    row_step: int,
    col_step: int,
    word: str,
) -> list[tuple[int, int]] | None:
    rows = len(matrix)
    cols = len(matrix[0])
    path: list[tuple[int, int]] = []
    for offset, expected in enumerate(word):
        row = start_row + offset * row_step
        col = start_col + offset * col_step
        if row < 0 or col < 0 or row >= rows or col >= cols:
            return None
        if matrix[row][col] != expected:
            return None
        path.append((row, col))
    return path


def find_word_exact(matrix, word: str) -> list[list[tuple[int, int]]]:
    """Every exact occurrence of ``word``, first-letter index first.

    Each path runs from the first letter to the last. Two directions that
    cover the same cells (a palindrome) contribute one path: the one found
    first in row-major / ``DIRECTIONS`` order.
    """
    grid = _as_matrix(matrix)
    target = word.strip().upper()
    if not _is_az(target):
        return []
    index = _first_letter_index(grid)
    found: list[list[tuple[int, int]]] = []
    seen: set[frozenset[tuple[int, int]]] = set()
    for start_row, start_col in index.get(target[0], []):
        for row_step, col_step in DIRECTIONS:
            path = _walk_exact(grid, start_row, start_col, row_step, col_step, target)
            if path is None:
                continue
            key = frozenset(path)
            if key in seen:
                continue
            seen.add(key)
            found.append(path)
    return found


def _candidate_confidence(candidates, letter: str) -> float | None:
    if not candidates:
        return None
    for candidate in candidates:
        if isinstance(candidate, LetterCandidate):
            text, score = candidate.letter, candidate.confidence
        elif isinstance(candidate, (tuple, list)) and len(candidate) >= 2:
            text, score = str(candidate[0]), float(candidate[1])
        else:
            text, score = str(getattr(candidate, "letter", "")), float(getattr(candidate, "confidence", 0.0))
        if str(text).upper() == letter:
            return float(score)
    return None


def _cell_can_match(
    letter: str, confidence: float, candidates, expected: str, low: float, margin: float
) -> tuple[bool, int, float]:
    """Return (ok, substitutions_used, support).

    support is the candidate confidence spent on a substitution. Exact matches
    add no support; ranking only looks at support after the substitution count.

    A substitution needs the expected letter among the cell's candidates AND
    one of two reasons: the cell is unsure (``confidence < low``), or the
    expected letter almost ties with the one read (``confidence - score <=
    margin``; G read as O at 0.71 against 0.65). A confident cell where the
    expected letter is far behind is never changed.
    """
    if letter == expected:
        return True, 0, 0.0
    if letter == "?":
        return True, 1, 0.0
    score = _candidate_confidence(candidates, expected)
    if score is not None and (confidence < low or confidence - score <= margin):
        return True, 1, score
    return False, 0, 0.0


def _tolerant_hits(
    matrix: list[list[str]],
    word: str,
    candidates,
    confidence,
    low: float,
    margin: float,
) -> list[tuple[list[tuple[int, int]], int, float]]:
    rows = len(matrix)
    cols = len(matrix[0])
    budget = substitution_budget(word)
    if budget <= 0:
        return []
    hits: list[tuple[list[tuple[int, int]], int, float]] = []
    best_by_cells: dict[frozenset[tuple[int, int]], tuple[int, float, list[tuple[int, int]]]] = {}

    for start_row in range(rows):
        for start_col in range(cols):
            ok, _, _ = _cell_can_match(
                matrix[start_row][start_col],
                confidence[start_row][start_col],
                candidates[start_row][start_col],
                word[0],
                low,
                margin,
            )
            if not ok:
                continue
            for row_step, col_step in DIRECTIONS:
                path: list[tuple[int, int]] = []
                used = 0
                support = 0.0
                possible = True
                for offset, expected in enumerate(word):
                    row = start_row + offset * row_step
                    col = start_col + offset * col_step
                    if row < 0 or col < 0 or row >= rows or col >= cols:
                        possible = False
                        break
                    match, cost, extra = _cell_can_match(
                        matrix[row][col],
                        confidence[row][col],
                        candidates[row][col],
                        expected,
                        low,
                        margin,
                    )
                    if not match:
                        possible = False
                        break
                    used += cost
                    support += extra
                    if used > budget:
                        possible = False
                        break
                    path.append((row, col))
                # used == 0 would be an exact hit. Exact search already failed
                # for this word, so this branch should not run; ignore it so a
                # perfect alignment is never labelled uncertain.
                if not possible or used == 0:
                    continue
                key = frozenset(path)
                previous = best_by_cells.get(key)
                rank = (used, -support)
                if previous is None or rank < (previous[0], -previous[1]):
                    best_by_cells[key] = (used, support, path)

    for used, support, path in best_by_cells.values():
        hits.append((path, used, support))
    hits.sort(key=lambda item: (item[1], -item[2], item[0]))
    return hits


def _result_from_path(word: str, path: list[tuple[int, int]], uncertain: bool) -> WordResult:
    start = path[0]
    if len(path) >= 2:
        direction = (path[1][0] - path[0][0], path[1][1] - path[0][1])
    else:
        direction = (0, 0)
    return WordResult(
        word=word,
        found=True,
        start_cell=start,
        direction=direction,
        path=list(path),
        uncertain=uncertain,
    )


def _blank(word: str) -> WordResult:
    return WordResult(word=word, found=False)


def find_words(
    matrix,
    words: list[str],
    candidates=None,
    confidence=None,
    tolerant: bool = True,
    all_occurrences: bool = False,
    low_confidence: float | None = None,
    near_tie_margin: float | None = None,
) -> list[WordResult]:
    """Search ``words`` in file order.

    One ``WordResult`` per input word, unless ``all_occurrences`` is set, in
    which case every distinct cell-set is its own result. Repeated entries in
    ``words`` are searched again (they are not silently merged); ``load_words``
    is what dedupes a file. Crossing words need no special case: each word
    keeps its own path, and shared cells may appear in both.
    """
    grid = _as_matrix(matrix)
    rows = len(grid)
    cols = len(grid[0])
    low = LOW_CONFIDENCE_THRESHOLD if low_confidence is None else float(low_confidence)
    forced_margin = None if near_tie_margin is None else float(near_tie_margin)

    if confidence is None:
        confidence_grid = [[1.0 for _ in range(cols)] for _ in range(rows)]
    else:
        confidence_grid = [[float(value) for value in row] for row in confidence]
    if candidates is None:
        candidate_grid = [[[] for _ in range(cols)] for _ in range(rows)]
    else:
        candidate_grid = [[list(cell) for cell in row] for row in candidates]

    results: list[WordResult] = []
    for raw_word in words:
        word = str(raw_word).strip().upper()
        if not _is_az(word):
            logger.warning("Skipping non A-Z search word: %r", raw_word)
            results.append(_blank(str(raw_word)))
            continue

        exact_paths = find_word_exact(grid, word)
        if exact_paths:
            chosen = exact_paths if all_occurrences else exact_paths[:1]
            for path in chosen:
                results.append(_result_from_path(word, path, uncertain=False))
            continue

        if not tolerant:
            results.append(_blank(word))
            continue

        hits = _tolerant_hits(
            grid, word, candidate_grid, confidence_grid, low,
            near_tie_margin_for(word) if forced_margin is None else forced_margin,
        )
        if not hits:
            results.append(_blank(word))
            continue
        chosen_hits = hits if all_occurrences else hits[:1]
        for path, _used, _support in chosen_hits:
            results.append(_result_from_path(word, path, uncertain=True))
    return results




