"""Template matching for capital letters A–Z.

Templates are rasterised from OpenCV's Hershey fonts at runtime. Nothing is
learned from the test images: the same ``normalize_glyph`` function prepares
both the templates and every cell, then zero-mean normalised cross-correlation
(the quantity behind ``cv2.TM_CCOEFF_NORMED``) ranks them.

A second, non-learned check separates look-alike shapes. Hole count, ink
aspect ratio, Q-tail asymmetry and the straight left stem (D vs O) are measured on the generated templates
(median across fonts and stroke widths) and compared with the same measurement
on the cell. The hole count is rotation-invariant, so the reader computes it
once per cell and reuses it for all four orientations.
"""

from __future__ import annotations

from functools import lru_cache
import logging

import cv2
import numpy as np

from common.config import (
    ASPECT_FREE_REL,
    ASPECT_PENALTY,
    GLYPH_BORDER_PX,
    GLYPH_SIZE,
    HOLE_COUNT_MISMATCH_PENALTY,
    HOLE_COUNT_TOLERANCE,
    HOLE_MIN_AREA_RATIO,
    HOLE_MISMATCH_PENALTY,
    INK_RESIZE_THRESHOLD,
    MATCH_BLUR_KSIZE,
    MATCH_BLUR_SIGMA,
    STEM_BAND,
    STEM_PENALTY,
    STEM_TOLERANCE_PX,
    TAIL_PENALTY,
    TAIL_REGION_START,
    TEMPLATE_CANVAS_PAD,
    TEMPLATE_FONT_SCALE,
    TEMPLATE_STROKE_RATIOS,
    TOP_K,
)
from common.models import LetterCandidate

logger = logging.getLogger(__name__)

ALPHABET = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"

# Four structurally different Hershey families. PLAIN and COMPLEX_SMALL are
# held out of this list on purpose so the report can measure them separately.
TEMPLATE_FONTS: tuple[int, ...] = (
    cv2.FONT_HERSHEY_SIMPLEX,
    cv2.FONT_HERSHEY_DUPLEX,
    cv2.FONT_HERSHEY_COMPLEX,
    cv2.FONT_HERSHEY_TRIPLEX,
)

HELD_OUT_FONTS: tuple[int, ...] = (
    cv2.FONT_HERSHEY_PLAIN,
    cv2.FONT_HERSHEY_COMPLEX_SMALL,
)


def normalize_glyph(binary_mask: np.ndarray) -> np.ndarray:
    """Scale a binary ink mask into the shared ``GLYPH_SIZE`` canvas.

    The tight bounding box is scaled by its longer side, keeping the aspect
    ratio, then centred. Templates and cell glyphs must both go through here;
    otherwise NCC would reward size instead of shape.

    A one-pixel border is left blank so hole detection can see a closed outer
    contour. Empty input returns an all-zero canvas (not ``None``) so callers
    can stack glyphs into one array.

    Returns float32 in {0, 1}, shape ``(GLYPH_SIZE, GLYPH_SIZE)``.
    """
    mask = np.asarray(binary_mask)
    if mask.ndim == 3:
        mask = cv2.cvtColor(mask, cv2.COLOR_BGR2GRAY)
    canvas = np.zeros((GLYPH_SIZE, GLYPH_SIZE), dtype=np.float32)
    ink = mask > 0
    if not np.any(ink):
        return canvas

    ys, xs = np.where(ink)
    crop = ink[ys.min(): ys.max() + 1, xs.min(): xs.max() + 1].astype(np.float32)
    height, width = crop.shape
    long_side = max(1, GLYPH_SIZE - 2 * GLYPH_BORDER_PX)
    scale = long_side / float(max(height, width))
    new_w = min(long_side, max(1, int(round(width * scale))))
    new_h = min(long_side, max(1, int(round(height * scale))))
    interpolation = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    resized = cv2.resize(crop, (new_w, new_h), interpolation=interpolation)
    binary = (resized >= INK_RESIZE_THRESHOLD).astype(np.float32)
    y0 = (GLYPH_SIZE - new_h) // 2
    x0 = (GLYPH_SIZE - new_w) // 2
    canvas[y0: y0 + new_h, x0: x0 + new_w] = binary
    return canvas


def normalized_cross_correlation(image: np.ndarray, template: np.ndarray) -> float:
    """Zero-mean NCC of two equal-sized images, in [-1, 1].

    This is the same score as ``cv2.matchTemplate(..., TM_CCOEFF_NORMED)``
    when the template has the same shape as the image (one comparison, not a
    sliding window). Subtracting the mean is what makes the score survive a
    global brightness shift; dividing by the energy is what makes it survive
    contrast. A blank image has no shape, so its score is defined as 0.
    """
    left = np.asarray(image, dtype=np.float32).ravel()
    right = np.asarray(template, dtype=np.float32).ravel()
    if left.shape != right.shape:
        raise ValueError(
            f"NCC needs equal shapes, got {image.shape} and {template.shape}."
        )
    left = left - float(left.mean())
    right = right - float(right.mean())
    left_energy = float(np.linalg.norm(left))
    right_energy = float(np.linalg.norm(right))
    if left_energy < 1e-8 or right_energy < 1e-8:
        return 0.0
    return float(np.dot(left, right) / (left_energy * right_energy))


def count_holes(glyph: np.ndarray) -> int:
    """Count interior holes with ``RETR_CCOMP``.

    A hole is a contour whose parent is another contour (the ink) and whose
    area is large enough to be a real counter (the inside of O, A, B, …)
    rather than a one-pixel gap. The glyph is padded by one background pixel
    first: a stroke that touches the canvas edge would otherwise merge with
    the border and hide its hole. Rotation does not change this count.
    """
    ink = (np.asarray(glyph) > 0.5).astype(np.uint8)
    ink_area = int(ink.sum())
    if ink_area == 0:
        return 0
    padded = cv2.copyMakeBorder(ink, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
    contours, hierarchy = cv2.findContours(padded, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if hierarchy is None:
        return 0
    min_area = HOLE_MIN_AREA_RATIO * float(ink_area)
    holes = 0
    for contour, rel in zip(contours, hierarchy[0]):
        parent = int(rel[3])
        if parent < 0:
            continue
        if cv2.contourArea(contour) >= min_area:
            holes += 1
    return holes


def ink_aspect(glyph: np.ndarray) -> float:
    """Height / width of the ink bounding box. Tall strokes (I) score high."""
    ink = np.asarray(glyph) > 0.5
    if not np.any(ink):
        return 1.0
    ys, xs = np.where(ink)
    height = int(ys.max() - ys.min() + 1)
    width = int(xs.max() - xs.min() + 1)
    return float(height) / float(max(width, 1))


def tail_asymmetry(glyph: np.ndarray) -> float:
    """Lower-right ink minus lower-left ink, divided by total ink.

    A round O is symmetric, so this is near zero. Q's tail sits in the
    lower-right and pushes the value up. Raw lower-right mass is a poor
    feature on its own: every round letter puts ink in that quadrant. The
    difference against the opposite corner is the part that belongs to the tail.
    """
    image = np.asarray(glyph, dtype=np.float32)
    total = float(image.sum())
    if total <= 1e-8:
        return 0.0
    size = image.shape[0]
    y0 = int(size * TAIL_REGION_START)
    x0 = int(size * TAIL_REGION_START)
    lower_right = float(image[y0:, x0:].sum())
    lower_left = float(image[y0:, : size - x0].sum())
    return (lower_right - lower_left) / total


def stem_fraction(glyph: np.ndarray) -> float:
    """Fraction of the middle rows whose leftmost ink touches the left edge.

    D, B, P, R, E, F, H, K, L, N, M have a straight vertical stem on the left,
    so most rows start at the same column. O, Q, C, G and S curve away, so
    only a few rows do. Hole count cannot separate D from O (both have one
    hole); this can. Only the middle band of rows is used, because the top and
    bottom rows of a D also curve in.
    """
    return float(_batch_stem(np.asarray(glyph, dtype=np.float32)[None])[0])


def _thin_render(letter: str, font: int, pad: int) -> np.ndarray:
    """Rasterise the Hershey centre-line (1 px, LINE_8) on a white canvas.

    Only the 1-px line is drawn with OpenCV. Its ``thickness`` argument is NOT
    used to make strokes bolder, because OpenCV versions disagree on what a
    given thickness looks like (4.x draws a 3 px stroke for thickness 2, 5.x a
    1 px stroke; text sizes differ too). The stroke width is added afterwards
    with a dilation, so templates look the same on every OpenCV version.
    """
    scale = TEMPLATE_FONT_SCALE
    (text_w, text_h), baseline = cv2.getTextSize(letter, font, scale, 1)
    canvas = np.full((text_h + baseline + 2 * pad, text_w + 2 * pad), 255, dtype=np.uint8)
    cv2.putText(canvas, letter, (pad, pad + text_h), font, scale, 0, 1, cv2.LINE_8)
    return canvas


@lru_cache(maxsize=None)
def _cap_height_px(font: int) -> int:
    """Measured ink height of "H" for this font and scale (not getTextSize's guess)."""
    ys, _ = np.where(_thin_render("H", font, TEMPLATE_CANVAS_PAD) < 128)
    return int(ys.max() - ys.min() + 1)


def _render_letter(letter: str, font: int, stroke_ratio: float) -> np.ndarray:
    """Rasterise one letter as a binary mask (255 = ink).

    The stroke width is ``stroke_ratio`` times the font's cap height, so "bold"
    means the same thing for every font and every OpenCV version. The canvas
    pad grows if the ink (Q's tail) would touch the edge.
    """
    pad = TEMPLATE_CANVAS_PAD
    thin = None
    for _ in range(4):
        thin = _thin_render(letter, font, pad)
        ys, xs = np.where(thin < 128)
        if len(ys) == 0:
            break
        touches = (
            ys.min() <= 1 or xs.min() <= 1
            or ys.max() >= thin.shape[0] - 2 or xs.max() >= thin.shape[1] - 2
        )
        if not touches:
            break
        pad += 12
    assert thin is not None
    width = max(1, int(round(stroke_ratio * _cap_height_px(font))))
    width += 1 - width % 2                       # odd kernel keeps the stroke centred
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (width, width))
    ink = np.where(thin < 128, 255, 0).astype(np.uint8)
    return cv2.dilate(ink, kernel)


def _blur(glyph: np.ndarray) -> np.ndarray:
    return cv2.GaussianBlur(glyph, (MATCH_BLUR_KSIZE, MATCH_BLUR_KSIZE), MATCH_BLUR_SIGMA)


class _Bank:
    """Read-only template bank. Built once; never mutated afterwards."""

    def __init__(self) -> None:
        sharp_rows: list[np.ndarray] = []
        letter_ids: list[int] = []
        by_letter: dict[str, list[np.ndarray]] = {ch: [] for ch in ALPHABET}
        hole_samples: list[list[float]] = [[] for _ in ALPHABET]
        aspect_samples: list[list[float]] = [[] for _ in ALPHABET]
        tail_samples: list[list[float]] = [[] for _ in ALPHABET]
        stem_samples: list[list[float]] = [[] for _ in ALPHABET]

        for letter_index, letter in enumerate(ALPHABET):
            for font in TEMPLATE_FONTS:
                for stroke_ratio in TEMPLATE_STROKE_RATIOS:
                    raw = _render_letter(letter, font, float(stroke_ratio))
                    glyph = normalize_glyph(raw)
                    sharp_rows.append(glyph)
                    letter_ids.append(letter_index)
                    by_letter[letter].append(glyph)
                    hole_samples[letter_index].append(float(count_holes(glyph)))
                    aspect_samples[letter_index].append(ink_aspect(glyph))
                    tail_samples[letter_index].append(tail_asymmetry(glyph))
                    stem_samples[letter_index].append(stem_fraction(glyph))

        sharp = np.stack(sharp_rows).astype(np.float32)
        self.sharp = sharp
        self.blurred = np.stack([_blur(row) for row in sharp]).astype(np.float32)
        self.letter_ids = np.asarray(letter_ids, dtype=np.int32)
        self.by_letter = by_letter
        self.holes = np.asarray([float(np.median(v)) for v in hole_samples], dtype=np.float32)
        self.aspect = np.asarray([float(np.median(v)) for v in aspect_samples], dtype=np.float32)
        self.tail = np.asarray([float(np.median(v)) for v in tail_samples], dtype=np.float32)
        # The stem is compared with every template of the letter and the closest one
        # counts: a serif D (COMPLEX, TRIPLEX) has no straight left edge, a sans D
        # does, and the sheet may use either. A median over fonts would blur that.
        self.stem_by_template = np.asarray(stem_samples, dtype=np.float32)     # (26, templates per letter)
        self.stem = self.stem_by_template.max(axis=1)                          # straightest version, for the table
        logger.debug(
            "Built %d templates (%d fonts x %d stroke widths).",
            sharp.shape[0], len(TEMPLATE_FONTS), len(TEMPLATE_STROKE_RATIOS),
        )


@lru_cache(maxsize=1)
def _cached_bank(glyph_size: int, stroke_ratios: tuple[float, ...], border: int) -> _Bank:
    """Memoize the bank. The arguments are part of the key so a config change
    cannot silently reuse glyphs of the wrong size. The bank is a pure function
    of those constants: caching it is what keeps a 16x16 ``analyze`` call from
    re-rasterising 300 fonts every time T4 enters the READ state."""
    del glyph_size, stroke_ratios, border  # they only participate as the cache key
    return _Bank()


def _bank() -> _Bank:
    return _cached_bank(GLYPH_SIZE, tuple(TEMPLATE_STROKE_RATIOS), GLYPH_BORDER_PX)


def generate_templates() -> dict[str, list[np.ndarray]]:
    """Return ``{'A': [glyph, ...], ...}`` for the cached template set.

    Each glyph is the normalized float32 mask (not the blurred copy used for
    NCC). Treat the arrays as read-only.
    """
    return _bank().by_letter


def template_feature_table() -> dict[str, dict[str, float]]:
    """Median hole count, aspect and tail asymmetry per letter, and the largest left-stem fraction.

    These numbers are measured, not typed in. The report should show this
    table next to the confusion matrix so the secondary-feature story is
    checkable.
    """
    bank = _bank()
    table: dict[str, dict[str, float]] = {}
    for index, letter in enumerate(ALPHABET):
        table[letter] = {
            "holes": float(bank.holes[index]),
            "aspect": float(bank.aspect[index]),
            "tail": float(bank.tail[index]),
            "stem": float(bank.stem[index]),
        }
    return table


def _zncc_matrix(glyphs: np.ndarray, templates: np.ndarray) -> np.ndarray:
    """Pairwise zero-mean NCC, shape ``(N, M)``.

    Vectorised form of ``normalized_cross_correlation``: subtract the mean,
    L2-normalise each row, then one matrix product. Negative scores are kept
    here and clipped by the caller; a negative correlation is not a match.
    """
    left = glyphs.reshape(glyphs.shape[0], -1).astype(np.float32, copy=False)
    right = templates.reshape(templates.shape[0], -1).astype(np.float32, copy=False)
    left = left - left.mean(axis=1, keepdims=True)
    right = right - right.mean(axis=1, keepdims=True)
    left_energy = np.linalg.norm(left, axis=1, keepdims=True)
    right_energy = np.linalg.norm(right, axis=1, keepdims=True)
    np.maximum(left_energy, 1e-8, out=left_energy)
    np.maximum(right_energy, 1e-8, out=right_energy)
    left /= left_energy
    right /= right_energy
    return left @ right.T


def _batch_aspect(glyphs: np.ndarray) -> np.ndarray:
    ink = glyphs > 0.5
    rows_ink = ink.any(axis=2)
    cols_ink = ink.any(axis=1)
    size = glyphs.shape[1]
    y0 = rows_ink.argmax(axis=1)
    y1 = size - np.flip(rows_ink, axis=1).argmax(axis=1)
    x0 = cols_ink.argmax(axis=1)
    x1 = size - np.flip(cols_ink, axis=1).argmax(axis=1)
    height = np.maximum(y1 - y0, 1).astype(np.float32)
    width = np.maximum(x1 - x0, 1).astype(np.float32)
    aspect = height / width
    empty = ~rows_ink.any(axis=1)
    aspect[empty] = 1.0
    return aspect


def _batch_tail(glyphs: np.ndarray) -> np.ndarray:
    total = glyphs.sum(axis=(1, 2))
    size = glyphs.shape[1]
    y0 = int(size * TAIL_REGION_START)
    x0 = int(size * TAIL_REGION_START)
    lower_right = glyphs[:, y0:, x0:].sum(axis=(1, 2))
    lower_left = glyphs[:, y0:, : size - x0].sum(axis=(1, 2))
    diff = lower_right - lower_left
    out = np.zeros(glyphs.shape[0], dtype=np.float32)
    np.divide(diff, total, out=out, where=total > 1e-8)
    return out


def _batch_stem(glyphs: np.ndarray) -> np.ndarray:
    ink = glyphs > 0.5
    count, size = glyphs.shape[0], glyphs.shape[1]
    row_has_ink = ink.any(axis=2)                                   # (N, S)
    first_ink = np.where(row_has_ink, ink.argmax(axis=2), size)      # leftmost ink column per row
    out = np.zeros(count, dtype=np.float32)
    for index in range(count):
        rows = np.flatnonzero(row_has_ink[index])
        if rows.size == 0:
            continue
        top, bottom = rows.min(), rows.max()
        height = bottom - top + 1
        lo = int(round(top + STEM_BAND * height))
        hi = int(round(bottom + 1 - STEM_BAND * height))
        band = first_ink[index, lo:hi]
        band = band[band < size]
        if band.size == 0:
            continue
        left = first_ink[index, rows].min()
        out[index] = float(np.mean(band <= left + STEM_TOLERANCE_PX))
    return out


class TemplateMatcher:
    """Score many normalized glyphs against the cached A–Z bank."""

    def __init__(self, use_secondary_features: bool = True) -> None:
        self.use_secondary_features = use_secondary_features

    def match_batch(
        self,
        glyphs: np.ndarray,
        hole_counts: np.ndarray | None = None,
        top_k: int = TOP_K,
    ) -> list[list[LetterCandidate]]:
        """Match ``glyphs`` of shape ``(N, GLYPH_SIZE, GLYPH_SIZE)``.

        Returns, for each glyph, the top ``top_k`` (default ``TOP_K``) candidates sorted by
        descending confidence. Confidence is the best NCC for that letter
        (max over its fonts and stroke widths), optionally reduced when the
        secondary features disagree, then clipped to [0, 1].

        ``hole_counts``, when given, has shape ``(N,)`` and must already be
        computed on the un-rotated glyph: holes do not change when the reader
        tries the other three orientations. Aspect and tail are measured on
        the glyph as passed in, because those two features rotate with it.
        """
        glyphs = np.asarray(glyphs, dtype=np.float32)
        if glyphs.ndim != 3 or glyphs.shape[1:] != (GLYPH_SIZE, GLYPH_SIZE):
            raise ValueError(
                f"glyphs must have shape (N, {GLYPH_SIZE}, {GLYPH_SIZE}), got {glyphs.shape}."
            )
        count = glyphs.shape[0]
        if count == 0:
            return []

        bank = _bank()
        blurred = np.empty_like(glyphs)
        for index in range(count):
            blurred[index] = _blur(glyphs[index])
        scores = _zncc_matrix(blurred, bank.blurred)

        letter_scores = np.full((count, len(ALPHABET)), -1.0, dtype=np.float32)
        for letter_index in range(len(ALPHABET)):
            columns = bank.letter_ids == letter_index
            letter_scores[:, letter_index] = scores[:, columns].max(axis=1)
        # A negative correlation is "not this letter", not a negative confidence.
        np.clip(letter_scores, 0.0, 1.0, out=letter_scores)

        if self.use_secondary_features:
            if hole_counts is None:
                holes = np.asarray([count_holes(g) for g in glyphs], dtype=np.float32)
            else:
                holes = np.asarray(hole_counts, dtype=np.float32)
                if holes.shape != (count,):
                    raise ValueError(
                        f"hole_counts must have shape ({count},), got {holes.shape}."
                    )
            aspects = _batch_aspect(glyphs)
            tails = _batch_tail(glyphs)
            stems = _batch_stem(glyphs)
            letter_scores = _apply_feature_penalties(
                letter_scores, holes, aspects, tails, stems, bank
            )

        return _top_candidates(letter_scores, top_k)


def _apply_feature_penalties(
    letter_scores: np.ndarray,
    holes: np.ndarray,
    aspects: np.ndarray,
    tails: np.ndarray,
    stems: np.ndarray,
    bank: _Bank,
) -> np.ndarray:
    """Subtract a small penalty per feature that disagrees with the letter.

    Holes are compared in two steps. "Closed vs open" (has a hole or not) is
    the reliable part and carries the main penalty; blur and noise change the
    exact count (B's two holes merge into one) far more often than they close
    or open a shape, so a count-only mismatch gets a much smaller penalty.
    """
    cell_closed = (holes > 0)[:, None]
    letter_closed = (bank.holes > 0.5)[None, :]
    closed_mismatch = cell_closed != letter_closed
    hole_gap = np.abs(holes[:, None] - bank.holes[None, :])
    count_mismatch = (hole_gap >= HOLE_COUNT_TOLERANCE) & ~closed_mismatch
    hole_penalty = (
        closed_mismatch.astype(np.float32) * HOLE_MISMATCH_PENALTY
        + count_mismatch.astype(np.float32) * HOLE_COUNT_MISMATCH_PENALTY
    )

    letter_aspect = np.maximum(bank.aspect, 0.25)
    relative = np.abs(aspects[:, None] - bank.aspect[None, :]) / letter_aspect[None, :]
    aspect_penalty = np.clip(relative - ASPECT_FREE_REL, 0.0, 1.5).astype(np.float32) * ASPECT_PENALTY

    tail_penalty = np.abs(tails[:, None] - bank.tail[None, :]).astype(np.float32) * TAIL_PENALTY
    stem_gap = np.abs(stems[:, None, None] - bank.stem_by_template[None, :, :]).min(axis=2)
    stem_penalty = stem_gap.astype(np.float32) * STEM_PENALTY

    adjusted = letter_scores - hole_penalty - aspect_penalty - tail_penalty - stem_penalty
    np.clip(adjusted, 0.0, 1.0, out=adjusted)
    return adjusted


def _top_candidates(letter_scores: np.ndarray, top_k: int = TOP_K) -> list[list[LetterCandidate]]:
    """Top-K with alphabetical tie-break so the output does not depend on
    which letter ``argmax`` happens to meet first."""
    count, n_letters = letter_scores.shape
    k = min(top_k, n_letters)
    results: list[list[LetterCandidate]] = []
    order_letters = np.arange(n_letters)
    for row in letter_scores:
        # lexsort: the last key is the primary key. Higher score first,
        # then smaller letter index.
        ranking = np.lexsort((order_letters, -row))[:k]
        results.append([
            LetterCandidate(letter=ALPHABET[int(index)], confidence=float(row[index]))
            for index in ranking
        ])
    return results



