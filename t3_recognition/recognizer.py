"""Pipeline-facing wrapper around ``analyze`` (what ``main.py`` calls).

``main.py`` hands T3 one frame at a time, but reading a grid is the expensive
part of T3 (tens of milliseconds) and the letters on the paper do not change
from frame to frame. So the wrapper:

* skips blurry frames (blur closes the holes of B/P/R and hurts the reading),
* reads the grid once, then keeps that result and re-reads only every
  ``reread_every`` frames,
* keeps the better reading: a re-read that finds fewer words (a hand moved, the
  frame was shaky) does not replace a good one, so the drawn lines do not
  flicker. After ``MAX_WORSE_READS`` worse readings in a row the new one is
  accepted anyway, in case the sheet itself was swapped,
* forgets the result as soon as T2 loses the grid, or finds another grid size.

It does not import T1 or T2: ``packet`` and ``grid`` are only read for
``blur_score``, ``frame_id``, ``found``, ``rows`` and ``cols``.
"""

from __future__ import annotations

import logging

import numpy as np

from common.config import PREPROCESS_CFG, T3_REREAD_EVERY_FRAMES
from common.models import GridResult, LetterGrid, WordResult

from .letter_reader import analyze
from .template_matcher import GLYPH_SIZE, TemplateMatcher

LOGGER = logging.getLogger(__name__)

MAX_WORSE_READS = 2

T3Output = tuple[LetterGrid, list[WordResult]]


class T3Recognizer:
    def __init__(
        self,
        words: list[str],
        *,
        tolerant: bool = True,
        reread_every: int = T3_REREAD_EVERY_FRAMES,
        min_blur_score: float | None = None,
    ) -> None:
        self.words = list(words)
        self.tolerant = tolerant
        self.reread_every = max(1, int(reread_every))
        self.min_blur_score = (
            PREPROCESS_CFG.blur_threshold if min_blur_score is None else float(min_blur_score)
        )
        self._matcher = TemplateMatcher()
        self._last: T3Output | None = None
        self._last_frame_id: int | None = None
        self._last_size: tuple[int, int] | None = None
        self._worse_reads = 0
        self.skipped_blurry = False        # True when the last call refused a blurry frame

    def warm_up(self) -> None:
        """Build the template bank now (about 0.4 s) instead of on the first frame."""
        self._matcher.match_batch(np.zeros((1, GLYPH_SIZE, GLYPH_SIZE), dtype=np.float32))

    def reset(self) -> None:
        self._last = None
        self._last_frame_id = None
        self._last_size = None
        self._worse_reads = 0

    @property
    def last(self) -> T3Output | None:
        return self._last

    def recognize(self, packet, grid: GridResult | None) -> T3Output | None:
        """Result for this frame, or ``None`` when there is nothing to show yet."""
        self.skipped_blurry = False
        if grid is None or not grid.found:
            self.reset()
            return None

        size = (int(grid.rows), int(grid.cols))
        if self._last is not None and size != self._last_size:
            self.reset()                                   # a different grid: read it again

        frame_id = int(getattr(packet, "frame_id", 0))
        fresh_enough = (
            self._last is not None
            and self._last_frame_id is not None
            and 0 <= frame_id - self._last_frame_id < self.reread_every
        )
        if fresh_enough:
            return self._last

        blur = float(getattr(packet, "blur_score", float("inf")))
        if blur < self.min_blur_score:
            self.skipped_blurry = True
            return self._last                              # keep showing the last good reading

        result = analyze(grid, self.words, tolerant=self.tolerant, matcher=self._matcher)
        if result is None:
            return self._last
        if self._last is not None:
            before = sum(r.found for r in self._last[1])
            now = sum(r.found for r in result[1])
            if now < before and self._worse_reads < MAX_WORSE_READS:
                self._worse_reads += 1
                self._last_frame_id = frame_id             # wait a full period before trying again
                LOGGER.debug("Re-read found %d words, keeping the earlier %d.", now, before)
                return self._last
        self._worse_reads = 0
        self._last, self._last_frame_id, self._last_size = result, frame_id, size
        return result
