"""
t4/temporal_stabilizer.py - temporal voting over T3 letter readings.

Turns the noisy per-frame LetterGrid stream of T3 into ONE stable grid:

    * Frame gating: blurry frames (blur_score < blur_threshold) and frames where
      the paper still moves (motion_px >= stable_motion_px) are never used.
    * Stale readings: T3Recognizer re-reads only every few frames and returns
      the SAME object in between. A reading that is the same object as the
      previous one is ignored, otherwise one sample would fill the whole window.
      (In READ, configure T3 to re-read every frame for a fast settle time.)
    * Voting: per cell, confidence-weighted majority over a sliding window of
      `vote_window` frames. "?" (empty/occluded) and low-confidence readings
      abstain. A cell needs `vote_min_frames` votes to be decided.
    * Occlusion safety: a decided cell is NEVER reverted to "?" because a hand
      covers it; it only changes when another letter wins the window vote.
    * Orientation: frames whose orientation differs from the locked one are
      skipped; a new orientation is adopted only after `swap_confirm_frames`
      consecutive well-covered frames (no paper_swapped in that case).
    * Paper swap: a frame differs from the stable grid when its shape changed or
      >= swap_cell_diff_ratio of the comparable cells disagree. The ratio is
      above the 25% occlusion limit, and it must hold for `swap_confirm_frames`
      consecutive frames, so a hand or a single bad frame cannot trigger it.
    * Output: `grid_changed` is True only when the published letter matrix
      changes (first publish included), so find_words() is not re-run needlessly.

The published grid is a real common.models.LetterGrid (letters, confidence,
top-3 candidates merged over the window, orientation), ready for find_words().
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Any, Deque, List, Optional, Tuple

import numpy as np

from common.config import TRACKING_CFG, TrackingConfig
from common.models import LetterCandidate, LetterGrid

_UNKNOWN = "?"
# Module-level tuning constants (kept out of common/config.py on purpose).
_MIN_VOTE_CONF = 0.30         # readings below this confidence abstain
_MIN_COMPARABLE = 0.30        # min fraction of cells comparable before judging a swap
_ORIENT_MIN_COVERAGE = 0.90   # a frame must be this readable to change the orientation
_READY_MIN_COVERAGE = 0.90    # min fraction of decided cells to call the grid ready


@dataclass(slots=True)
class StabilizerResult:
    used: bool                               # the frame was accepted into the vote
    ready: bool                              # letters settled (state machine: letters_ready)
    grid_changed: bool = False               # published matrix changed on this call
    paper_swapped: bool = False              # a different sheet was detected
    grid: Optional[LetterGrid] = None        # last published stable grid (None until ready once)
    coverage: float = 0.0                    # fraction of decided cells in the stable matrix
    reason: str = ""


class _Frame:
    """One parsed T3 reading."""
    __slots__ = ("letters", "conf", "valid", "orient", "cands")

    def __init__(self, letters, conf, valid, orient, cands):
        self.letters, self.conf, self.valid, self.orient, self.cands = letters, conf, valid, orient, cands

    @property
    def shape(self) -> Tuple[int, int]:
        return self.letters.shape

    def cell_candidates(self, r: int, c: int) -> list:
        try:
            out = [x for x in self.cands[r][c] if x.letter and x.letter != _UNKNOWN]
            if out:
                return out
        except (TypeError, IndexError, AttributeError):
            pass
        return [LetterCandidate(str(self.letters[r, c]), float(self.conf[r, c]))]


class TemporalStabilizer:
    def __init__(self, cfg: TrackingConfig = TRACKING_CFG) -> None:
        self.cfg = cfg
        self.reset()

    # ------------------------------------------------------------------ state
    def reset(self) -> None:
        self._last_grid: Any = None
        self._begin(None)

    def _begin(self, frame: Optional[_Frame]) -> None:
        """Start a fresh vote (also used after a swap / re-orientation)."""
        self._window: Deque[_Frame] = deque(maxlen=self.cfg.vote_window)
        self._shape = frame.shape if frame else None
        self._orient = frame.orient if frame else 0
        self._letters = np.full(self._shape, _UNKNOWN, dtype="<U1") if frame else None
        self._conf = np.zeros(self._shape) if frame else None
        self._unchanged = 0
        self._ready = False
        self._published: Optional[LetterGrid] = None
        self._published_letters: Optional[np.ndarray] = None
        self._swap_streak = 0
        self._orient_cand: Optional[int] = None
        self._orient_streak = 0

    @property
    def ready(self) -> bool:
        return self._ready

    @property
    def stable_grid(self) -> Optional[LetterGrid]:
        return self._published

    def is_readable(self, blur_score: float, motion_px: float) -> bool:
        """Blur / stability gate: only sharp frames of a steady paper may be read."""
        return blur_score >= self.cfg.blur_threshold and motion_px < self.cfg.stable_motion_px

    # ----------------------------------------------------------------- update
    def update(self, grid: Any, blur_score: float, motion_px: float) -> StabilizerResult:
        """Feed one T3 reading (duck-typed LetterGrid) together with this frame's blur and motion."""
        if not self.is_readable(blur_score, motion_px):
            return self._result(False, reason="not_readable")
        if grid is None or grid is self._last_grid:
            return self._result(False, reason="stale_or_missing")
        frame = self._parse(grid)
        if frame is None:
            return self._result(False, reason="bad_grid")
        self._last_grid = grid

        swapped = False
        if self._shape is None:
            self._begin(frame)
        else:
            hit: Optional[bool] = None
            if frame.shape != self._shape:
                hit = True
            elif frame.orient != self._orient:
                if not self._adopt_orientation(frame):
                    return self._result(False, reason="orientation_mismatch")
                self._begin(frame)                      # re-oriented sheet: restart the vote, not a swap
            else:
                self._orient_streak, self._orient_cand = 0, None
                hit = self._differs(frame)
            if hit is True:
                self._swap_streak += 1
                if self._swap_streak < self.cfg.swap_confirm_frames:
                    return self._result(False, reason="swap_suspect")
                swapped = True
                self._begin(frame)
            elif hit is False:
                self._swap_streak = 0
        return self._add(frame, swapped)

    # --------------------------------------------------------------- internals
    @staticmethod
    def _parse(grid: Any) -> Optional[_Frame]:
        try:
            letters = np.char.upper(np.array(grid.letters, dtype="<U1"))
            conf = np.array(grid.confidence, dtype=float)
        except (TypeError, ValueError, AttributeError):
            return None
        if letters.ndim != 2 or letters.shape != conf.shape or letters.size == 0:
            return None
        valid = (letters != _UNKNOWN) & (letters != "") & (conf >= _MIN_VOTE_CONF)
        orient = int(getattr(grid, "orientation", 0)) % 4
        return _Frame(letters, conf, valid, orient, getattr(grid, "candidates", None))

    def _adopt_orientation(self, frame: _Frame) -> bool:
        """True once a different orientation was seen on enough well-covered frames in a row."""
        if frame.valid.mean() < _ORIENT_MIN_COVERAGE:
            return False                                # occluded frame: orientation guess is unreliable
        if frame.orient == self._orient_cand:
            self._orient_streak += 1
        else:
            self._orient_cand, self._orient_streak = frame.orient, 1
        return self._orient_streak >= self.cfg.swap_confirm_frames

    def _differs(self, frame: _Frame) -> Optional[bool]:
        """Does this frame disagree with the stable grid? None = too few comparable cells to tell."""
        comparable = (self._letters != _UNKNOWN) & frame.valid
        if comparable.mean() < _MIN_COMPARABLE:
            return None
        diff = float((frame.letters != self._letters)[comparable].mean())
        return diff >= self.cfg.swap_cell_diff_ratio

    def _add(self, frame: _Frame, swapped: bool) -> StabilizerResult:
        self._window.append(frame)
        changed = self._vote()
        self._unchanged = 0 if changed else self._unchanged + 1
        coverage = float((self._letters != _UNKNOWN).mean())
        self._ready = self._unchanged >= self.cfg.vote_window and coverage >= _READY_MIN_COVERAGE
        grid_changed = False
        if self._ready and (self._published_letters is None
                            or not np.array_equal(self._letters, self._published_letters)):
            self._published = self._build_grid()
            self._published_letters = self._letters.copy()
            grid_changed = True
        return self._result(True, grid_changed=grid_changed, swapped=swapped,
                            reason="swap" if swapped else "ok")

    def _vote(self) -> bool:
        """Confidence-weighted vote per cell. Returns True if any decided letter changed."""
        changed, need = False, self.cfg.vote_min_frames
        rows, cols = self._shape
        for r in range(rows):
            for c in range(cols):
                score, count = {}, {}
                for f in self._window:
                    if f.valid[r, c]:
                        ch = str(f.letters[r, c])
                        score[ch] = score.get(ch, 0.0) + float(f.conf[r, c])
                        count[ch] = count.get(ch, 0) + 1
                if not score:
                    continue                            # fully occluded: keep the previous decision
                best, cur = max(score, key=score.get), str(self._letters[r, c])
                if cur in score and score[cur] >= score[best]:
                    best = cur                          # ties keep the current decision
                if count[best] < need:
                    continue
                if best != cur:
                    self._letters[r, c] = best
                    changed = True
                self._conf[r, c] = score[best] / count[best]
        return changed

    def _merged_candidates(self, r: int, c: int) -> List[LetterCandidate]:
        """Stable letter first, then the best other candidates averaged over the window."""
        ch = str(self._letters[r, c])
        if ch == _UNKNOWN:
            return [LetterCandidate(_UNKNOWN, 0.0)]
        acc, n = {}, 0
        for f in self._window:
            if f.valid[r, c]:
                n += 1
                for cd in f.cell_candidates(r, c):
                    acc[cd.letter] = acc.get(cd.letter, 0.0) + float(cd.confidence)
        out = [LetterCandidate(ch, float(self._conf[r, c]))]
        if n:
            rest = sorted(((k, v / n) for k, v in acc.items() if k != ch), key=lambda t: -t[1])
            out += [LetterCandidate(k, float(v)) for k, v in rest[:2]]
        return out

    def _build_grid(self) -> LetterGrid:
        rows, cols = self._shape
        return LetterGrid(
            letters=[[str(self._letters[r, c]) for c in range(cols)] for r in range(rows)],
            confidence=[[float(self._conf[r, c]) for c in range(cols)] for r in range(rows)],
            candidates=[[self._merged_candidates(r, c) for c in range(cols)] for r in range(rows)],
            orientation=self._orient,
        )

    def _result(self, used: bool, grid_changed: bool = False, swapped: bool = False,
                reason: str = "") -> StabilizerResult:
        cov = float((self._letters != _UNKNOWN).mean()) if self._letters is not None else 0.0
        return StabilizerResult(used=used, ready=self._ready, grid_changed=grid_changed,
                                paper_swapped=swapped, grid=self._published, coverage=cov, reason=reason)