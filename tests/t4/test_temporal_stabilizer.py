"""
tests/t4/test_temporal_stabilizer.py - unit tests for t4/temporal_stabilizer.py.

Run from the repository root:  pytest tests/t4/test_temporal_stabilizer.py -v
T3 readings are mocked with the real LetterGrid / LetterCandidate models.
"""
from __future__ import annotations

import dataclasses
import string
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from common.config import TRACKING_CFG  # noqa: E402
from common.models import LetterCandidate, LetterGrid  # noqa: E402
from t4.temporal_stabilizer import TemporalStabilizer  # noqa: E402

CFG = dataclasses.replace(TRACKING_CFG, vote_window=5, vote_min_frames=2, swap_confirm_frames=3)
GOOD = dict(blur_score=CFG.blur_threshold + 50.0, motion_px=0.5)
ABC = np.array(list(string.ascii_uppercase))


def truth(rows=8, cols=8, seed=0) -> np.ndarray:
    return ABC[np.random.default_rng(seed).integers(0, 26, (rows, cols))]


def quarter_mask(shape) -> np.ndarray:
    m = np.zeros(shape, bool)
    m[shape[0] * 3 // 4:, :] = True                       # bottom 25% of the cells (hand)
    return m


def make_grid(letters, orient=0, hide=None, noise=0.0, garbage=None, rng=None, conf=0.9) -> LetterGrid:
    """A fresh T3-like reading. hide -> '?'/0.0, noise -> random wrong letters, garbage -> mask of wrong letters."""
    L, C = letters.copy(), np.full(letters.shape, conf)
    rng = rng or np.random.default_rng(0)
    for mask, c in ((rng.random(L.shape) < noise if noise else None, 0.5), (garbage, 0.9)):
        if mask is not None:
            L[mask] = ABC[rng.integers(0, 26, int(mask.sum()))]
            C[mask] = c
    if hide is not None:
        L[hide], C[hide] = "?", 0.0
    cands = [[[LetterCandidate(str(L[r, c]), float(C[r, c])),
               LetterCandidate(str(ABC[(ord(L[r, c]) - 65 + 1) % 26]) if L[r, c] != "?" else "?", 0.5),
               LetterCandidate(str(ABC[(ord(L[r, c]) - 65 + 2) % 26]) if L[r, c] != "?" else "?", 0.4)]
              for c in range(L.shape[1])] for r in range(L.shape[0])]
    return LetterGrid(L.tolist(), C.tolist(), cands, orient)


def feed(st, grid, **kw):
    return st.update(grid, **{**GOOD, **kw})


def run(st, n, make):
    """Feed n readings built by make(i); returns the list of results."""
    return [feed(st, make(i)) for i in range(n)]


def settled(letters=None, **kw):
    st = TemporalStabilizer(CFG)
    letters = truth() if letters is None else letters
    res = run(st, 12, lambda i: make_grid(letters, **kw))
    assert st.ready
    return st, letters, res


# ---- gating and stale readings --------------------------------------------------
def test_blurry_or_moving_frames_are_never_used():
    st = TemporalStabilizer(CFG)
    g = truth()
    assert not feed(st, make_grid(g), blur_score=CFG.blur_threshold - 1).used
    assert not feed(st, make_grid(g), motion_px=CFG.stable_motion_px + 1).used
    assert feed(st, make_grid(g)).used


def test_frozen_t3_reading_counts_once():
    st, g = TemporalStabilizer(CFG), make_grid(truth())
    res = [feed(st, g) for _ in range(30)]               # same object every frame (T3 re-read freeze)
    assert res[0].used and not any(r.used for r in res[1:])
    assert not st.ready


# ---- voting ---------------------------------------------------------------------
def test_clean_stream_publishes_once():
    st, g, res = settled()
    assert sum(r.grid_changed for r in res) == 1
    assert st.stable_grid.letters == g.tolist()
    assert not any(r.paper_swapped for r in res)


def test_noisy_readings_are_voted_out():
    st, g, rng = TemporalStabilizer(CFG), truth(), np.random.default_rng(3)
    run(st, 25, lambda i: make_grid(g, noise=0.10, rng=rng))
    assert st.ready and st.stable_grid.letters == g.tolist()


def test_vote_is_confidence_weighted_not_plain_majority():
    g, st = truth(), TemporalStabilizer(CFG)
    def mk(i):                                           # cell (0,0): O x3 at 0.35 vs G x2 at 0.95 per window
        x = g.copy()
        x[0, 0] = "O" if i % 2 == 0 else "G"
        grid = make_grid(x)
        grid.confidence[0][0] = 0.35 if i % 2 == 0 else 0.95
        return grid
    run(st, 25, mk)
    assert st.ready and st.stable_grid.letters[0][0] == "G"


def test_late_correction_republishes():
    g, st = truth(), TemporalStabilizer(CFG)
    wrong = g.copy()
    wrong[0, 0] = "O" if g[0, 0] != "O" else "G"
    res = run(st, 10, lambda i: make_grid(wrong)) + run(st, 14, lambda i: make_grid(g))
    assert st.stable_grid.letters[0][0] == g[0, 0]
    assert sum(r.grid_changed for r in res) == 2


# ---- occlusion --------------------------------------------------------------------
def test_hand_does_not_erase_a_correct_reading():
    st, g, _ = settled()
    hide = quarter_mask(g.shape)
    res = run(st, 20, lambda i: make_grid(g, hide=hide))
    assert st.ready and st.stable_grid.letters == g.tolist()
    assert not any(r.paper_swapped or r.grid_changed for r in res)


def test_hand_present_at_start_then_removed():
    st, g = TemporalStabilizer(CFG), truth()
    hide = quarter_mask(g.shape)
    early = run(st, 8, lambda i: make_grid(g, hide=hide))
    assert not any(r.ready for r in early)               # 25% unreadable: not ready yet
    run(st, 14, lambda i: make_grid(g))
    assert st.ready and st.stable_grid.letters == g.tolist()


def test_wrong_letters_on_a_covered_quarter_do_not_cause_a_swap():
    st, g, _ = settled()
    mask, rng = quarter_mask(g.shape), np.random.default_rng(5)
    res = run(st, 30, lambda i: make_grid(g, garbage=mask, rng=rng))
    assert not any(r.paper_swapped for r in res)         # 25% differing < swap_cell_diff_ratio
    assert st.stable_grid.letters == g.tolist()


# ---- orientation ------------------------------------------------------------------
def test_occluded_frames_with_other_orientation_are_ignored():
    st, g, _ = settled()
    heavy = np.zeros(g.shape, bool)
    heavy[:5, :] = True                                  # 62% hidden
    res = run(st, 10, lambda i: make_grid(g, orient=2, hide=heavy))
    assert not any(r.used or r.paper_swapped for r in res)
    assert st.stable_grid.orientation == 0 and st.stable_grid.letters == g.tolist()


def test_persistent_good_orientation_change_is_adopted_without_swap():
    st, g, _ = settled()
    rot = np.rot90(g, 2)
    res = run(st, 14, lambda i: make_grid(rot, orient=2))
    assert not any(r.paper_swapped for r in res)
    assert st.ready and st.stable_grid.orientation == 2 and st.stable_grid.letters == rot.tolist()
    assert any(r.grid_changed for r in res)


# ---- paper swap -------------------------------------------------------------------
def test_different_sheet_is_a_swap_after_the_confirm_frames():
    st, _, _ = settled()
    other = truth(seed=1)
    res = run(st, 3, lambda i: make_grid(other))
    assert [r.paper_swapped for r in res] == [False, False, True]
    run(st, 12, lambda i: make_grid(other))
    assert st.ready and st.stable_grid.letters == other.tolist()


def test_grid_size_change_is_a_swap():
    st, _, _ = settled()
    res = run(st, 3, lambda i: make_grid(truth(10, 10, seed=2)))
    assert res[-1].paper_swapped


def test_single_bad_frame_is_not_a_swap():
    st, g, _ = settled()
    res = [feed(st, make_grid(truth(seed=9))), feed(st, make_grid(g)), feed(st, make_grid(truth(seed=9))),
           feed(st, make_grid(g))]
    assert not any(r.paper_swapped for r in res)
    assert st.stable_grid.letters == g.tolist()


# ---- output contract -------------------------------------------------------------------
def test_published_grid_is_a_valid_letter_grid_for_find_words():
    st, g, _ = settled()
    out = st.stable_grid
    assert isinstance(out, LetterGrid) and isinstance(out.orientation, int)
    assert len(out.letters) == len(out.confidence) == len(out.candidates) == g.shape[0]
    assert all(isinstance(ch, str) for row in out.letters for ch in row)
    for r in range(g.shape[0]):
        for c in range(g.shape[1]):
            cands = out.candidates[r][c]
            assert 1 <= len(cands) <= 3 and cands[0].letter == out.letters[r][c]
            assert 0.0 <= out.confidence[r][c] <= 1.0


def test_reset_clears_everything():
    st, _, _ = settled()
    st.reset()
    assert not st.ready and st.stable_grid is None