"""
tests/t4/test_tracker.py - integration tests for t4/tracker.py (the unified controller).

Run from the repository root:  pytest tests/t4/test_tracker.py -v
A synthetic sheet is rendered with the Scene helper of test_paper_tracker.py; T2 and
T3 are faked from ground truth (T2 orders corners relative to the screen, like the real one).
"""
from __future__ import annotations

import ast
import dataclasses
import sys
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
for p in (str(ROOT), str(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)

from common.config import TRACKING_CFG, WARP_CELL_PX  # noqa: E402
from common.models import GridResult, LetterCandidate, LetterGrid  # noqa: E402
from common.models import TrackerState as S  # noqa: E402
from t4.tracker import Tracker  # noqa: E402
from test_paper_tracker import Scene  # noqa: E402

CFG = dataclasses.replace(TRACKING_CFG, reanchor_interval_frames=40, reanchor_cooldown_frames=10,
                          stable_frames_required=3, vote_window=4, vote_min_frames=2,
                          swap_confirm_frames=3, read_timeout_frames=60)
ROWS, COLS = 8, 12            # reported grid size (the rendered sheet itself is square; only the numbers matter)


@dataclass
class FakeCell:
    row: int
    col: int
    bounds_warped: tuple
    center_warped: tuple
    center_original: tuple


def screen_order(dst: np.ndarray):
    """T2 convention: [TL, TR, BR, BL] relative to the SCREEN. Returns (ordered, shift vs the physical order)."""
    s, d = dst.sum(axis=1), dst[:, 1] - dst[:, 0]
    ordered = dst[[s.argmin(), d.argmin(), s.argmax(), d.argmax()]]
    return ordered.astype(np.float32), int(s.argmin())


def fake_t2(dst: np.ndarray, rows=ROWS, cols=COLS, mode="good") -> GridResult:
    if mode == "none":
        return GridResult(found=False, rejection_reason="no grid")
    ordered, shift = screen_order(dst + (200.0 if mode == "shifted" else 0.0))
    r, c = (rows, cols) if shift % 2 == 0 else (cols, rows)         # transposed after an odd quarter-turn
    if mode == "dims":
        r += 2
    w, h = c * WARP_CELL_PX, r * WARP_CELL_PX
    rect = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    H = cv2.getPerspectiveTransform(rect, ordered).astype(np.float64)
    cells = [[FakeCell(i, j, (), (j * WARP_CELL_PX + 24.0, i * WARP_CELL_PX + 24.0), (0.0, 0.0))
              for j in range(c)] for i in range(r)]
    return GridResult(found=True, rows=r, cols=c, warped_grid=np.zeros((h, w, 3), np.uint8),
                      corners_original=ordered, H_original_to_warped=np.linalg.inv(H),
                      H_warped_to_original=H, cells=cells)


def fake_letters(letters: np.ndarray) -> LetterGrid:
    """Fresh T3-like reading every call (the stabilizer ignores a repeated object)."""
    L = letters.tolist()
    conf = [[0.9] * letters.shape[1] for _ in range(letters.shape[0])]
    cands = [[[LetterCandidate(ch, 0.9)] for ch in row] for row in L]
    return LetterGrid(L, conf, cands, 0)


ABC = np.array(list("ABCDEFGHIJKLMNOPQRSTUVWXYZ"))
LETTERS_A = ABC[np.random.default_rng(0).integers(0, 26, (ROWS, COLS))]
LETTERS_B = ABC[np.random.default_rng(1).integers(0, 26, (ROWS, COLS))]


class Rig:
    """Mimics main.py: runs T2 / T3 only when the tracker asks for them."""

    def __init__(self, cfg=CFG):
        self.scene, self.tracker, self.letters = Scene(), Tracker(cfg), LETTERS_A
        self.t2_mode, self.i, self.last = "good", 0, None

    def step(self, dst, img=None, **render_kw):
        scene, tr = self.scene, self.tracker
        img = scene.render(dst, **render_kw) if img is None else img
        packet = scene.packet(img)
        packet.blur_score, packet.frame_id = 500.0, self.i
        self.i += 1
        grid = fake_t2(dst, mode=self.t2_mode) if tr.needs_detection() else None
        lg = fake_letters(self.letters) if tr.needs_reading(packet) else None
        self.last = tr.update(packet, grid, lg)
        return self.last

    def run(self, dst, n, **kw):
        return [self.step(dst, **kw) for _ in range(n)]

    def run_until(self, dst, pred, limit=200, **kw):
        for _ in range(limit):
            if pred(self.step(dst, **kw)):
                return True
        return False


def to_track(rig, dst):
    assert rig.run_until(dst, lambda r: r.state is S.TRACK), "never reached TRACK"


# ---- full cycle ----------------------------------------------------------------
def test_happy_path_and_t2_budget():
    rig, dst = Rig(TRACKING_CFG), Scene().quad()
    img = rig.scene.render(dst)                                  # static scene
    states = [rig.step(dst, img=img).state for _ in range(300)]
    seq = [s for i, s in enumerate(states) if i == 0 or s is not states[i - 1]]
    assert seq == [S.LOCK, S.READ, S.TRACK]
    assert rig.last.letters.letters == LETTERS_A.tolist()
    assert rig.tracker.stats.detect_ratio <= 0.20
    assert rig.tracker.stats.reanchors >= 1


def test_lock_measures_real_motion():
    rig, results = Rig(), []
    for i in range(50):
        dst = rig.scene.quad(cx=400 + 6.0 * i)                   # constant 6 px/frame: never steady
        results.append(rig.step(dst))
    assert all(r.state is not S.READ for r in results)
    assert max(r.paper_motion_px for r in results if r.state is S.LOCK) > CFG.stable_motion_px


# ---- re-anchoring ---------------------------------------------------------------------
def test_rotation_triggers_reanchor_and_keeps_the_warped_frame():
    rig, scene = Rig(), Scene()
    to_track(rig, scene.quad())
    rect0 = np.float32([[0, 0], [COLS * 48, 0], [COLS * 48, ROWS * 48], [0, ROWS * 48]]).reshape(-1, 1, 2)
    for i in range(1, 127):                                      # 1.5 deg/frame -> 190 deg
        dst = scene.quad(angle_deg=1.5 * i)
        res = rig.step(dst)
        assert res.state is S.TRACK, f"left TRACK at frame {i}: {res.message}"
    st = rig.tracker.stats
    assert st.reanchors >= 2 and st.swaps == 0 and st.swap_suspects == 0
    mapped = cv2.perspectiveTransform(rect0, res.H_warped_to_original).reshape(-1, 2)
    gt = cv2.perspectiveTransform(rect0, cv2.getPerspectiveTransform(
        rect0.reshape(-1, 2), dst)).reshape(-1, 2)
    assert np.linalg.norm(mapped - gt, axis=1).max() < 8.0
    assert res.letters.letters == LETTERS_A.tolist()


def test_h_track_composes_with_the_previous_matrix():
    rig, scene = Rig(), Scene()
    to_track(rig, scene.quad())
    prev = rig.step(scene.quad(cx=650))
    cur = rig.step(scene.quad(cx=655))
    composed = cur.H_track @ prev.H_warped_to_original
    composed /= composed[2, 2]
    assert np.allclose(composed, cur.H_warped_to_original / cur.H_warped_to_original[2, 2], atol=1e-6)


# ---- paper swap -------------------------------------------------------------------------
def test_single_bad_t2_frame_is_not_a_swap():
    rig, dst = Rig(), Scene().quad()
    to_track(rig, dst)
    assert rig.run_until(dst, lambda r: rig.tracker.needs_detection())
    rig.t2_mode = "shifted"
    rig.step(dst)
    assert rig.tracker.stats.swap_suspects == 1 and rig.tracker.needs_detection()   # re-checks right away
    rig.t2_mode = "good"
    results = rig.run(dst, 10)
    assert all(r.state is S.TRACK for r in results) and rig.tracker.stats.swaps == 0


def test_persistent_t2_disagreement_is_a_swap_then_recovers():
    rig, dst = Rig(), Scene().quad()
    to_track(rig, dst)
    assert rig.run_until(dst, lambda r: rig.tracker.needs_detection())
    rig.t2_mode = "dims"
    res = [rig.step(dst) for _ in range(CFG.swap_confirm_frames)]
    assert res[-1].state is S.LOST and res[-1].paper_swapped and res[-1].letters is None
    rig.t2_mode = "good"
    assert rig.run_until(dst, lambda r: r.state is S.TRACK)


def test_new_sheet_with_same_size_is_caught_by_verification_readings():
    rig, dst = Rig(), Scene().quad()
    to_track(rig, dst)
    rig.letters = LETTERS_B                                      # the sheet was replaced in place
    assert rig.run_until(dst, lambda r: r.state is S.LOST, limit=120)
    assert rig.last.paper_swapped


def test_verification_with_same_sheet_ends_without_swap():
    rig, dst = Rig(), Scene().quad()
    to_track(rig, dst)
    results = rig.run(dst, 120)
    assert all(r.state is S.TRACK for r in results)
    assert rig.tracker.stats.reanchors >= 1 and not rig.tracker.needs_reading()


# ---- robustness -----------------------------------------------------------------------------
def test_hand_over_a_quarter_keeps_tracking_and_letters():
    rig, scene = Rig(), Scene()
    quads = [scene.quad(cx=640 + 20 * np.sin(i / 12.0)) for i in range(120)]
    to_track(rig, quads[0])
    hand = scene.hand_over_bottom_quarter(quads[0], margin=40)
    results = [rig.step(q, hand=hand) for q in quads]
    assert all(r.state is S.TRACK for r in results)
    assert results[-1].letters.letters == LETTERS_A.tolist()


def test_blank_frames_lose_the_paper_then_recover():
    rig, dst = Rig(), Scene().quad()
    to_track(rig, dst)
    blank = np.full((720, 1280, 3), 128, np.uint8)
    rig.t2_mode = "none"
    res = rig.step(dst, img=blank)
    assert res.state is S.LOST and res.needs_redetection and res.letters is None and res.corners_original is None
    assert rig.step(dst, img=blank).state is S.SEARCH
    rig.t2_mode = "good"
    assert rig.run_until(dst, lambda r: r.state is S.TRACK)
    assert rig.tracker.stats.losses and rig.tracker.stats.anchors == 2


def test_reset_returns_to_search():
    rig, dst = Rig(), Scene().quad()
    to_track(rig, dst)
    rig.tracker.reset()
    assert rig.tracker.state is S.SEARCH and rig.tracker.needs_detection() and not rig.tracker.needs_reading()
    assert rig.step(dst).state is S.LOCK


# ---- T3 / T5 helpers and isolation ------------------------------------------------------------
def test_tracked_grid_moves_cells_and_renders_the_warp():
    rig, scene = Rig(), Scene()
    to_track(rig, scene.quad())
    res = rig.step(scene.quad(cx=700, angle_deg=5))
    g = rig.tracker.tracked_grid()
    assert np.allclose(g.corners_original, res.corners_original)
    cell = g.cells[2][3]
    expect = cv2.perspectiveTransform(np.float64([[cell.center_warped]]), res.H_warped_to_original)[0, 0]
    assert np.allclose(cell.center_original, expect, atol=1e-3)
    packet = scene.packet(scene.render(scene.quad(cx=700, angle_deg=5)))
    assert rig.tracker.reading_grid(packet).warped_grid.shape == (ROWS * 48, COLS * 48, 3)


def test_tracker_does_not_import_other_teams_packages():
    tree = ast.parse((ROOT / "t4" / "tracker.py").read_text(encoding="utf-8"))
    mods = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            mods |= {a.name.split(".")[0] for a in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module:
            mods.add(node.module.split(".")[0])
    assert not mods & {"t1", "t2", "t3_recognition"}