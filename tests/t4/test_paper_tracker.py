"""
tests/t4/test_paper_tracker.py - unit tests for t4/paper_tracker.py (PaperTracker).

Run from the repository root:
    pytest tests/t4/test_paper_tracker.py -v

All scenes are synthetic (a rendered word-search sheet warped onto a 1280x720
background), so no camera, no T1 and no T2 are needed. Ground-truth corners are
known for every frame, which lets us measure tracking error in pixels.
"""
from __future__ import annotations

import dataclasses
import string
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

# Make the repository root importable (common/, t4/) regardless of the cwd.
ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from common.config import TRACKING_CFG  # noqa: E402
from t4.paper_tracker import PaperTracker, _small_to_full  # noqa: E402

FRAME_W, FRAME_H = 1280, 720
SCALE = 0.5  # downscaled width 640 / full width 1280, same as T1


# =============================================================================
# Synthetic scene helpers
# =============================================================================
class Scene:
    """A 12x12 letter sheet that can be rendered at any pose, with shadows and a fake hand."""

    N = 12
    CELL = 48

    def __init__(self, seed: int = 1) -> None:
        rng = np.random.default_rng(seed)
        n, c = self.N, self.CELL
        side = n * c + 60
        sheet = np.full((side, side), 235, np.uint8)
        cv2.rectangle(sheet, (20, 20), (side - 20, side - 20), 0, 3)
        for r in range(n):
            for k in range(n):
                letter = string.ascii_uppercase[rng.integers(26)]
                cv2.putText(sheet, letter, (30 + k * c + 10, 30 + r * c + c - 12),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.1, 20, 2)
        self.sheet = cv2.cvtColor(sheet, cv2.COLOR_GRAY2BGR)
        self.side = side
        # Sheet corners in "warped" coordinates, order [TL, TR, BR, BL].
        self.src = np.float32([[20, 20], [side - 20, 20], [side - 20, side - 20], [20, side - 20]])
        self._bg_rng = np.random.default_rng(seed + 100)

    # ---- geometry ----------------------------------------------------------
    def quad(self, cx=640.0, cy=360.0, scale=0.75, angle_deg=0.0, tilt=0.0) -> np.ndarray:
        """Destination quad [TL, TR, BR, BL]. `tilt` narrows the top edge (perspective)."""
        half = (self.side - 40) / 2.0 * scale
        pts = np.float32([[-half * (1 - tilt), -half], [half * (1 - tilt), -half],
                          [half, half], [-half, half]])
        a = np.deg2rad(angle_deg)
        rot = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]], np.float32)
        return (pts @ rot.T + np.float32([cx, cy])).astype(np.float32)

    def H_w2o(self, dst: np.ndarray) -> np.ndarray:
        return cv2.getPerspectiveTransform(self.src, dst.astype(np.float32)).astype(np.float64)

    # ---- rendering -----------------------------------------------------------
    def render(self, dst: np.ndarray, shadow: str | None = None, gain: float = 1.0,
               hand: tuple | None = None) -> np.ndarray:
        H = self.H_w2o(dst)
        bg = np.full((FRAME_H, FRAME_W, 3), (70, 90, 110), np.uint8)
        noise = np.zeros_like(bg)
        cv2.randn(noise, (0, 0, 0), (4, 4, 4))
        bg = cv2.add(bg, noise)
        warped = cv2.warpPerspective(self.sheet, H, (FRAME_W, FRAME_H))
        mask = cv2.warpPerspective(np.full(self.sheet.shape[:2], 255, np.uint8), H, (FRAME_W, FRAME_H))
        img = np.where(mask[..., None] > 0, warped, bg).astype(np.uint8)

        if shadow == "gradient":      # smooth left-to-right darkening
            g = np.linspace(1.0, 0.35, FRAME_W, dtype=np.float32)[None, :, None]
            img = (img * g).astype(np.uint8)
        elif shadow == "patch":       # hard-edged shadow over half of the frame
            img = img.copy()
            img[:, FRAME_W // 2:] = (img[:, FRAME_W // 2:] * 0.4).astype(np.uint8)
        if gain != 1.0:
            img = np.clip(img.astype(np.float32) * gain, 0, 255).astype(np.uint8)

        if hand is not None:          # textured "hand": a screen-space rectangle (x0, y0, x1, y1)
            x0, y0, x1, y1 = hand
            patch = np.zeros((y1 - y0, x1 - x0, 3), np.uint8)
            cv2.randn(patch, (150, 170, 210), (25, 25, 25))
            img[y0:y1, x0:x1] = patch
        return img

    @staticmethod
    def packet(img: np.ndarray) -> SimpleNamespace:
        small = cv2.resize(img, (int(FRAME_W * SCALE), int(FRAME_H * SCALE)))
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        return SimpleNamespace(scale_factor=SCALE, full_bgr=img, gray=gray)

    def grid(self, dst: np.ndarray) -> SimpleNamespace:
        """Mimics a T2 GridResult (duck-typed)."""
        return SimpleNamespace(found=True, corners_original=dst.astype(np.float32),
                               H_warped_to_original=self.H_w2o(dst))

    def hand_over_bottom_quarter(self, dst: np.ndarray, margin: int = 0) -> tuple:
        """Rectangle covering the bottom 25% of the quad's bounding box (about 25% of the sheet)."""
        x0, y0 = dst.min(axis=0).astype(int)
        x1, y1 = dst.max(axis=0).astype(int)
        top = y0 + int((y1 - y0) * 0.75)
        return (max(0, x0 - margin), top, min(FRAME_W, x1 + margin), min(FRAME_H, y1 + margin))


@pytest.fixture(scope="module")
def scene() -> Scene:
    return Scene()


def start_tracker(scene: Scene, dst0: np.ndarray, cfg=TRACKING_CFG, **render_kw) -> PaperTracker:
    tracker = PaperTracker(cfg)
    img = scene.render(dst0, **render_kw)
    assert tracker.initialize(scene.packet(img), scene.grid(dst0)), "initialize() failed on a clean frame"
    return tracker


def corner_error(pose, dst: np.ndarray) -> float:
    return float(np.linalg.norm(pose.corners_original - dst, axis=1).mean())


def run_sequence(scene, tracker, quads, **render_kw):
    """Feed quads one by one. Returns (poses, errors). Stops at the first invalid pose."""
    poses, errs = [], []
    for i, dst in enumerate(quads):
        kw = {k: (v(i) if callable(v) else v) for k, v in render_kw.items()}
        pose = tracker.update(scene.packet(scene.render(dst, **kw)))
        poses.append(pose)
        if not pose.valid:
            break
        errs.append(corner_error(pose, dst))
    return poses, errs


# =============================================================================
# 1) Normal motion: rotation / zoom / tilt
# =============================================================================
def test_smooth_motion_stays_accurate(scene):
    def q(t):
        return scene.quad(cx=640 + 60 * np.sin(t / 30), cy=360 + 30 * np.cos(t / 20),
                          scale=0.75 + 0.08 * np.sin(t / 40),
                          angle_deg=10 * np.sin(t / 25) + 0.3 * t, tilt=0.1 * (1 + np.sin(t / 35)))
    tracker = start_tracker(scene, q(0))
    poses, errs = run_sequence(scene, tracker, [q(t) for t in range(1, 150)])
    assert all(p.valid for p in poses), f"lost at frame {len(poses)}: {poses[-1].reason}"
    assert np.mean(errs) < 2.0
    assert np.max(errs) < 5.0
    assert all(not p.needs_redetection for p in poses)


def test_full_360_rotation(scene):
    # 1.5 deg/frame (about 45 deg/s at 30 FPS): a realistic hand-held rotation speed.
    quads = [scene.quad(angle_deg=1.5 * t) for t in range(1, 241)]   # 360 deg in total
    tracker = start_tracker(scene, scene.quad(angle_deg=0.0))
    poses, errs = run_sequence(scene, tracker, quads)
    assert len(poses) == 240 and all(p.valid for p in poses), poses[-1].reason
    # Per-point LK drift accumulates slowly over a long continuous rotation
    # (measured ~7 px on an ~800 px sheet after 360 deg). Bound it, and rely on
    # re-anchoring from T2 (LOCK) / re-detection to remove it in the real pipeline.
    assert np.mean(errs) < 4.0
    assert np.max(errs) < 8.0


def test_zoom_in_and_out(scene):
    scales = np.concatenate([np.linspace(0.5, 1.1, 60), np.linspace(1.1, 0.5, 60)])
    quads = [scene.quad(scale=float(s)) for s in scales]
    tracker = start_tracker(scene, quads[0])
    poses, errs = run_sequence(scene, tracker, quads[1:])
    assert all(p.valid for p in poses), poses[-1].reason
    assert np.max(errs) < 5.0


def test_gradual_tilt(scene):
    quads = [scene.quad(tilt=float(t)) for t in np.linspace(0.0, 0.35, 70)]
    tracker = start_tracker(scene, quads[0])
    poses, errs = run_sequence(scene, tracker, quads[1:])
    assert all(p.valid for p in poses), poses[-1].reason
    assert np.max(errs) < 5.0


def test_homography_composition_is_consistent(scene):
    """H_w2o must map the sheet corners (warped space) onto the tracked corners, and H_o2w must invert it."""
    dst0 = scene.quad()
    tracker = start_tracker(scene, dst0)
    dst = scene.quad(cx=700, cy=380, scale=0.8, angle_deg=8)
    prev_pose = None
    for t in range(1, 11):                                    # interpolate towards dst
        a = t / 10.0
        cur = (1 - a) * dst0 + a * dst
        prev_pose = tracker.update(scene.packet(scene.render(cur.astype(np.float32))))
        assert prev_pose.valid
    mapped = cv2.perspectiveTransform(scene.src.reshape(-1, 1, 2).astype(np.float64),
                                      prev_pose.H_warped_to_original).reshape(-1, 2)
    assert np.linalg.norm(mapped - prev_pose.corners_original, axis=1).max() < 1e-2
    ident = prev_pose.H_original_to_warped @ prev_pose.H_warped_to_original
    assert np.allclose(ident / ident[2, 2], np.eye(3), atol=1e-6)


# =============================================================================
# 2) Shadows / uneven lighting
# =============================================================================
@pytest.mark.parametrize("shadow", ["gradient", "patch"])
def test_uneven_lighting(scene, shadow):
    def q(t):
        return scene.quad(cx=640 + 50 * np.sin(t / 25), angle_deg=8 * np.sin(t / 30))
    tracker = start_tracker(scene, q(0), shadow=shadow)
    poses, errs = run_sequence(scene, tracker, [q(t) for t in range(1, 120)], shadow=shadow)
    assert all(p.valid for p in poses), f"{shadow}: lost ({poses[-1].reason})"
    assert np.max(errs) < 5.0


def test_global_brightness_change(scene):
    """The exposure drops to 50% in the middle of the sequence."""
    def q(t):
        return scene.quad(cx=640 + 40 * np.sin(t / 20))
    tracker = start_tracker(scene, q(0))
    poses, errs = run_sequence(scene, tracker, [q(t) for t in range(1, 100)],
                               gain=lambda i: 1.0 if i < 50 else 0.5)
    assert all(p.valid for p in poses), poses[-1].reason
    assert np.max(errs) < 5.0


# =============================================================================
# 3) Occlusion (~25% of the sheet)
# =============================================================================
def _occlusion_quads(scene, n):
    return [scene.quad(cx=640 + 25 * np.sin(t / 15), cy=340 + 15 * np.cos(t / 18),
                       angle_deg=3 * np.sin(t / 20), scale=0.75) for t in range(n)]


def test_occlusion_25_percent_keeps_tracking(scene):
    quads = _occlusion_quads(scene, 140)
    hand = scene.hand_over_bottom_quarter(quads[0], margin=40)
    tracker = start_tracker(scene, quads[0])
    poses, errs = run_sequence(scene, tracker, quads[1:],
                               hand=lambda i: None if i < 15 else hand)   # hand appears at frame 15
    assert all(p.valid for p in poses), f"lost at {len(poses)}: {poses[-1].reason}"
    assert np.max(errs) < 5.0
    assert min(p.tracked_points for p in poses) >= TRACKING_CFG.min_inliers


def test_occlusion_then_hand_leaves_recovers_points(scene):
    quads = _occlusion_quads(scene, 200)
    hand = scene.hand_over_bottom_quarter(quads[0], margin=40)
    tracker = start_tracker(scene, quads[0])
    poses, errs = run_sequence(scene, tracker, quads[1:],
                               hand=lambda i: hand if 15 <= i < 80 else None)
    assert all(p.valid for p in poses), poses[-1].reason
    assert np.max(errs) < 5.0
    assert poses[-1].tracked_points > 100, "feature count did not recover after the hand left"


def _fraction_on_hand(tracker, hand) -> float:
    """Fraction of currently tracked points that lie inside the (shrunk) hand rectangle."""
    x0, y0, x1, y1 = [v * SCALE for v in hand]
    p = tracker._cur_pts
    if len(p) == 0:
        return 0.0
    inside = (p[:, 0] > x0 + 3) & (p[:, 0] < x1 - 3) & (p[:, 1] > y0 + 3) & (p[:, 1] < y1 - 3)
    return float(inside.mean())


def _mean_hand_fraction(scene, cfg) -> float:
    """The hand is fixed on screen while the sheet moves, so any point on the hand is wrong."""
    quads = _occlusion_quads(scene, 110)
    hand = scene.hand_over_bottom_quarter(quads[0], margin=40)
    tracker = start_tracker(scene, quads[0], cfg=cfg)
    fracs = []
    for i, dst in enumerate(quads[1:], start=1):
        pose = tracker.update(scene.packet(scene.render(dst, hand=hand if i >= 15 else None)))
        assert pose.valid, f"lost at {i}: {pose.reason}"
        if i >= 30:
            fracs.append(_fraction_on_hand(tracker, hand))
    return float(np.mean(fracs))


def test_replenishment_avoids_the_occluder(scene):
    with_mask = _mean_hand_fraction(scene, TRACKING_CFG)
    without_mask = _mean_hand_fraction(scene, dataclasses.replace(TRACKING_CFG, occlusion_exclusion_radius_px=0))
    assert with_mask < 0.08, f"too many points on the hand: {with_mask:.2f}"
    assert with_mask <= without_mask, f"exclusion mask did not help ({with_mask:.2f} vs {without_mask:.2f})"


# =============================================================================
# 4) Failure handling and needs_redetection
# =============================================================================
def test_update_before_initialize_requests_detection():
    pose = PaperTracker().update(SimpleNamespace(scale_factor=SCALE))
    assert not pose.valid and pose.needs_redetection and pose.reason == "not_initialized"


def test_initialize_rejects_bad_grids(scene):
    dst = scene.quad()
    packet = scene.packet(scene.render(dst))
    tracker = PaperTracker()
    assert not tracker.initialize(packet, None)
    assert not tracker.initialize(packet, SimpleNamespace(found=False, corners_original=None,
                                                           H_warped_to_original=None))
    flipped = dst[::-1].copy()                                 # wrong order -> negative area
    assert not tracker.initialize(packet, scene.grid(flipped))
    bowtie = dst[[0, 2, 1, 3]].copy()                          # self-intersecting quad
    assert not tracker.initialize(packet, scene.grid(bowtie))
    assert not tracker.is_active


def test_initialize_fails_on_blank_frame(scene):
    dst = scene.quad()
    blank = np.full((FRAME_H, FRAME_W, 3), 128, np.uint8)
    assert not PaperTracker().initialize(scene.packet(blank), scene.grid(dst))


def test_blank_frame_loses_tracking(scene):
    dst = scene.quad()
    tracker = start_tracker(scene, dst)
    assert tracker.update(scene.packet(scene.render(dst))).valid
    blank = np.full((FRAME_H, FRAME_W, 3), 128, np.uint8)
    pose = tracker.update(scene.packet(blank))
    assert not pose.valid and pose.needs_redetection and pose.reason
    assert not tracker.is_active
    again = tracker.update(scene.packet(scene.render(dst)))    # deactivated tracker stays deactivated
    assert again.needs_redetection and again.reason == "not_initialized"


def test_paper_leaving_the_frame_requests_redetection(scene):
    quads = [scene.quad(cx=640 + 12.0 * t) for t in range(0, 200)]   # drifts off to the right
    tracker = start_tracker(scene, quads[0])
    poses, _ = run_sequence(scene, tracker, quads[1:])
    assert not poses[-1].valid, "tracker never reported the paper as lost"
    assert poses[-1].needs_redetection and poses[-1].reason


def test_sudden_jump_is_never_silently_wrong(scene):
    """A huge single-frame jump must either be tracked correctly or trigger re-detection."""
    dst0 = scene.quad()
    tracker = start_tracker(scene, dst0)
    jumped = scene.quad(cx=640 + 380)
    pose = tracker.update(scene.packet(scene.render(jumped)))
    if pose.valid:
        assert corner_error(pose, jumped) < 6.0
    else:
        assert pose.needs_redetection and pose.reason


def test_occlusion_beyond_limit_requests_redetection(scene):
    """A hand covering ~85% of the sheet must not be tracked as if nothing happened."""
    dst = scene.quad()
    x0, y0 = dst.min(axis=0).astype(int)
    x1, y1 = dst.max(axis=0).astype(int)
    hand = (x0 - 40, y0 + int((y1 - y0) * 0.15), x1 + 40, y1 + 40)
    tracker = start_tracker(scene, dst)
    poses = []
    for i in range(30):
        poses.append(tracker.update(scene.packet(scene.render(dst, hand=hand if i >= 3 else None))))
        if not poses[-1].valid:
            break
    # Either lost (needs_redetection) or, if it survived, its corners must still be right.
    if poses[-1].valid:
        assert corner_error(poses[-1], dst) < 6.0
    else:
        assert poses[-1].needs_redetection


def test_scale_factor_change_is_rejected(scene):
    dst = scene.quad()
    tracker = start_tracker(scene, dst)
    packet = scene.packet(scene.render(dst))
    packet.scale_factor = 0.4
    pose = tracker.update(packet)
    assert not pose.valid and pose.needs_redetection and pose.reason == "scale_changed"


def test_reset_allows_a_fresh_start(scene):
    dst = scene.quad()
    tracker = start_tracker(scene, dst)
    tracker.reset()
    assert not tracker.is_active
    assert tracker.initialize(scene.packet(scene.render(dst)), scene.grid(dst))
    assert tracker.update(scene.packet(scene.render(dst))).valid


# =============================================================================
# 5) Helpers and speed
# =============================================================================
def test_small_to_full_matches_direct_point_mapping():
    s = 0.5
    H_small = np.array([[1.02, 0.03, 4.0], [-0.02, 0.98, -3.0], [1e-5, 2e-5, 1.0]])
    H_full = _small_to_full(H_small, s)
    p_full = np.array([[400.0, 300.0]], np.float64)
    via_small = cv2.perspectiveTransform((p_full * s).reshape(-1, 1, 2), H_small).reshape(-1, 2) / s
    direct = cv2.perspectiveTransform(p_full.reshape(-1, 1, 2), H_full).reshape(-1, 2)
    assert np.allclose(via_small, direct, atol=1e-6)


def test_update_is_fast_enough(scene):
    """Loose bound only (CI machines vary): the tracker must leave room for the 15 FPS budget."""
    def q(t):
        return scene.quad(cx=640 + 40 * np.sin(t / 20), angle_deg=6 * np.sin(t / 25))
    tracker = start_tracker(scene, q(0))
    packets = [scene.packet(scene.render(q(t))) for t in range(1, 41)]
    times = []
    for p in packets:
        t0 = time.perf_counter()
        pose = tracker.update(p)
        times.append((time.perf_counter() - t0) * 1000.0)
        assert pose.valid
    assert np.median(times) < 40.0, f"median update time {np.median(times):.1f} ms"