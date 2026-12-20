"""
t4/paper_tracker.py - paper pose tracking between video frames.

Method: Lucas-Kanade optical flow (calcOpticalFlowPyrLK) + findHomography(RANSAC).
Classical computer vision only (OpenCV + NumPy): no ML/DL, no OCR.

Core idea (reference-anchored tracking):
    Every tracked point keeps two coordinates:
        ref_pt : its position in the *reference frame* (the frame where T2
                 detected the grid)
        cur_pt : its current position, updated frame to frame by LK
    The homography is estimated directly as  ref -> cur  (instead of chaining
    frame-to-frame matrices), so the matrix itself does not accumulate drift.
    Then:
        H_track   = H_cur @ inv(H_prev)          (frame_{t-1} -> frame_t)
        H_w2o_new = H_ref2cur @ H_w2o_ref  ==  H_track @ H_w2o_prev

Resolution handling:
    LK runs on packet.gray (width 640) for speed. The resulting homography is
    converted to full-frame coordinates with  H_full = S^-1 @ H_small @ S,
    where S = diag(s, s, 1) and s = packet.scale_factor.

Robustness:
    * Occlusion (~25%): points on a hand/pen violate the homography model, so
      RANSAC (plus a forward-backward check) rejects them. They are dropped,
      and replaced by fresh points inside the grid. Areas where points were
      recently rejected are excluded from replenishment, so new features are
      not spawned on the occluder itself.
    * Lighting: global mean/std normalization (sudden exposure changes) and
      CLAHE (local shadows) are applied to the tracking image of every frame.
    * Motion: LK is seeded with a constant-velocity guess (the previous frame
      motion), which reduces the bias LK has on rotation/scale and fast motion.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional, Tuple

import cv2
import numpy as np

from common.config import TRACKING_CFG, TrackingConfig


# ----------------------------------------------------------------------------
# Tracker output (local to t4/ so nothing else is added to common/)
# ----------------------------------------------------------------------------
@dataclass(slots=True)
class PaperPose:
    valid: bool
    corners_original: Optional[np.ndarray] = None        # (4, 2) float32, [TL, TR, BR, BL], full frame
    H_track: Optional[np.ndarray] = None                  # frame_{t-1} -> frame_t (full frame)
    H_warped_to_original: Optional[np.ndarray] = None
    H_original_to_warped: Optional[np.ndarray] = None
    tracked_points: int = 0                               # RANSAC inliers
    total_points: int = 0                                 # points before filtering
    inlier_ratio: float = 0.0
    reprojection_error: float = 0.0                       # px, full frame
    motion_px: float = 0.0                                # mean corner displacement between frames
    needs_redetection: bool = False
    reason: str = ""
    outlier_points_original: Optional[np.ndarray] = None  # (M, 2) rejected points (occlusion candidates, for T5)


# ----------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------
def _scale_mat(s: float) -> np.ndarray:
    return np.array([[s, 0, 0], [0, s, 0], [0, 0, 1]], dtype=np.float64)


def _small_to_full(H_small: np.ndarray, s: float) -> np.ndarray:
    """Convert a homography from downscaled-image coordinates to full-frame coordinates."""
    S = _scale_mat(s)
    H = np.linalg.inv(S) @ H_small @ S
    return H / H[2, 2]


def _signed_area(c: np.ndarray) -> float:
    """Signed polygon area (shoelace). Order [TL, TR, BR, BL] with y pointing down gives a positive value."""
    x, y = c[:, 0], c[:, 1]
    return 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))


class PaperTracker:
    """Tracks the paper once T2 has detected a grid (initialize), then update() on every frame."""

    def __init__(self, cfg: TrackingConfig = TRACKING_CFG) -> None:
        self.cfg = cfg
        self._clahe = (
            cv2.createCLAHE(clipLimit=cfg.clahe_clip, tileGridSize=cfg.clahe_grid)
            if cfg.use_clahe else None
        )
        self._lk = dict(
            winSize=cfg.lk_win_size,
            maxLevel=cfg.lk_max_level,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, cfg.lk_max_iter, cfg.lk_eps),
        )
        # Per-frame decay of the occlusion heat map: a rejected area stays
        # excluded for roughly `occlusion_memory_frames` frames.
        self._heat_decay = int(np.ceil(255.0 / max(1, cfg.occlusion_memory_frames)))
        self.reset()

    # ------------------------------------------------------------------ state
    def reset(self) -> None:
        self._active = False
        self._prev_gray: Optional[np.ndarray] = None
        self._ref_pts = np.zeros((0, 2), np.float32)        # (N, 2) reference coords (downscaled)
        self._cur_pts = np.zeros((0, 2), np.float32)        # (N, 2) current coords (downscaled)
        self._ref_corners_small = np.zeros((4, 2), np.float64)
        self._H_w2o_ref = np.eye(3, dtype=np.float64)
        self._H_ref2cur_full = np.eye(3, dtype=np.float64)  # ref -> cur (full frame)
        self._H_motion_small = np.eye(3, dtype=np.float64)  # last frame-to-frame motion (downscaled), LK seed
        self._H_ref2cur_small = np.eye(3, dtype=np.float64)  # ref -> cur (downscaled)
        self._scale = 1.0
        self._last_corners_full: Optional[np.ndarray] = None
        self._last_area: Optional[float] = None
        self._since_replenish = 0
        self._occl_heat: Optional[np.ndarray] = None        # uint8 map; >0 means "recently occluded"

    @property
    def is_active(self) -> bool:
        return self._active

    # -------------------------------------------------------- init (from T2)
    def initialize(self, packet: Any, grid: Any) -> bool:
        """Anchor the reference on a grid detected by T2. Returns False if it cannot be tracked.

        May be called again (e.g. during LOCK) to re-anchor on a newer detection.
        """
        if (grid is None or not getattr(grid, "found", False)
                or grid.corners_original is None or grid.H_warped_to_original is None):
            return False

        s = float(packet.scale_factor)
        corners_full = np.asarray(grid.corners_original, np.float32).reshape(4, 2)
        ok, _ = self._corners_valid(corners_full, packet.full_bgr.shape, prev_area=None)
        if not ok:
            return False

        gray = self._prep(packet.gray)
        corners_small = corners_full.astype(np.float64) * s
        pts = self._detect_features(gray, corners_small, existing=None,
                                    max_new=self.cfg.max_features, exclusion=None)
        if pts is None or len(pts) < self.cfg.min_init_points:
            return False

        self.reset()
        self._scale = s
        self._prev_gray = gray
        self._ref_pts = pts.copy()
        self._cur_pts = pts.copy()
        self._ref_corners_small = corners_small
        self._H_w2o_ref = np.asarray(grid.H_warped_to_original, np.float64)
        self._H_ref2cur_full = np.eye(3, dtype=np.float64)
        self._H_ref2cur_small = np.eye(3, dtype=np.float64)
        self._last_corners_full = corners_full
        self._last_area = abs(_signed_area(corners_full))
        self._occl_heat = np.zeros(gray.shape[:2], np.uint8)
        self._active = True
        return True

    # ----------------------------------------------------------------- update
    def update(self, packet: Any) -> PaperPose:
        if not self._active or self._prev_gray is None:
            return PaperPose(valid=False, needs_redetection=True, reason="not_initialized")

        cfg = self.cfg
        s = self._scale
        if abs(float(packet.scale_factor) - s) > 1e-6:       # resolution changed: the reference is no longer valid
            return self._fail("scale_changed")

        gray = self._prep(packet.gray)
        h, w = gray.shape[:2]
        n0 = len(self._cur_pts)
        if n0 == 0:
            return self._fail("no_points")

        # --- 1) Forward LK + backward LK (forward-backward check) ---------------
        p0 = self._cur_pts.reshape(-1, 1, 2)
        # Seed LK with the previous frame motion (constant-velocity model).
        guess = cv2.perspectiveTransform(p0.astype(np.float64), self._H_motion_small).astype(np.float32)
        p1, st1, _ = cv2.calcOpticalFlowPyrLK(self._prev_gray, gray, p0, guess.copy(),
                                              flags=cv2.OPTFLOW_USE_INITIAL_FLOW, **self._lk)
        if p1 is None:
            return self._fail("lk_failed", total=n0)
        p0_back, st2, _ = cv2.calcOpticalFlowPyrLK(gray, self._prev_gray, p1, p0.copy(),
                                                   flags=cv2.OPTFLOW_USE_INITIAL_FLOW, **self._lk)

        p0f = p0.reshape(-1, 2)
        p1 = p1.reshape(-1, 2)
        fb = np.linalg.norm(p0f - p0_back.reshape(-1, 2), axis=1)
        in_bounds = (p1[:, 0] >= 0) & (p1[:, 0] < w) & (p1[:, 1] >= 0) & (p1[:, 1] < h)
        good = (st1.ravel() == 1) & (st2.ravel() == 1) & (fb < cfg.fb_max_error) & in_bounds
        n_good = int(good.sum())
        if n_good < cfg.min_homography_points:
            return self._fail("too_few_points", total=n0, tracked=n_good)

        ref = self._ref_pts[good]
        cur = p1[good]

        # --- 2) Homography ref -> cur with RANSAC (rejects hand/pen points) -----
        H, inl = cv2.findHomography(
            ref, cur, cv2.RANSAC, cfg.ransac_thresh_px,
            maxIters=cfg.ransac_max_iters, confidence=cfg.ransac_confidence,
        )
        if H is None or inl is None:
            return self._fail("homography_failed", total=n0, tracked=n_good)
        inl = inl.ravel().astype(bool)
        n_inl = int(inl.sum())
        inlier_ratio = n_inl / float(n0)

        # --- 3) Quality metrics --------------------------------------------------
        proj = cv2.perspectiveTransform(ref[inl].reshape(-1, 1, 2).astype(np.float64), H).reshape(-1, 2)
        reproj_err = float(np.mean(np.linalg.norm(proj - cur[inl], axis=1))) / s   # full-frame px

        if n_inl < cfg.min_inliers:
            return self._fail("low_inliers", total=n0, tracked=n_inl, ratio=inlier_ratio, err=reproj_err)
        if inlier_ratio < cfg.min_inlier_ratio:
            return self._fail("low_inlier_ratio", total=n0, tracked=n_inl, ratio=inlier_ratio, err=reproj_err)
        if reproj_err > cfg.max_reproj_error_px:
            return self._fail("high_reproj_error", total=n0, tracked=n_inl, ratio=inlier_ratio, err=reproj_err)

        # --- 4) New corners + geometric sanity checks ----------------------------
        corners_small_new = cv2.perspectiveTransform(
            self._ref_corners_small.reshape(1, 4, 2), H).reshape(4, 2)
        corners_full_new = (corners_small_new / s).astype(np.float32)

        ok, reason = self._corners_valid(corners_full_new, packet.full_bgr.shape, prev_area=self._last_area)
        if not ok:
            return self._fail(reason, total=n0, tracked=n_inl, ratio=inlier_ratio, err=reproj_err)

        # Coverage: if all inliers sit in one corner the homography is ill-conditioned.
        hull_area = cv2.contourArea(cv2.convexHull(cur[inl].astype(np.float32)))
        quad_area_small = abs(_signed_area(corners_small_new))
        if quad_area_small < 1.0 or hull_area / quad_area_small < cfg.min_coverage:
            return self._fail("poor_coverage", total=n0, tracked=n_inl, ratio=inlier_ratio, err=reproj_err)

        # --- 5) Full-frame matrices -----------------------------------------------
        H_ref2cur_full = _small_to_full(H, s)
        H_track = H_ref2cur_full @ np.linalg.inv(self._H_ref2cur_full)
        H_track /= H_track[2, 2]
        H_w2o = H_ref2cur_full @ self._H_w2o_ref
        H_w2o /= H_w2o[2, 2]
        try:
            H_o2w = np.linalg.inv(H_w2o)
            H_o2w /= H_o2w[2, 2]
        except np.linalg.LinAlgError:
            return self._fail("singular_homography", total=n0, tracked=n_inl, ratio=inlier_ratio, err=reproj_err)

        motion = float(np.mean(np.linalg.norm(corners_full_new - self._last_corners_full, axis=1)))

        # Rejected points this frame = LK failures + RANSAC outliers (current-frame coords).
        # LK failures keep their previous position when LK returned nothing usable.
        lk_rejected = np.where(in_bounds[:, None], p1, p0f)[~good]
        ransac_rejected = cur[~inl]
        rejected = np.vstack([lk_rejected, ransac_rejected]).astype(np.float32)
        self._mark_occlusion(rejected)
        outliers_full = (ransac_rejected / s).astype(np.float32)

        # --- 6) Commit state: keep inliers only, then replenish ---------------------
        self._cur_pts = cur[inl].astype(np.float32)
        self._ref_pts = ref[inl].astype(np.float32)
        self._prev_gray = gray
        try:
            M = H @ np.linalg.inv(self._H_ref2cur_small)
            self._H_motion_small = M / M[2, 2]
        except np.linalg.LinAlgError:
            self._H_motion_small = np.eye(3, dtype=np.float64)
        self._H_ref2cur_small = H.astype(np.float64)
        self._H_ref2cur_full = H_ref2cur_full
        self._last_corners_full = corners_full_new
        self._last_area = abs(_signed_area(corners_full_new))

        self._since_replenish += 1
        if len(self._cur_pts) < cfg.replenish_below and self._since_replenish >= cfg.replenish_interval:
            self._replenish(gray, corners_small_new, H)
            self._since_replenish = 0

        return PaperPose(
            valid=True,
            corners_original=corners_full_new,
            H_track=H_track,
            H_warped_to_original=H_w2o,
            H_original_to_warped=H_o2w,
            tracked_points=n_inl,
            total_points=n0,
            inlier_ratio=inlier_ratio,
            reprojection_error=reproj_err,
            motion_px=motion,
            needs_redetection=False,
            reason="ok",
            outlier_points_original=outliers_full,
        )

    # --------------------------------------------------------------- internals
    def _prep(self, gray: np.ndarray) -> np.ndarray:
        """Tracking image preparation: exposure normalization + CLAHE (uneven lighting and shadows)."""
        if gray.ndim == 3:
            gray = cv2.cvtColor(gray, cv2.COLOR_BGR2GRAY)
        if gray.dtype != np.uint8:
            gray = cv2.convertScaleAbs(gray)
        if self.cfg.normalize_exposure:
            # Global mean/std normalization makes the image invariant to sudden
            # exposure changes; CLAHE below then handles local shadows.
            mean, std = cv2.meanStdDev(gray)
            std = max(float(std[0, 0]), 1.0)
            k = self.cfg.normalize_target_std / std
            gray = cv2.convertScaleAbs(gray, alpha=k, beta=128.0 - k * float(mean[0, 0]))
        return self._clahe.apply(gray) if self._clahe is not None else gray

    def _mark_occlusion(self, rejected: np.ndarray) -> None:
        """Decay the occlusion heat map, then stamp circles around points rejected in this frame."""
        heat = self._occl_heat
        if heat is None:
            return
        cv2.subtract(heat, self._heat_decay, dst=heat)       # saturating decay
        r = self.cfg.occlusion_exclusion_radius_px
        for x, y in rejected:
            cv2.circle(heat, (int(x), int(y)), r, 255, -1)

    def _detect_features(self, gray: np.ndarray, quad_small: np.ndarray,
                         existing: Optional[np.ndarray], max_new: int,
                         exclusion: Optional[np.ndarray]) -> Optional[np.ndarray]:
        """Shi-Tomasi corners inside the grid quad only, away from existing points and occluded areas."""
        if max_new <= 0:
            return None
        cfg = self.cfg
        mask = np.zeros(gray.shape[:2], np.uint8)
        cv2.fillConvexPoly(mask, np.round(quad_small).astype(np.int32), 255)
        k = 2 * cfg.mask_margin_px + 1
        mask = cv2.erode(mask, np.ones((k, k), np.uint8))
        if existing is not None:
            for x, y in existing:
                cv2.circle(mask, (int(x), int(y)), cfg.min_feature_distance, 0, -1)
        if exclusion is not None:
            mask[exclusion > 0] = 0                           # never spawn features on the occluder
        pts = cv2.goodFeaturesToTrack(
            gray, maxCorners=max_new, qualityLevel=cfg.feature_quality,
            minDistance=cfg.min_feature_distance, mask=mask, blockSize=cfg.feature_block_size,
        )
        if pts is None:
            return None
        return pts.reshape(-1, 2).astype(np.float32)

    def _replenish(self, gray: np.ndarray, quad_small: np.ndarray, H_ref2cur_small: np.ndarray) -> None:
        """Add new points; their reference coordinates are H^-1 applied to their current position."""
        new = self._detect_features(gray, quad_small, existing=self._cur_pts,
                                    max_new=self.cfg.max_features - len(self._cur_pts),
                                    exclusion=self._occl_heat)
        if new is None or len(new) == 0:
            return
        try:
            H_inv = np.linalg.inv(H_ref2cur_small)
        except np.linalg.LinAlgError:
            return
        ref_new = cv2.perspectiveTransform(new.reshape(-1, 1, 2).astype(np.float64), H_inv).reshape(-1, 2)
        self._cur_pts = np.vstack([self._cur_pts, new]).astype(np.float32)
        self._ref_pts = np.vstack([self._ref_pts, ref_new.astype(np.float32)])

    def _corners_valid(self, c: np.ndarray, frame_shape: Tuple[int, ...],
                       prev_area: Optional[float]) -> Tuple[bool, str]:
        """Sanity checks: convex, not flipped, plausible area/aspect, no sudden jumps."""
        cfg = self.cfg
        fh, fw = frame_shape[:2]
        if not np.all(np.isfinite(c)):
            return False, "non_finite_corners"
        m = cfg.max_offscreen_ratio
        if (c[:, 0].min() < -m * fw or c[:, 0].max() > (1 + m) * fw
                or c[:, 1].min() < -m * fh or c[:, 1].max() > (1 + m) * fh):
            return False, "corners_far_offscreen"

        sa = _signed_area(c)
        if sa <= 0:                                           # [TL, TR, BR, BL] order flipped
            return False, "flipped_quad"
        if not cv2.isContourConvex(c.reshape(-1, 1, 2).astype(np.float32)):
            return False, "non_convex_quad"

        area_ratio = sa / float(fw * fh)
        if not (cfg.min_area_ratio <= area_ratio <= cfg.max_area_ratio):
            return False, "area_out_of_bounds"
        if prev_area is not None and prev_area > 0:
            change = sa / prev_area
            if change > cfg.max_area_change or change < 1.0 / cfg.max_area_change:
                return False, "area_jump"

        edges = np.linalg.norm(np.roll(c, -1, axis=0) - c, axis=1)   # [top, right, bottom, left]
        if edges.min() < cfg.min_edge_px:
            return False, "edge_too_short"
        r1, r2 = edges[0] / edges[2], edges[1] / edges[3]
        lo, hi = 1.0 / cfg.max_edge_ratio, cfg.max_edge_ratio
        if not (lo <= r1 <= hi and lo <= r2 <= hi):
            return False, "bad_aspect"
        return True, "ok"

    def _fail(self, reason: str, total: int = 0, tracked: int = 0,
              ratio: float = 0.0, err: float = 0.0) -> PaperPose:
        """Tracking lost: deactivate the tracker and request re-detection (LOST -> SEARCH)."""
        self._active = False
        return PaperPose(valid=False, tracked_points=tracked, total_points=total,
                         inlier_ratio=ratio, reprojection_error=err,
                         needs_redetection=True, reason=reason)