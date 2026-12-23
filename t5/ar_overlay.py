from typing import Optional, Sequence
import cv2 as cv
import numpy as np

from common.config import AR_CFG, WARP_CELL_PX, AROverlayConfig
from common.models import RenderStats, TrackerState, TrackingResult, WordResult
from t2.perspective import destination_rect

_RESET_STATES = frozenset({TrackerState.LOST.value, TrackerState.SEARCH.value})
_SKIN_LOWER = np.array((50, 135, 77), dtype=np.uint8)
_SKIN_UPPER = np.array((245, 175, 125), dtype=np.uint8)


def _state_str(state: TrackerState | str) -> str:
    return state.value if isinstance(state, TrackerState) else str(state)


def assign_word_colors(
    word_results: Sequence[WordResult],
    palette: Sequence[tuple[int, int, int]] = AR_CFG.palette_bgr,
) -> dict[str, tuple[int, int, int]]:
    colors: dict[str, tuple[int, int, int]] = {}
    idx = 0
    for w in word_results:
        if w.found and w.word not in colors:
            colors[w.word] = palette[idx % len(palette)]
            idx += 1
    return colors


class PoseSmoother:
    """Velocity-adaptive EMA smoother on the 4 grid corners with instant snap on jumps/resets."""

    def __init__(self, alpha: float = AR_CFG.pose_ema_alpha, snap_px: float = AR_CFG.pose_snap_px) -> None:
        self.alpha = float(alpha)
        self.snap_px = float(snap_px)
        self._corners: Optional[np.ndarray] = None

    def reset(self) -> None:
        self._corners = None

    def update(self, corners: Optional[np.ndarray], state: TrackerState | str) -> Optional[np.ndarray]:
        if _state_str(state) in _RESET_STATES or corners is None:
            self._corners = None
            return None

        pts = np.asarray(corners, dtype=np.float64).reshape(4, 2)
        if not np.isfinite(pts).all():
            return self._corners

        if self._corners is None:
            self._corners = pts.copy()
        else:
            jump = float(np.linalg.norm(pts - self._corners, axis=1).mean())
            if jump > self.snap_px:
                self._corners = pts.copy()
            else:
                t = max(0.0, min(1.0, (jump - 4.0) / 6.0))
                eff_alpha = self.alpha + t * (0.88 - self.alpha)
                self._corners = eff_alpha * pts + (1.0 - eff_alpha) * self._corners
        return self._corners


class AROverlayRenderer:
    """T5 cached warped-space AR overlay with ROI-only inverse projection and obstacle-aware masking."""

    def __init__(self, cfg: AROverlayConfig = AR_CFG, cell_px: int = WARP_CELL_PX) -> None:
        self.cfg = cfg
        self.cell_px = int(cell_px)
        self.smoother = PoseSmoother(cfg.pose_ema_alpha, cfg.pose_snap_px)

        self._cache_sig: Optional[tuple] = None
        self._overlay_bgr: Optional[np.ndarray] = None
        self._overlay_mask: Optional[np.ndarray] = None
        self.overlay_redraw_count: int = 0
        self.last_stats = RenderStats()

        # Clean warped reference patch (1/4 scale) for detecting any obstacle (pen, hand, sleeve)
        self._ref_key: Optional[tuple[int, int]] = None
        self._ref_warped: Optional[np.ndarray] = None

        # Reusable ROI buffers (reallocated only when ROI dimensions change)
        self._buf_shape: tuple[int, int] = (0, 0)
        self._swarp_bgr: Optional[np.ndarray] = None
        self._warp_bgr: Optional[np.ndarray] = None
        self._warp_mask: Optional[np.ndarray] = None
        self._blend_buf: Optional[np.ndarray] = None
        self._occ_small: Optional[np.ndarray] = None
        self._k_open = cv.getStructuringElement(cv.MORPH_ELLIPSE, (3, 3))
        self._k_ref_open = cv.getStructuringElement(cv.MORPH_ELLIPSE, (7, 7))
        self._k_dilate = cv.getStructuringElement(cv.MORPH_ELLIPSE, (5, 5))

    def reset(self) -> None:
        self.smoother.reset()
        self._cache_sig = None
        self._overlay_bgr = None
        self._overlay_mask = None
        self._ref_key = None
        self._ref_warped = None
        self.last_stats = RenderStats()

    def _ensure_overlay_cache(
        self, rows: int, cols: int, cell_px: int, word_results: Sequence[WordResult]
    ) -> bool:
        sig = (
            rows,
            cols,
            cell_px,
            tuple((w.word, w.found, tuple(w.path), w.uncertain) for w in word_results),
        )
        if sig == self._cache_sig and self._overlay_bgr is not None and self._overlay_mask is not None:
            return True

        w_px, h_px = cols * cell_px, rows * cell_px
        canvas = np.zeros((h_px, w_px, 3), dtype=np.uint8)
        mask = np.zeros((h_px, w_px), dtype=np.uint8)
        thickness = max(4, int(round(cell_px * self.cfg.line_thickness_ratio)))
        radius = thickness // 2
        colors = assign_word_colors(word_results, self.cfg.palette_bgr)

        for item in word_results:
            if not item.found or not item.path:
                continue
            color = colors[item.word]
            pts = [
                (int(round((c + 0.5) * cell_px - 0.5)), int(round((r + 0.5) * cell_px - 0.5)))
                for r, c in item.path
            ]
            if len(pts) == 1:
                cv.circle(canvas, pts[0], radius, color, -1, cv.LINE_8)
                cv.circle(mask, pts[0], radius, 255, -1, cv.LINE_8)
            elif self._is_collinear(item.path):
                p0, p1 = pts[0], pts[-1]
                cv.line(canvas, p0, p1, color, thickness, cv.LINE_8)
                cv.circle(canvas, p0, radius, color, -1, cv.LINE_8)
                cv.circle(canvas, p1, radius, color, -1, cv.LINE_8)
                cv.line(mask, p0, p1, 255, thickness, cv.LINE_8)
                cv.circle(mask, p0, radius, 255, -1, cv.LINE_8)
                cv.circle(mask, p1, radius, 255, -1, cv.LINE_8)
            else:
                for p0, p1 in zip(pts, pts[1:]):
                    cv.line(canvas, p0, p1, color, thickness, cv.LINE_8)
                    cv.line(mask, p0, p1, 255, thickness, cv.LINE_8)
                cv.circle(canvas, pts[0], radius, color, -1, cv.LINE_8)
                cv.circle(canvas, pts[-1], radius, color, -1, cv.LINE_8)
                cv.circle(mask, pts[0], radius, 255, -1, cv.LINE_8)
                cv.circle(mask, pts[-1], radius, 255, -1, cv.LINE_8)

        self._cache_sig = sig
        self._overlay_bgr = canvas
        self._overlay_mask = mask
        self.overlay_redraw_count += 1
        return False

    @staticmethod
    def _is_collinear(cells: Sequence[tuple[int, int]]) -> bool:
        if len(cells) <= 2:
            return True
        r0, c0 = cells[0]
        dr = cells[1][0] - r0
        dc = cells[1][1] - c0
        for i in range(2, len(cells)):
            if (cells[i][0] - r0) * dc != (cells[i][1] - c0) * dr:
                return False
        return True

    def _ensure_roi_buffers(self, rh: int, rw: int) -> None:
        if self._buf_shape != (rh, rw):
            self._buf_shape = (rh, rw)
            sw, sh = max(1, rw // 2), max(1, rh // 2)
            self._swarp_bgr = np.empty((sh, sw, 3), dtype=np.uint8)
            self._warp_bgr = np.empty((rh, rw, 3), dtype=np.uint8)
            self._warp_mask = np.empty((rh, rw), dtype=np.uint8)
            self._blend_buf = np.empty((rh, rw, 3), dtype=np.uint8)
            self._occ_small = np.empty((max(1, rh // 4), max(1, rw // 4), 3), dtype=np.uint8)

    def _skin_occlusion_roi(self, roi_bgr: np.ndarray, quad_roi: np.ndarray) -> Optional[np.ndarray]:
        rh, rw = roi_bgr.shape[:2]
        ow, oh = max(1, rw // 4), max(1, rh // 4)
        cv.resize(roi_bgr, (ow, oh), dst=self._occ_small, interpolation=cv.INTER_NEAREST)
        ycrcb = cv.cvtColor(self._occ_small, cv.COLOR_BGR2YCrCb)
        skin = cv.inRange(ycrcb, _SKIN_LOWER, _SKIN_UPPER)
        if cv.countNonZero(skin) < int(0.003 * skin.size):
            return None
        quad_small = np.round(quad_roi * np.array([ow / float(rw), oh / float(rh)])).astype(np.int32)
        poly_mask = np.zeros((oh, ow), dtype=np.uint8)
        cv.fillConvexPoly(poly_mask, quad_small, 255)
        cv.bitwise_and(skin, poly_mask, dst=skin)
        if cv.countNonZero(skin) < int(0.003 * skin.size):
            return None
        skin = cv.morphologyEx(skin, cv.MORPH_OPEN, self._k_open)
        if cv.countNonZero(skin) < int(0.003 * skin.size):
            return None
        skin = cv.dilate(skin, self._k_dilate)
        return cv.resize(skin, (rw, rh), interpolation=cv.INTER_NEAREST)

    def _ref_diff_occlusion_roi(
        self,
        roi_bgr: np.ndarray,
        H_w2o: np.ndarray,
        x0: int,
        y0: int,
        rows: int,
        cols: int,
    ) -> Optional[np.ndarray]:
        """Compare live warped grid against clean locked reference to catch any obstacle (pen, sleeve, hand)."""
        rh, rw = roi_bgr.shape[:2]
        ref_w, ref_h = max(32, cols * 12), max(32, rows * 12)
        scale_x = ref_w / float(cols * self.cell_px)
        scale_y = ref_h / float(rows * self.cell_px)

        H_w2roi = H_w2o.copy()
        H_w2roi[0] -= x0 * H_w2roi[2]
        H_w2roi[1] -= y0 * H_w2roi[2]
        try:
            H_roi2w = np.linalg.inv(H_w2roi)
        except np.linalg.LinAlgError:
            return None

        H_roi2ref = H_roi2w.copy()
        H_roi2ref[0] *= scale_x
        H_roi2ref[1] *= scale_y

        cur_bgr = cv.warpPerspective(roi_bgr, H_roi2ref, (ref_w, ref_h), flags=cv.INTER_LINEAR)
        cur_gray = cv.cvtColor(cur_bgr, cv.COLOR_BGR2GRAY)
        paper_lvl = float(np.percentile(cur_gray, 80))
        if paper_lvl < 25.0:
            return None
        cur_norm = np.clip(cur_gray.astype(np.float32) * (220.0 / paper_lvl), 0, 255).astype(np.uint8)

        if self._ref_key != (rows, cols) or self._ref_warped is None:
            self._ref_key = (rows, cols)
            self._ref_warped = cur_norm
            return None

        diff = cv.absdiff(cur_norm, self._ref_warped)
        occ_ref = (diff > 34).astype(np.uint8) * 255
        if cv.countNonZero(occ_ref) < int(0.005 * occ_ref.size):
            cv.addWeighted(self._ref_warped, 0.95, cur_norm, 0.05, 0.0, dst=self._ref_warped)
            return None

        occ_ref = cv.morphologyEx(occ_ref, cv.MORPH_OPEN, self._k_ref_open)
        if cv.countNonZero(occ_ref) < int(0.004 * occ_ref.size):
            return None
        occ_ref = cv.dilate(occ_ref, self._k_dilate)

        H_ref2roi = H_w2roi.copy()
        H_ref2roi[:, 0] /= scale_x
        H_ref2roi[:, 1] /= scale_y
        return cv.warpPerspective(
            occ_ref, H_ref2roi, (rw, rh), flags=cv.INTER_NEAREST,
            borderMode=cv.BORDER_CONSTANT, borderValue=0,
        )

    @staticmethod
    def _infer_grid_shape(
        tracking: TrackingResult, grid_shape: Optional[tuple[int, int]]
    ) -> tuple[int, int]:
        if grid_shape is not None and grid_shape[0] > 0 and grid_shape[1] > 0:
            return int(grid_shape[0]), int(grid_shape[1])
        letters_obj = getattr(tracking, "letters", None)
        mat = getattr(letters_obj, "letters", None) if letters_obj is not None else None
        if mat and len(mat) > 0 and len(mat[0]) > 0:
            return len(mat), len(mat[0])
        return 0, 0

    def _resolve_pose(
        self, tracking: TrackingResult, rows: int, cols: int, cell_px: int
    ) -> tuple[Optional[np.ndarray], Optional[np.ndarray], float]:
        dst_rect, _ = destination_rect(rows, cols, cell_px)

        raw_corners = tracking.corners_original
        if raw_corners is None and tracking.H_warped_to_original is not None:
            raw_corners = cv.perspectiveTransform(
                dst_rect.reshape(-1, 1, 2), tracking.H_warped_to_original.astype(np.float64)
            ).reshape(4, 2)

        smoothed = self.smoother.update(raw_corners, tracking.state)
        if smoothed is None:
            return None, None, 0.0

        H_w2o = cv.getPerspectiveTransform(dst_rect, smoothed.astype(np.float32)).astype(np.float64)
        proj = cv.perspectiveTransform(dst_rect.reshape(-1, 1, 2), H_w2o).reshape(4, 2)
        raw_arr = np.asarray(raw_corners, dtype=np.float64).reshape(4, 2)
        reproj_err = float(np.linalg.norm(proj - raw_arr, axis=1).mean())
        return proj, H_w2o, reproj_err

    def render(
        self,
        frame_bgr: np.ndarray,
        tracking: TrackingResult,
        word_results: Sequence[WordResult],
        grid_shape: Optional[tuple[int, int]] = None,
        occlusion_mask: Optional[np.ndarray] = None,
        in_place: bool = False,
    ) -> np.ndarray:
        out = frame_bgr if in_place else frame_bgr.copy()

        rows, cols = self._infer_grid_shape(tracking, grid_shape)
        if rows <= 0 or cols <= 0 or _state_str(tracking.state) in _RESET_STATES:
            self.smoother.update(None, tracking.state)
            self._ref_key = None
            self._ref_warped = None
            self.last_stats = RenderStats()
            return out

        proj_corners, H_w2o, reproj_err = self._resolve_pose(tracking, rows, cols, self.cell_px)
        if proj_corners is None or H_w2o is None:
            self.last_stats = RenderStats()
            return out

        if not any(w.found and w.path for w in word_results):
            self.last_stats = RenderStats(reprojection_error_px=reproj_err)
            return out

        cache_hit = self._ensure_overlay_cache(rows, cols, self.cell_px, word_results)
        fh, fw = out.shape[:2]

        x0 = max(0, int(np.floor(proj_corners[:, 0].min())))
        y0 = max(0, int(np.floor(proj_corners[:, 1].min())))
        x1 = min(fw, int(np.ceil(proj_corners[:, 0].max())) + 1)
        y1 = min(fh, int(np.ceil(proj_corners[:, 1].max())) + 1)
        rw, rh = x1 - x0, y1 - y0
        if rw <= 0 or rh <= 0:
            self.last_stats = RenderStats(reprojection_error_px=reproj_err, overlay_cache_hit=cache_hit)
            return out

        self._ensure_roi_buffers(rh, rw)
        sh, sw = self._swarp_bgr.shape[:2]

        H_roi = H_w2o.copy()
        H_roi[0] = (H_roi[0] - x0 * H_roi[2]) * (sw / float(rw))
        H_roi[1] = (H_roi[1] - y0 * H_roi[2]) * (sh / float(rh))

        cv.warpPerspective(
            self._overlay_bgr, H_roi, (sw, sh),
            dst=self._swarp_bgr, flags=cv.INTER_NEAREST,
            borderMode=cv.BORDER_CONSTANT, borderValue=(0, 0, 0),
        )
        cv.resize(self._swarp_bgr, (rw, rh), dst=self._warp_bgr, interpolation=cv.INTER_NEAREST)
        cv.cvtColor(self._warp_bgr, cv.COLOR_BGR2GRAY, dst=self._warp_mask)

        roi = out[y0:y1, x0:x1]
        occluded_ratio = 0.0
        occ_roi: Optional[np.ndarray] = None

        if occlusion_mask is not None:
            if occlusion_mask.shape[:2] == (fh, fw):
                occ_roi = occlusion_mask[y0:y1, x0:x1]
            elif occlusion_mask.shape[:2] == self._overlay_mask.shape[:2]:
                H_full = H_w2o.copy()
                H_full[0] -= x0 * H_full[2]
                H_full[1] -= y0 * H_full[2]
                occ_roi = cv.warpPerspective(
                    occlusion_mask, H_full, (rw, rh), flags=cv.INTER_NEAREST,
                    borderMode=cv.BORDER_CONSTANT, borderValue=0,
                )
        elif self.cfg.occlusion_fallback:
            quad_roi = proj_corners - np.array([x0, y0], dtype=np.float64)
            skin_occ = self._skin_occlusion_roi(roi, quad_roi)
            ref_occ = self._ref_diff_occlusion_roi(roi, H_w2o, x0, y0, rows, cols)
            if skin_occ is not None and ref_occ is not None:
                occ_roi = cv.bitwise_or(skin_occ, ref_occ)
            else:
                occ_roi = ref_occ if ref_occ is not None else skin_occ

        if occ_roi is not None:
            occ_bin = occ_roi > 0
            occluded_ratio = float(np.count_nonzero(occ_bin)) / float(rw * rh)
            self._warp_mask[occ_bin] = 0

        alpha = self.cfg.alpha
        cv.addWeighted(roi, 1.0 - alpha, self._warp_bgr, alpha, 0.0, dst=self._blend_buf)
        cv.copyTo(self._blend_buf, self._warp_mask, roi)

        self.last_stats = RenderStats(
            reprojection_error_px=reproj_err,
            overlay_cache_hit=cache_hit,
            roi_area_ratio=(rw * rh) / float(fw * fh),
            occluded_ratio=occluded_ratio,
        )
        return out