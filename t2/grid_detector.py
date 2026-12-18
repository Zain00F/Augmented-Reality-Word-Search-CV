from unittest import result

import cv2
import numpy as np
from typing import List, Optional, Tuple

from common import config as cfg
from common.models import Candidate, FramePacket, GridResult 
from t2.corner_refiner import refine_corners, scales_from_packet
from t2.perspective import build_grid_result
from t2.grid_structure import attach_structure


def order_corners(pts: np.ndarray) -> np.ndarray:
    """TL,TR,BR,BL: اتجاه عقارب الساعة بالصورة"""
    pts = np.asarray(pts, np.float32).reshape(4, 2)
    c = pts.mean(axis=0)
    ang = np.arctan2(pts[:, 1] - c[1], pts[:, 0] - c[0])
    pts = pts[np.argsort(ang)]
    start = int(np.argmin(pts.sum(axis=1)))
    return np.roll(pts, -start, axis=0)


def provisional_warp(gray: np.ndarray, corners: np.ndarray, side: int) -> np.ndarray:
    tl, tr, br, bl = corners
    w = (np.linalg.norm(tr - tl) + np.linalg.norm(br - bl)) / 2
    h = (np.linalg.norm(bl - tl) + np.linalg.norm(br - tr)) / 2
    s = side / max(w, h)
    W, H = max(int(w * s), 8), max(int(h * s), 8)
    dst = np.float32([[0, 0], [W - 1, 0], [W - 1, H - 1], [0, H - 1]])
    M = cv2.getPerspectiveTransform(corners.astype(np.float32), dst)
    return cv2.warpPerspective(gray, M, (W, H))


def _runs(profile: np.ndarray) -> List[Tuple[int, int]]:
    p = cv2.GaussianBlur(profile.astype(np.float32).reshape(1, -1), (0, 0), 1.0).ravel()
    p8 = cv2.normalize(p, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    t, _ = cv2.threshold(p8.reshape(1, -1), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    on = p8 > t * 0.5
    runs, start = [], None
    for i, v in enumerate(on):
        if v and start is None:
            start = i
        elif not v and start is not None:
            runs.append((start, i - 1))
            start = None
    if start is not None:
        runs.append((start, len(on) - 1))
    return runs


def _regularity(runs: List[Tuple[int, int]]) -> float:
    if len(runs) < 3:
        return 0.0
    c = np.array([(a + b) / 2 for a, b in runs])
    d = np.diff(c)
    return float(max(0.0, 1.0 - np.std(d) / (np.mean(d) + 1e-6)))


def estimate_count_by_period(profile: np.ndarray, min_n: int = 8, max_n: int = 16, full_len_factor: float = 1.0):
    x = profile.astype(np.float64)
    x = x - x.mean()
    L = len(x)
    denom = float(np.dot(x, x))
    if L < 32 or denom < 1e-9:
        return 0, 0.0
    ac = np.correlate(x, x, mode="full")[L - 1:] / denom
    lo = max(2, int(L / (max_n + 1)))
    hi = min(L - 1, int(L / (min_n - 0.5)))
    if hi <= lo:
        return 0, 0.0
    lag = lo + int(np.argmax(ac[lo:hi + 1]))
    peak = ac[lag]
    for l in range(lo, hi + 1):
        is_peak = ac[l] >= ac[l - 1] and ac[l] >= ac[min(l + 1, L - 1)]
        if is_peak and ac[l] >= 0.9 * peak:
            lag = l
            break
    return int(round(L * full_len_factor / lag)), float(ac[lag])


class GridDetector:
    def __init__(self):
        self.candidates: List[Candidate] = []
        self._binary: Optional[np.ndarray] = None
        self.best: Optional[Candidate] = None

    def find_contours(self, binary: np.ndarray):
        cs, _ = cv2.findContours(binary, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        return cs

    def get_quadrilateral_candidates(self, contours, img_area: float) -> List[Candidate]:
        out = []
        for c in contours:
            area = cv2.contourArea(c)
            if area < cfg.MIN_CONTOUR_AREA_RATIO * img_area:
                continue
            approx = cv2.approxPolyDP(c, cfg.POLYGON_APPROX_EPSILON * cv2.arcLength(c, True), True)
            if len(approx) != 4 or not cv2.isContourConvex(approx):
                continue
            out.append(Candidate(order_corners(approx.reshape(4, 2)), area))
        return out

    def score_candidate(self, cand: Candidate, gray: np.ndarray) -> Candidate:
        warp = provisional_warp(gray, cand.corners_detection, cfg.PROVISIONAL_WARP_SIDE)
        h, w = warp.shape
        my, mx = int(h * cfg.SCORING_INNER_MARGIN), int(w * cfg.SCORING_INNER_MARGIN)
        inner = warp[my:h - my, mx:w - mx]
        if inner.size == 0:
            cand.reason = "empty inner"
            return cand
        _, ink = cv2.threshold(inner, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        n_cols, sc = estimate_count_by_period(
            ink.sum(axis=0) / 255.0,
            cfg.GRID_MIN_COLS,
            cfg.GRID_MAX_COLS,
            1.0 / (1.0 - 2 * cfg.SCORING_INNER_MARGIN),
        )
        n_rows, sr = estimate_count_by_period(
            ink.sum(axis=1) / 255.0,
            cfg.GRID_MIN_ROWS,
            cfg.GRID_MAX_ROWS,
            1.0 / (1.0 - 2 * cfg.SCORING_INNER_MARGIN),
        )
        cand.n_cols_est, cand.n_rows_est = n_cols, n_rows
        cand.regularity = min(sc, sr)
        in_range = (
            cfg.GRID_MIN_COLS <= cand.n_cols_est <= cfg.GRID_MAX_COLS
            and cfg.GRID_MIN_ROWS <= cand.n_rows_est <= cfg.GRID_MAX_ROWS
        )
        if not in_range:
            cand.reason = f"rows/cols out of range ({cand.n_rows_est}x{cand.n_cols_est})"
        elif cand.regularity < cfg.MIN_PERIODICITY_STRENGTH:
            cand.reason = f"weak periodicity ({cand.regularity:.2f})"
        else:
            cand.valid = True
            cand.score = cand.regularity
        return cand

    def select_grid_candidate(self, cands: List[Candidate]) -> Optional[Candidate]:
        valid = [c for c in cands if c.valid]
        if not valid:
            return None
        best = max(c.score for c in valid)
        near = [c for c in valid if c.score >= best - 0.02]
        return min(near, key=lambda c: c.area)

    def detect_from_gray(self, gray: np.ndarray, binary: np.ndarray) -> Optional[Candidate]:
        contours = self.find_contours(binary)
        cands = self.get_quadrilateral_candidates(contours, float(gray.size))
        self.candidates = [self.score_candidate(c, gray) for c in cands]
        self._binary = binary
        return self.select_grid_candidate(self.candidates)

    def detect(self, packet: FramePacket) -> GridResult:
        self.best = None
        binary = packet.binary
        scoring_gray = packet.denoised if packet.denoised is not None else packet.gray

        best = self.detect_from_gray(scoring_gray, binary)
        if best is None:
            reasons = [c.reason for c in self.candidates if c.reason]
            reason = reasons[0] if reasons else "no valid grid candidate"
            return GridResult(found=False, rejection_reason=reason)

        # scale = packet.scale_factor if packet.scale_factor > 0 else 1.0
        # corners_original = (best.corners_detection / scale).astype(np.float32)
        
        self.best = best
        sx, sy = scales_from_packet(packet)
        gray_full = cv2.cvtColor(packet.full_bgr, cv2.COLOR_BGR2GRAY)
        corners_original = refine_corners(gray_full, best.corners_detection, sx, sy)


        # return GridResult(
        #     found=True,
        #     rows=best.n_rows_est,
        #     cols=best.n_cols_est,
        #     corners_original=corners_original,
        # )
        result = build_grid_result(
         packet.full_bgr,
         corners_original,
         best.n_rows_est,
         best.n_cols_est,
        )
        return attach_structure(result)
