import cv2
import numpy as np
from typing import List, Optional, Tuple

from common import config as cfg
from common.models import Candidate, FramePacket, GridResult
from t2.corner_refiner import refine_corners, scales_from_packet, edge_side_consistency, refine_by_edge_lines
from t2.perspective import build_grid_result, flatten_illumination
from t2.grid_structure import attach_structure


def order_corners(pts: np.ndarray) -> np.ndarray:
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
            runs.append((start, i - 1)); start = None
    if start is not None:
        runs.append((start, len(on) - 1))
    return runs


def _regularity(runs: List[Tuple[int, int]]) -> float:
    if len(runs) < 3:
        return 0.0
    c = np.array([(a + b) / 2 for a, b in runs])
    d = np.diff(c)
    return float(max(0.0, 1.0 - np.std(d) / (np.mean(d) + 1e-6)))


def estimate_period_info(profile: np.ndarray, min_n: int = 8, max_n: int = 16, full_len_factor: float = 1.0) -> dict:
    x = profile.astype(np.float64)
    x = x - x.mean()
    L = len(x)
    denom = float(np.dot(x, x))
    if L < 32 or denom < 1e-9:
        return {"n": 0, "strength": 0.0, "is_peak": False}
    ac = np.correlate(x, x, mode="full")[L - 1:] / denom
    lo = max(2, int(L * full_len_factor / (max_n + 1)))
    hi = min(L - 1, int(np.ceil(L * full_len_factor / (min_n - 1))))
    if hi <= lo:
        return {"n": 0, "strength": 0.0, "is_peak": False}
    lag = lo + int(np.argmax(ac[lo:hi + 1]))
    peak = ac[lag]
    is_peak = False
    for l in range(lo, hi + 1):
        if ac[l] >= ac[l - 1] and ac[l] >= ac[min(l + 1, L - 1)] and ac[l] >= 0.9 * peak:
            lag = l
            is_peak = lo < l < hi
            break
    return {"n": int(round(L * full_len_factor / lag)), "strength": float(ac[lag]), "is_peak": bool(is_peak)}


def estimate_count_by_period(profile: np.ndarray, min_n: int = 8, max_n: int = 16, full_len_factor: float = 1.0):
    i = estimate_period_info(profile, min_n, max_n, full_len_factor)
    return i["n"], i["strength"]


class GridDetector:
    def __init__(self):
        self.candidates: List[Candidate] = []
        self._binary: Optional[np.ndarray] = None

    def find_contours(self, binary):
        cs, _ = cv2.findContours(binary, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        return cs

    def find_letter_block(self, parent, gray, S: int = 40):
        rows, cols = parent.n_rows_est, parent.n_cols_est
        W, H = cols * S, rows * S
        M = cv2.getPerspectiveTransform(parent.corners_detection.astype(np.float32),
                                        np.float32([[0, 0], [W, 0], [W, H], [0, H]]))
        warp = cv2.warpPerspective(gray, M, (W, H))
        _, ink = cv2.threshold(warp, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

        m = int(S * 0.22) 
        occ = np.array([[(ink[r*S+m:(r+1)*S-m, c*S+m:(c+1)*S-m] > 0).mean() > 0.03
                         for c in range(cols)] for r in range(rows)], np.uint8)

        n, _, stats, _ = cv2.connectedComponentsWithStats(occ, connectivity=8)
        if n < 2:
            return None
        i = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        x, y, bw, bh = (int(v) for v in stats[i, :4])

        if (bw, bh) == (cols, rows) or min(bw, bh) < 2:
            return None
        if occ[y:y+bh, x:x+bw].mean() < 0.9:   
            return None

        pts = np.float32([[x, y], [x+bw, y], [x+bw, y+bh], [x, y+bh]]) * S
        rough = cv2.perspectiveTransform(pts[None], np.linalg.inv(M))[0]
        corners = refine_by_edge_lines(gray, rough, search_px=6.0)

        child = Candidate(corners, float(cv2.contourArea(corners)))
        self.score_candidate(child, gray)       
        return child if child.valid else None

    def get_quadrilateral_candidates(self, contours, img_area, use_hull=False):
        out = []
        for c in contours:
            area = cv2.contourArea(c)
            if area < cfg.MIN_CONTOUR_AREA_RATIO * img_area:
                continue
            shape = cv2.convexHull(c) if use_hull else c
            approx = cv2.approxPolyDP(shape, cfg.POLYGON_APPROX_EPSILON * cv2.arcLength(shape, True), True)
            if len(approx) != 4 or not cv2.isContourConvex(approx):
                continue
            out.append(Candidate(order_corners(approx.reshape(4, 2)), area))
        return out

    def score_candidate(self, cand, gray):
        warp = provisional_warp(gray, cand.corners_detection, cfg.PROVISIONAL_WARP_SIDE)
        h, w = warp.shape
        my, mx = int(h * cfg.SCORING_INNER_MARGIN), int(w * cfg.SCORING_INNER_MARGIN)
        inner = warp[my:h - my, mx:w - mx]
        if inner.size == 0:
            cand.reason = "empty inner"; return cand
        _, ink = cv2.threshold(inner, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        f = 1.0 / (1.0 - 2 * cfg.SCORING_INNER_MARGIN)
        pc, pr = ink.sum(axis=0) / 255.0, ink.sum(axis=1) / 255.0
        ci = estimate_period_info(pc, cfg.GRID_MIN_COLS, cfg.GRID_MAX_COLS, f)
        ri = estimate_period_info(pr, cfg.GRID_MIN_ROWS, cfg.GRID_MAX_ROWS, f)
        periodic = ci["is_peak"] and ri["is_peak"]
        if not periodic:
            cand.n_cols_est = cand.n_rows_est = 0; cand.regularity = 0.0
            wc = estimate_period_info(pc, 4, 34, f); wr = estimate_period_info(pr, 4, 34, f)   
            in_rng = (cfg.GRID_MIN_ROWS <= wr["n"] <= cfg.GRID_MAX_ROWS and cfg.GRID_MIN_COLS <= wc["n"] <= cfg.GRID_MAX_COLS)
            strong = min(wc["strength"], wr["strength"]) >= cfg.MIN_PERIODICITY_STRENGTH   
            if wc["is_peak"] and wr["is_peak"] and strong and in_rng:
                cand.reason = f"ambiguous periodicity (about {wr['n']}x{wc['n']} cells, peak at the edge of the analysis window)"
            elif wc["is_peak"] and wr["is_peak"] and strong:
                cand.reason = (f"periodic structure of about {wr['n']}x{wc['n']} cells "
                               f"(strength {min(wc['strength'], wr['strength']):.2f}), outside the supported "
                               f"{cfg.GRID_MIN_ROWS}-{cfg.GRID_MAX_ROWS} range")
            else:
                cand.reason = "no regular periodic pattern in rows/columns (not a grid)"
            return cand
        cand.n_cols_est, cand.n_rows_est = ci["n"], ri["n"]
        cand.regularity = min(ci["strength"], ri["strength"])
        in_range = (cfg.GRID_MIN_COLS <= cand.n_cols_est <= cfg.GRID_MAX_COLS
                    and cfg.GRID_MIN_ROWS <= cand.n_rows_est <= cfg.GRID_MAX_ROWS)
        if cand.regularity < cfg.MIN_PERIODICITY_STRENGTH:
            cand.reason = (f"weak periodicity (strength {cand.regularity:.2f} < {cfg.MIN_PERIODICITY_STRENGTH}, "
                           f"about {cand.n_rows_est}x{cand.n_cols_est})")
        elif not in_range:
            cand.reason = (f"periodic structure of {cand.n_rows_est}x{cand.n_cols_est} cells "
                           f"(strength {cand.regularity:.2f}), outside the supported "
                           f"{cfg.GRID_MIN_ROWS}-{cfg.GRID_MAX_ROWS} range")
        else:
            cand.valid = True; cand.score = cand.regularity
        return cand

    def select_grid_candidate(self, cands):
        valid = [c for c in cands if c.valid]
        if not valid:
            return None
        best = max(valid, key=lambda c: c.score)
        poly = best.corners_detection.astype(np.float32).reshape(-1, 1, 2)

        def inside(c):
            return all(cv2.pointPolygonTest(poly, (float(x), float(y)), False) >= 0 for x, y in c.corners_detection)

        nested = [c for c in valid if c is best or inside(c)]
        return min(nested, key=lambda c: c.area)

    REASON_PERIODIC_OUT_OF_RANGE = "periodic structure"     

    def _needs_hull_fallback(self, scored):
        if any(c.valid for c in scored):
            return False
        return not any(c.reason.startswith(self.REASON_PERIODIC_OUT_OF_RANGE) for c in scored)

    def detect_from_gray(self, gray, binary):
        gray = flatten_illumination(gray)
        contours = self.find_contours(binary)
        img_area = float(gray.size)
        scored = [self.score_candidate(c, gray) for c in self.get_quadrilateral_candidates(contours, img_area)]
        if self._needs_hull_fallback(scored):
            scored = [self.score_candidate(c, gray) for c in self.get_quadrilateral_candidates(contours, img_area, use_hull=True)]
            for c in scored:        
                if c.valid and edge_side_consistency(gray, c.corners_detection) < cfg.HULL_MIN_SIDE_EDGE_CONSISTENCY:
                    c.valid = False; c.score = 0.0
                    c.reason = "a side of the outline has no consistent edge (partly occluded or not a frame)"
        inner = [self.find_letter_block(c, gray) for c in scored if c.n_rows_est > 0]
        scored += [c for c in inner if c is not None]
        self.candidates = scored
        self._binary = binary
        return self.select_grid_candidate(self.candidates)

    def detect(self, packet):
        binary = packet.binary
        scoring_gray = packet.denoised if packet.denoised is not None else packet.gray
        best = self.detect_from_gray(scoring_gray, binary)
        if best is None:
            with_reason = [c for c in self.candidates if c.reason]
            pick = max(with_reason, key=lambda c: (c.n_rows_est > 0, c.regularity, c.area)) if with_reason else None
            return GridResult(found=False, rejection_reason=pick.reason if pick else "no valid grid candidate")
        sx, sy = scales_from_packet(packet)
        gray_full = cv2.cvtColor(packet.full_bgr, cv2.COLOR_BGR2GRAY)
        corners_original = refine_corners(gray_full, best.corners_detection, sx, sy)
        result = build_grid_result(packet.full_bgr, corners_original, best.n_rows_est, best.n_cols_est)
        return attach_structure(result)