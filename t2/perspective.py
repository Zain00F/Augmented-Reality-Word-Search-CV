import cv2
import numpy as np
from typing import Optional, Tuple

from common import config as cfg
from common.models import GridResult



def flatten_illumination(gray: np.ndarray) -> np.ndarray:
    k = max(gray.shape) // 40 | 1          
    bg = cv2.morphologyEx(gray, cv2.MORPH_CLOSE,
                          cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    bg = cv2.GaussianBlur(bg, (0, 0), k / 4)
    return cv2.divide(gray, bg, scale=255)

def destination_rect(rows: int, cols: int, cell_px: int):
    W, H = cols * cell_px, rows * cell_px
    dst = np.float32([[-0.5, -0.5], [W - 0.5, -0.5], [W - 0.5, H - 0.5], [-0.5, H - 0.5]])
    return dst, (W, H)


def compute_homographies(corners_original: np.ndarray, rows: int, cols: int, cell_px: int):
    dst, size = destination_rect(rows, cols, cell_px)
    src = np.asarray(corners_original, np.float32).reshape(4, 2)
    H_o2w = cv2.getPerspectiveTransform(src, dst).astype(np.float64)
    H_w2o = np.linalg.inv(H_o2w)
    return H_o2w, H_w2o, size


def warp_grid(frame_bgr: np.ndarray, H_o2w: np.ndarray, output_size: Tuple[int, int]) -> np.ndarray:
    return cv2.warpPerspective(frame_bgr, H_o2w, output_size, flags=cv2.INTER_LINEAR,
                               borderMode=cv2.BORDER_REPLICATE)


def transform_points(H: np.ndarray, pts: np.ndarray) -> np.ndarray:
    p = np.asarray(pts, np.float64).reshape(-1, 1, 2)
    return cv2.perspectiveTransform(p, H).reshape(-1, 2)


def validate_homographies(H_o2w, H_w2o, corners_original, rows, cols, cell_px, n_points: int = 50):
    if not (np.isfinite(H_o2w).all() and np.isfinite(H_w2o).all()):
        return False, "homography not finite", float("inf")
    dst, _ = destination_rect(rows, cols, cell_px)
    mapped = transform_points(H_o2w, corners_original)
    if np.abs(mapped - dst).max() > 1e-2:
        return False, "corners do not map onto destination rectangle", float("inf")
    c = np.asarray(corners_original, np.float64)
    x, y = c[:, 0], c[:, 1]
    if 0.5 * np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y) <= 0:
        return False, "corner order flipped (mirror)", float("inf")
    # ذهاب وإياب على نقاط داخل الرباعي
    rng = np.random.default_rng(0)
    u, v = rng.random(n_points), rng.random(n_points)
    pts = (c[0] * (1 - u)[:, None] * (1 - v)[:, None] + c[1] * u[:, None] * (1 - v)[:, None]
           + c[2] * u[:, None] * v[:, None] + c[3] * (1 - u)[:, None] * v[:, None])
    back = transform_points(H_w2o, transform_points(H_o2w, pts))
    err = float(np.linalg.norm(back - pts, axis=1).max())
    return err < 1e-3, ("ok" if err < 1e-3 else "round-trip error too large"), err


def _ink_profiles(warped_bgr: np.ndarray):
    g = cv2.cvtColor(warped_bgr, cv2.COLOR_BGR2GRAY) if warped_bgr.ndim == 3 else warped_bgr
    g = flatten_illumination(g)
    g = cv2.GaussianBlur(g, (3, 3), 0)
    _, ink = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    return ink.sum(axis=0) / 255.0, ink.sum(axis=1) / 255.0


def measure_cell_period(profile: np.ndarray, cell_px: int):
    x = profile.astype(np.float64) - profile.mean()
    L = len(x); den = float(x @ x)
    if den < 1e-9 or L < 4 * cell_px:
        return 0.0, 0.0
    ac = np.correlate(x, x, mode="full")[L - 1:] / den
    lo, hi = int(0.75 * cell_px), min(int(1.25 * cell_px), L - 2)
    k = lo + int(np.argmax(ac[lo:hi + 1]))
    y0, y1, y2 = ac[k - 1], ac[k], ac[k + 1]
    d = y0 - 2 * y1 + y2
    off = 0.5 * (y0 - y2) / d if abs(d) > 1e-12 else 0.0
    return float(k + np.clip(off, -1, 1)), float(y1)


def verify_warped_grid(warped_bgr: np.ndarray, rows: int, cols: int, cell_px: int):
    from t2.grid_detector import estimate_count_by_period  
    px, py = _ink_profiles(warped_bgr)
    n_c, s_c = estimate_count_by_period(px, cfg.GRID_MIN_COLS, cfg.GRID_MAX_COLS)
    n_r, s_r = estimate_count_by_period(py, cfg.GRID_MIN_ROWS, cfg.GRID_MAX_ROWS)
    per_x, st_x = measure_cell_period(px, cell_px)
    per_y, st_y = measure_cell_period(py, cell_px)
    return {"ok": (n_r, n_c) == (rows, cols), "rows_est": n_r, "cols_est": n_c,
            "period_x": per_x, "period_y": per_y, "strength_x": st_x, "strength_y": st_y}


def cells_with_ink_fraction(warped_bgr: np.ndarray, rows: int, cols: int, cell_px: int) -> float:
    g = cv2.cvtColor(warped_bgr, cv2.COLOR_BGR2GRAY) if warped_bgr.ndim == 3 else warped_bgr
    g = flatten_illumination(g)
    _, ink = cv2.threshold(cv2.GaussianBlur(g, (3, 3), 0), 0, 1, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    S = cell_px; lo, hi = int(round(0.2 * S)), int(round(0.8 * S))
    has = [ink[r * S + lo:r * S + hi, c * S + lo:c * S + hi].mean() >= cfg.CELL_INK_MIN_FRACTION
           for r in range(rows) for c in range(cols)]
    return float(np.mean(has))


def build_grid_result(frame_bgr: np.ndarray, corners_original: np.ndarray, rows: int, cols: int,
                      cell_px: Optional[int] = None) -> GridResult:
    cell_px = cell_px or cfg.WARP_CELL_PX
    for attempt in range(2):
        H_o2w, H_w2o, size = compute_homographies(corners_original, rows, cols, cell_px)
        ok, reason, _ = validate_homographies(H_o2w, H_w2o, corners_original, rows, cols, cell_px)
        if not ok:
            return GridResult(found=False, rejection_reason=f"warp invalid: {reason}")
        warped = warp_grid(frame_bgr, H_o2w, size)
        v = verify_warped_grid(warped, rows, cols, cell_px)
        if v["ok"]:
            break
        measured = (v["rows_est"], v["cols_est"])
        in_range = (cfg.GRID_MIN_ROWS <= measured[0] <= cfg.GRID_MAX_ROWS and cfg.GRID_MIN_COLS <= measured[1] <= cfg.GRID_MAX_COLS)
        if attempt == 0 and in_range and measured != (rows, cols):
            rows, cols = measured
            continue
        return GridResult(found=False,
                          rejection_reason=f"size mismatch after warp (est {v['rows_est']}x{v['cols_est']} vs {rows}x{cols})")
    frac = cells_with_ink_fraction(warped, rows, cols, cell_px)
    if frac < cfg.MIN_CELLS_WITH_INK:
        return GridResult(found=False, rejection_reason=f"no letters in cells (only {frac*100:.0f}% of cells contain ink)")
    return GridResult(found=True, rows=rows, cols=cols, warped_grid=warped,
                      corners_original=np.asarray(corners_original, np.float32),
                      H_original_to_warped=H_o2w, H_warped_to_original=H_w2o)