import cv2
import numpy as np


def scales_from_packet(packet):
    fh, fw = packet.full_bgr.shape[:2]
    dh, dw = packet.gray.shape[:2]
    return fw / dw, fh / dh


def to_full_resolution(corners_det: np.ndarray, scale_x: float, scale_y: float) -> np.ndarray:
    c = np.asarray(corners_det, np.float64).reshape(4, 2)
    out = np.empty_like(c)
    out[:, 0] = (c[:, 0] + 0.5) * scale_x - 0.5
    out[:, 1] = (c[:, 1] + 0.5) * scale_y - 0.5
    return out.astype(np.float32)


def refine_cornersubpix(gray_full: np.ndarray, corners_full: np.ndarray, win: int = 5) -> np.ndarray:
    pts = np.ascontiguousarray(corners_full, np.float32).reshape(4, 1, 2).copy()
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 40, 0.01)
    cv2.cornerSubPix(gray_full, pts, (win, win), (-1, -1), crit)
    return pts.reshape(4, 2)


def _fit_line(points: np.ndarray):
    vx, vy, x0, y0 = cv2.fitLine(points.astype(np.float32), cv2.DIST_HUBER, 0, 0.01, 0.01).ravel()
    d = np.array([vx, vy]); p0 = np.array([x0, y0])
    res = np.abs((points - p0) @ np.array([-d[1], d[0]]))
    keep = res <= np.quantile(res, 0.8)
    if keep.sum() >= 5:
        vx, vy, x0, y0 = cv2.fitLine(points[keep].astype(np.float32), cv2.DIST_L2, 0, 0.01, 0.01).ravel()
        d = np.array([vx, vy]); p0 = np.array([x0, y0])
    return p0, d


def _intersect(p1, d1, p2, d2):
    A = np.array([d1, -d2]).T
    t = np.linalg.solve(A, p2 - p1)
    return p1 + t[0] * d1


def refine_by_edge_lines(gray_full: np.ndarray, corners_full: np.ndarray,
                         search_px: float = 4.0, n_samples: int = 40) -> np.ndarray:
    g = gray_full.astype(np.float32)
    c = np.asarray(corners_full, np.float64).reshape(4, 2)
    centroid = c.mean(axis=0)
    offs = np.arange(-search_px, search_px + 0.01, 0.5)
    lines = []
    for i in range(4):
        a, b = c[i], c[(i + 1) % 4]
        t = np.linspace(0.1, 0.9, n_samples)
        pts = a[None] + t[:, None] * (b - a)[None]
        e = (b - a) / np.linalg.norm(b - a)
        nrm = np.array([-e[1], e[0]])
        if np.dot(nrm, centroid - (a + b) / 2) < 0:     
            nrm = -nrm
        xy = pts[:, None, :] + offs[None, :, None] * nrm[None, None, :]
        prof = cv2.remap(g, xy[..., 0].astype(np.float32), xy[..., 1].astype(np.float32), cv2.INTER_LINEAR)
        prof = cv2.GaussianBlur(prof, (0, 0), sigmaX=1.0, sigmaY=0.01)
        gr = np.gradient(prof, axis=1)                  
        k = np.clip(np.argmax(gr, axis=1), 1, len(offs) - 2)
        r = np.arange(len(k))
        y0, y1, y2 = gr[r, k - 1], gr[r, k], gr[r, k + 1]
        den = (y0 - 2 * y1 + y2)
        sub = np.where(np.abs(den) > 1e-9, 0.5 * (y0 - y2) / np.where(np.abs(den) > 1e-9, den, 1.0), 0.0)
        d_est = offs[k] + np.clip(sub, -1, 1) * 0.5
        keep = gr[r, k] > 0
        if keep.sum() < 5:
            return np.asarray(corners_full, np.float32).reshape(4, 2)
        lines.append(_fit_line((pts + d_est[:, None] * nrm[None])[keep]))
    out = np.array([_intersect(*lines[(i - 1) % 4], *lines[i]) for i in range(4)])
    return out.astype(np.float32)


def refine_corners(gray_full: np.ndarray, corners_det: np.ndarray, scale_x: float, scale_y: float) -> np.ndarray:
    c_full = to_full_resolution(corners_det, scale_x, scale_y)
    search = 2.5 * max(scale_x, scale_y)
    return refine_by_edge_lines(gray_full, c_full, search_px=search)



def edge_side_consistency(gray: np.ndarray, corners: np.ndarray, search_px: float = 3.0, n_samples: int = 40) -> float:
    g = gray.astype(np.float32); c = np.asarray(corners, np.float64).reshape(4, 2); centroid = c.mean(axis=0)
    offs = np.arange(-search_px, search_px + 0.01, 0.5); worst = 1.0
    for i in range(4):
        a, b = c[i], c[(i + 1) % 4]; t = np.linspace(0.1, 0.9, n_samples)
        pts = a[None] + t[:, None] * (b - a)[None]; e = (b - a) / np.linalg.norm(b - a); nrm = np.array([-e[1], e[0]])
        if np.dot(nrm, centroid - (a + b) / 2) < 0:
            nrm = -nrm
        xy = pts[:, None, :] + offs[None, :, None] * nrm[None, None, :]
        prof = cv2.remap(g, xy[..., 0].astype(np.float32), xy[..., 1].astype(np.float32), cv2.INTER_LINEAR)
        prof = cv2.GaussianBlur(prof, (0, 0), sigmaX=1.0, sigmaY=0.01); gr = np.gradient(prof, axis=1)
        d = offs[np.clip(np.argmax(gr, axis=1), 1, len(offs) - 2)]
        A = np.stack([np.ones_like(t), t], axis=1); coef, *_ = np.linalg.lstsq(A, d, rcond=None)
        worst = min(worst, float(np.mean(np.abs(d - A @ coef) < 1.0)))
    return worst