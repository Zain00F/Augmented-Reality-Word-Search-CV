from typing import Optional, Sequence
import cv2 as cv
import numpy as np

from common.config import AR_CFG, PREPROCESS_CFG, UI_CFG, AROverlayConfig
from common.models import FramePacket, RenderStats, StageTimings, TrackerState, TrackingResult, WordResult
from t5.ar_overlay import assign_word_colors

_BAR_BG_CACHE: dict[tuple[int, int], np.ndarray] = {}
_DEBUG_BG_CACHE: dict[tuple[int, int], np.ndarray] = {}
_TEXT_W_CACHE: dict[tuple[str, float, int], tuple[int, int]] = {}

_STATE_COLORS: dict[str, tuple[int, int, int]] = {
    "SEARCH": (205, 200, 195),
    "LOCK": (40, 195, 255),     # Amber/yellow while stabilizing
    "READ": (255, 220, 60),     # Cyan while reading letters
    "TRACK": (80, 225, 90),     # Crisp green when detected & locked
    "LOST": (80, 80, 245),      # Red on tracking loss
    "PAUSED": (180, 190, 255),
    "IMAGE": (80, 225, 90),
    "END": (205, 200, 195),
}

_STATE_PROMPTS: dict[str, str] = {
    "SEARCH": "Point camera at word search",
    "LOCK": "Grid found - hold steady...",
    "READ": "Reading letters...",
    "LOST": "Grid lost - hold steady",
}

_STAGE_BAR_COLORS: tuple[tuple[str, tuple[int, int, int]], ...] = (
    ("T1", (185, 185, 185)),
    ("T2", (80, 225, 90)),
    ("T3", (255, 220, 60)),
    ("T4", (70, 155, 255)),
    ("T5", (215, 120, 255)),
)


def _get_solid_bg(cache: dict[tuple[int, int], np.ndarray], h: int, w: int, color: tuple[int, int, int]) -> np.ndarray:
    buf = cache.get((h, w))
    if buf is None:
        buf = np.empty((h, w, 3), dtype=np.uint8)
        buf[:] = color
        if len(cache) >= 16:
            cache.clear()
        cache[(h, w)] = buf
    return buf


def _text_size(text: str, scale: float, thick: int) -> tuple[int, int]:
    key = (text, scale, thick)
    sz = _TEXT_W_CACHE.get(key)
    if sz is None:
        (tw, th), _ = cv.getTextSize(text, cv.FONT_HERSHEY_SIMPLEX, scale, thick)
        sz = (tw, th)
        if len(_TEXT_W_CACHE) >= 512:
            _TEXT_W_CACHE.clear()
        _TEXT_W_CACHE[key] = sz
    return sz


def _draw_pill_at(
    img: np.ndarray,
    text: str,
    x: int,
    y: int,
    w: int,
    h: int,
    bg_bgr: tuple[int, int, int],
    border_bgr: Optional[tuple[int, int, int]] = None,
    text_bgr: tuple[int, int, int] = (255, 255, 255),
    scale: float = 0.44,
    pad_x: int = 7,
    pad_y: int = 4,
) -> None:
    cv.rectangle(img, (x, y), (x + w, y + h), bg_bgr, -1)
    if border_bgr is not None:
        cv.rectangle(img, (x, y), (x + w, y + h), border_bgr, 1)
    cv.putText(img, text, (x + pad_x, y + h - pad_y - 1), cv.FONT_HERSHEY_SIMPLEX, scale, text_bgr, 1, cv.LINE_AA)


def _layout_pills_wrapped(
    items: Sequence[tuple[str, tuple[int, int, int], Optional[tuple[int, int, int]], tuple[int, int, int]]],
    start_x: int,
    row0_max_x: int,
    other_max_x: int,
    max_rows: int = 3,
    scale: float = 0.44,
    pad_x: int = 7,
    pad_y: int = 4,
    gap_x: int = 6,
) -> list[list[tuple[int, int, int, str, tuple[int, int, int], Optional[tuple[int, int, int]], tuple[int, int, int]]]]:
    """Wrap word pills across multiple rows with a '+N' overflow chip only if max_rows is exceeded."""
    if not items:
        return []
    _, base_th = _text_size("M", scale, 1)
    chip_h = base_th + 2 * pad_y
    rows: list[list] = [[]]
    x = start_x
    r_idx = 0

    for i, (label, bg, border, fg) in enumerate(items):
        tw, _ = _text_size(label, scale, 1)
        w = tw + 2 * pad_x
        max_x = row0_max_x if r_idx == 0 else other_max_x

        if x + w > max_x and rows[r_idx]:
            if r_idx + 1 >= max_rows:
                rem = len(items) - i
                plus_lbl = f"+{rem}"
                pw = _text_size(plus_lbl, scale, 1)[0] + 2 * pad_x
                while rows[r_idx] and x + pw > max_x:
                    px, _, _, _, _, _, _ = rows[r_idx].pop()
                    x = px
                    rem += 1
                    plus_lbl = f"+{rem}"
                    pw = _text_size(plus_lbl, scale, 1)[0] + 2 * pad_x
                rows[r_idx].append((x, pw, chip_h, plus_lbl, (85, 85, 95), (150, 150, 165), (240, 240, 245)))
                break
            r_idx += 1
            rows.append([])
            x = start_x
            max_x = other_max_x

        # Reserve room for '+N' on the final row if more items follow
        if r_idx == max_rows - 1 and i + 1 < len(items):
            rem = len(items) - i
            plus_lbl = f"+{rem}"
            pw = _text_size(plus_lbl, scale, 1)[0] + 2 * pad_x
            if x + w + gap_x + pw > max_x:
                while rows[r_idx] and x + pw > max_x:
                    px, _, _, _, _, _, _ = rows[r_idx].pop()
                    x = px
                    rem += 1
                    plus_lbl = f"+{rem}"
                    pw = _text_size(plus_lbl, scale, 1)[0] + 2 * pad_x
                rows[r_idx].append((x, pw, chip_h, plus_lbl, (85, 85, 95), (150, 150, 165), (240, 240, 245)))
                break

        rows[r_idx].append((x, w, chip_h, label, bg, border, fg))
        x += w + gap_x

    return rows


def _draw_corner_brackets(
    img: np.ndarray,
    corners: np.ndarray,
    color: tuple[int, int, int],
    outline_thick: int = 2,
    bracket_thick: int = 3,
    frac: float = 0.12,
) -> None:
    """Draw state-colored grid quad outline plus crisp corner L-brackets."""
    pts = np.asarray(corners, dtype=np.float32).reshape(4, 2)
    if not np.isfinite(pts).all():
        return
    cv.polylines(img, [np.round(pts).astype(np.int32).reshape(-1, 1, 2)], True, color, outline_thick, cv.LINE_AA)
    for i in range(4):
        p = pts[i]
        p_next = pts[(i + 1) % 4]
        p_prev = pts[(i - 1) % 4]
        e1 = p + (p_next - p) * frac
        e2 = p + (p_prev - p) * frac
        cv.line(img, tuple(np.round(p).astype(int)), tuple(np.round(e1).astype(int)), color, bracket_thick, cv.LINE_AA)
        cv.line(img, tuple(np.round(p).astype(int)), tuple(np.round(e2).astype(int)), color, bracket_thick, cv.LINE_AA)


def _draw_search_reticle(img: np.ndarray, color: tuple[int, int, int]) -> None:
    fh, fw = img.shape[:2]
    rw, rh = min(320, fw // 3), min(240, fh // 3)
    cx, cy = fw // 2, fh // 2
    x0, y0, x1, y1 = cx - rw // 2, cy - rh // 2, cx + rw // 2, cy + rh // 2
    arm = 24
    for (px, py, dx, dy) in ((x0, y0, 1, 1), (x1, y0, -1, 1), (x1, y1, -1, -1), (x0, y1, 1, -1)):
        cv.line(img, (px, py), (px + dx * arm, py), color, 2, cv.LINE_AA)
        cv.line(img, (px, py), (px, py + dy * arm), color, 2, cv.LINE_AA)


def _draw_centered_prompt(img: np.ndarray, text: str, y: int, bg: tuple[int, int, int], fg: tuple[int, int, int]) -> None:
    fw = img.shape[1]
    tw, th = _text_size(text, 0.52, 1)
    pad_x, pad_y = 14, 7
    w, h = tw + 2 * pad_x, th + 2 * pad_y
    x0 = max(10, (fw - w) // 2)
    cv.rectangle(img, (x0, y), (x0 + w, y + h), bg, -1)
    cv.rectangle(img, (x0, y), (x0 + w, y + h), fg, 1)
    cv.putText(img, text, (x0 + pad_x, y + h - pad_y - 1), cv.FONT_HERSHEY_SIMPLEX, 0.52, fg, 1, cv.LINE_AA)


def _draw_debug_grid_mesh(
    img: np.ndarray,
    corners: np.ndarray,
    rows: int,
    cols: int,
    letters_obj: Optional[object] = None,
) -> None:
    """Debug T2+T3 overlay: subtle inner cell mesh, R×C badge, and low-confidence '?' cell markers."""
    pts = np.asarray(corners, dtype=np.float32).reshape(4, 2)
    if rows <= 0 or cols <= 0 or not np.isfinite(pts).all():
        return
    tl, tr, br, bl = pts[0], pts[1], pts[2], pts[3]
    mesh_color = (90, 145, 90)
    for r in range(1, rows):
        t = r / float(rows)
        p0 = tl * (1.0 - t) + bl * t
        p1 = tr * (1.0 - t) + br * t
        cv.line(img, tuple(np.round(p0).astype(int)), tuple(np.round(p1).astype(int)), mesh_color, 1, cv.LINE_8)
    for c in range(1, cols):
        t = c / float(cols)
        p0 = tl * (1.0 - t) + tr * t
        p1 = bl * (1.0 - t) + br * t
        cv.line(img, tuple(np.round(p0).astype(int)), tuple(np.round(p1).astype(int)), mesh_color, 1, cv.LINE_8)

    # Top-left R×C badge
    badge = f"T2 {rows}x{cols}"
    tw, th = _text_size(badge, 0.44, 1)
    bx = max(8, min(img.shape[1] - tw - 18, int(round(tl[0]))))
    by = max(8, int(round(tl[1])) - th - 12)
    cv.rectangle(img, (bx, by), (bx + tw + 10, by + th + 8), (24, 24, 28), -1)
    cv.putText(img, badge, (bx + 5, by + th + 3), cv.FONT_HERSHEY_SIMPLEX, 0.44, (80, 225, 90), 1, cv.LINE_AA)

    # T3 low-confidence / '?' cell indicators
    mat = getattr(letters_obj, "letters", None) if letters_obj is not None else None
    conf = getattr(letters_obj, "confidence", None) if letters_obj is not None else None
    if mat is not None and conf is not None and len(mat) == rows and len(mat[0]) == cols:
        src = np.array([[0, 0], [cols, 0], [cols, rows], [0, rows]], dtype=np.float32)
        H = cv.getPerspectiveTransform(src, pts)
        weak_pts = []
        weak_lbls = []
        for r in range(rows):
            for c in range(cols):
                ch = mat[r][c]
                cf = float(conf[r][c])
                if ch == "?" or cf < 0.55:
                    weak_pts.append([c + 0.5, r + 0.5])
                    weak_lbls.append(ch if ch == "?" else f"{ch}?")
        if weak_pts:
            proj = cv.perspectiveTransform(np.array(weak_pts, dtype=np.float32).reshape(-1, 1, 2), H).reshape(-1, 2)
            for (px, py), lbl in zip(proj, weak_lbls):
                ix, iy = int(round(px)), int(round(py))
                cv.putText(img, lbl, (ix - 6, iy + 4), cv.FONT_HERSHEY_SIMPLEX, 0.36, (40, 195, 255), 1, cv.LINE_AA)


def _draw_timing_bar(img: np.ndarray, timings: StageTimings, x: int, y: int, bar_w: int = 320, bar_h: int = 10) -> None:
    """Stacked T1..T5 micro-bar scaled against the 66.7 ms (15 FPS) budget."""
    budget_ms = 66.7
    cv.rectangle(img, (x, y), (x + bar_w, y + bar_h), (45, 45, 52), -1)
    vals = (timings.t1_ms, timings.t2_ms, timings.t3_ms, timings.t4_ms, timings.t5_ms)
    cx = x
    for (_, color), ms in zip(_STAGE_BAR_COLORS, vals):
        if ms <= 0.0:
            continue
        seg_w = max(1, int(round((ms / budget_ms) * bar_w)))
        x_end = min(x + bar_w, cx + seg_w)
        if x_end > cx:
            cv.rectangle(img, (cx, y), (x_end, y + bar_h), color, -1)
            cx = x_end
    cv.rectangle(img, (x, y), (x + bar_w, y + bar_h), (120, 120, 130), 1)
    cv.putText(img, "15 FPS budget (66.7ms)", (x + bar_w + 8, y + bar_h - 1), cv.FONT_HERSHEY_SIMPLEX, 0.38, (180, 180, 190), 1, cv.LINE_AA)


def draw_status_bar(
    img: np.ndarray,
    word_results: Sequence[WordResult],
    state: TrackerState | str,
    fps_ema: float,
    fps_med: float,
    timings: StageTimings,
    debug_mode: bool = False,
    stats: Optional[RenderStats] = None,
    packet: Optional[FramePacket] = None,
    tracking: Optional[TrackingResult] = None,
    t2_ratio: Optional[float] = None,
    toast: str = "",
    cfg: AROverlayConfig = AR_CFG,
    lk_points: Optional[np.ndarray] = None,
    grid_shape: Optional[tuple[int, int]] = None,
) -> np.ndarray:
    """Draws per-stage AR HUD (green locked grid, guidance prompts, multi-row word bar, and T1-T5 debug overlays)."""
    fh, fw = img.shape[:2]
    state_label = state.value if isinstance(state, TrackerState) else str(state)
    state_color = _STATE_COLORS.get(state_label, (120, 255, 160))

    # 1. Per-stage on-frame geometry (T2/T4 grid outline turns green when detected & locked)
    corners = tracking.corners_original if tracking is not None else None
    if corners is not None and state_label not in ("SEARCH", "LOST"):
        outline_color = _STATE_COLORS.get(state_label, (80, 225, 90))
        _draw_corner_brackets(img, corners, outline_color, outline_thick=2, bracket_thick=3)
        if debug_mode:
            rows_cols = grid_shape
            if rows_cols is None and tracking is not None and tracking.letters is not None:
                mat = getattr(tracking.letters, "letters", None)
                if mat:
                    rows_cols = (len(mat), len(mat[0]))
            if rows_cols is not None:
                _draw_debug_grid_mesh(img, corners, rows_cols[0], rows_cols[1], tracking.letters if tracking else None)
    elif state_label == "SEARCH" and tracking is not None:
        _draw_search_reticle(img, _STATE_COLORS["SEARCH"])

    # Debug T4 LK tracked feature points
    if debug_mode and lk_points is not None and len(lk_points) > 0:
        pts_i = np.round(lk_points).astype(np.int32)
        for px, py in pts_i:
            if 0 <= px < fw and 0 <= py < fh:
                cv.circle(img, (int(px), int(py)), 2, (255, 220, 60), -1, cv.LINE_8)

    # Actionable T1/T4 guidance prompt (auto-hidden in clean TRACK)
    prompt_y = 14 if not debug_mode else 108
    if state_label in _STATE_PROMPTS and tracking is not None:
        _draw_centered_prompt(img, _STATE_PROMPTS[state_label], prompt_y, (24, 24, 28), state_color)
        prompt_y += 34
    if packet is not None and packet.blur_score < PREPROCESS_CFG.blur_threshold and state_label not in ("TRACK", "PAUSED", "IMAGE", "END"):
        _draw_centered_prompt(img, "Blurry frame - hold steady", prompt_y, (30, 28, 22), (40, 195, 255))

    # 2. Bottom multi-row wrapping word status bar (never drops words on long lists)
    found = [w for w in word_results if w.found]
    not_found = [w for w in word_results if not w.found]
    colors = assign_word_colors(word_results, cfg.palette_bgr)

    right_text = f"{state_label} | {fps_ema:.1f} FPS"
    rw, _ = _text_size(right_text, 0.50, 1)
    row0_max_x = max(240, fw - rw - 24)
    other_max_x = fw - 12
    pill_start_x = 124 if word_results else 164

    found_specs = [
        (f"{w.word}?" if w.uncertain else w.word, colors[w.word], (60, 200, 255) if w.uncertain else None, (255, 255, 255))
        for w in found
    ]
    nf_specs = [
        (w.word, cfg.not_found_bg_bgr, cfg.not_found_border_bgr, (220, 220, 232))
        for w in not_found
    ]

    found_rows = _layout_pills_wrapped(found_specs, pill_start_x, row0_max_x, other_max_x, max_rows=3)
    nf_rows = _layout_pills_wrapped(nf_specs, pill_start_x, other_max_x, other_max_x, max_rows=2)

    row_step = 24
    n_found_rows = max(1, len(found_rows))
    n_nf_rows = len(nf_rows)
    hint_h = 18
    bar_h = 10 + (n_found_rows + n_nf_rows) * row_step + (4 if n_nf_rows else 0) + hint_h
    y0 = max(0, fh - bar_h)

    roi = img[y0:fh, :]
    dark = _get_solid_bg(_BAR_BG_CACHE, fh - y0, fw, (28, 22, 18))
    cv.addWeighted(dark, cfg.status_bar_alpha, roi, 1.0 - cfg.status_bar_alpha, 0.0, dst=roi)

    font = cv.FONT_HERSHEY_SIMPLEX
    header = f"FOUND {len(found)}/{len(word_results)}" if word_results else "AR WORD SEARCH"
    cv.putText(img, header, (12, y0 + 21), font, 0.48, (245, 245, 245), 1, cv.LINE_AA)
    cv.putText(img, right_text, (max(12, fw - rw - 14), y0 + 21), font, 0.50, state_color, 1, cv.LINE_AA)

    for r_i, row_items in enumerate(found_rows):
        ry = y0 + 6 + r_i * row_step
        for (px, pw, ph, lbl, bg, border, fg) in row_items:
            _draw_pill_at(img, lbl, px, ry, pw, ph, bg, border, fg)

    if nf_rows:
        nf_y0 = y0 + 6 + n_found_rows * row_step + 4
        cv.putText(img, "NOT FOUND", (12, nf_y0 + 15), font, 0.44, (185, 185, 200), 1, cv.LINE_AA)
        for r_i, row_items in enumerate(nf_rows):
            ry = nf_y0 + r_i * row_step
            for (px, pw, ph, lbl, bg, border, fg) in row_items:
                _draw_pill_at(img, lbl, px, ry, pw, ph, bg, border, fg)

    # Compact keybind strip along the bottom edge
    hint = "Space:Pause  |  R:Reset  |  S:Snapshot  |  D:Debug  |  Q/ESC:Quit"
    cv.putText(img, hint, (12, fh - 5), font, 0.38, (175, 175, 185), 1, cv.LINE_AA)

    # 3. Debug Mode HUD (T1..T5 telemetry panel + stacked timing bar + T1 binary inset)
    if debug_mode:
        reproj = stats.reprojection_error_px if stats is not None else 0.0
        occ_pct = 100.0 * stats.occluded_ratio if stats is not None else 0.0
        blur = packet.blur_score if packet is not None else 0.0
        cache_tag = "HIT" if (stats is not None and stats.overlay_cache_hit) else "MISS"

        line1 = f"DEBUG | Med FPS:{fps_med:.1f} | Reproj:{reproj:.2f}px | Cache:{cache_tag} | Occ:{occ_pct:.0f}% | Blur:{blur:.0f}"
        line2 = (
            f"T1:{timings.t1_ms:.1f}  T2:{timings.t2_ms:.1f}  T3:{timings.t3_ms:.1f}  "
            f"T4:{timings.t4_ms:.1f}  T5:{timings.t5_ms:.1f} | Tot:{timings.total_ms:.1f} ms"
        )
        if timings.t3_status != "idle":
            worker = "" if timings.t3_worker_ms is None else f" {timings.t3_worker_ms:.0f}ms"
            line2 += f" | OCR:{timings.t3_status}{worker}"
        extra = ""
        if tracking is not None:
            t2_pct = f" | T2:{100.0 * t2_ratio:.0f}%" if t2_ratio is not None else ""
            msg = f" | {tracking.message}" if tracking.message else ""
            extra = f"T4 pts:{tracking.tracked_points} err:{tracking.reprojection_error:.2f}px mot:{tracking.paper_motion_px:.1f}px{t2_pct}{msg}"

        dh = 96 if extra else 76
        dw = min(fw - 20, 740)
        d_roi = img[10 : 10 + dh, 10 : 10 + dw]
        dbg_bg = _get_solid_bg(_DEBUG_BG_CACHE, dh, dw, (0, 0, 0))
        cv.addWeighted(dbg_bg, 0.74, d_roi, 0.26, 0.0, dst=d_roi)
        cv.putText(img, line1, (18, 30), font, 0.46, (80, 225, 90), 1, cv.LINE_AA)
        cv.putText(img, line2, (18, 50), font, 0.45, (205, 255, 205), 1, cv.LINE_AA)
        if extra:
            cv.putText(img, extra, (18, 70), font, 0.43, (185, 230, 255), 1, cv.LINE_AA)
            _draw_timing_bar(img, timings, 18, 82)
        else:
            _draw_timing_bar(img, timings, 18, 62)

        if packet is not None and packet.binary is not None:
            iw = min(UI_CFG.debug_inset_size[0], fw // 5)
            ih = min(UI_CFG.debug_inset_size[1], fh // 5)
            inset = cv.cvtColor(cv.resize(packet.binary, (iw, ih)), cv.COLOR_GRAY2BGR)
            ix0 = fw - iw - 10
            img[10 : 10 + ih, ix0 : ix0 + iw] = inset
            cv.rectangle(img, (ix0, 10), (ix0 + iw, 10 + ih), (80, 225, 90), 1)
            cv.putText(img, "T1 BINARY", (ix0 + 6, 26), font, 0.42, (80, 225, 90), 1, cv.LINE_AA)

    if toast:
        tw, _ = _text_size(toast, 0.64, 2)
        cv.putText(img, toast, ((fw - tw) // 2, max(30, y0 - 16)), font, 0.64, (80, 225, 90), 2, cv.LINE_AA)

    return img
