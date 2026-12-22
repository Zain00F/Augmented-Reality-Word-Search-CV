from typing import Optional, Sequence
import cv2 as cv
import numpy as np

from common.config import AR_CFG, UI_CFG, AROverlayConfig
from common.models import FramePacket, RenderStats, StageTimings, TrackerState, TrackingResult, WordResult
from t5.ar_overlay import assign_word_colors

_BAR_BG_CACHE: dict[tuple[int, int], np.ndarray] = {}
_DEBUG_BG_CACHE: dict[tuple[int, int], np.ndarray] = {}

_STATE_COLORS: dict[str, tuple[int, int, int]] = {
    "SEARCH": (210, 210, 210),
    "LOCK": (0, 235, 255),
    "READ": (0, 175, 255),
    "TRACK": (120, 255, 160),
    "LOST": (90, 90, 255),
}


def _get_solid_bg(cache: dict[tuple[int, int], np.ndarray], h: int, w: int, color: tuple[int, int, int]) -> np.ndarray:
    buf = cache.get((h, w))
    if buf is None:
        buf = np.empty((h, w, 3), dtype=np.uint8)
        buf[:] = color
        cache[(h, w)] = buf
    return buf


def _draw_pill(
    img: np.ndarray,
    text: str,
    x: int,
    y: int,
    bg_bgr: tuple[int, int, int],
    border_bgr: Optional[tuple[int, int, int]] = None,
    text_bgr: tuple[int, int, int] = (255, 255, 255),
) -> int:
    font = cv.FONT_HERSHEY_SIMPLEX
    scale, thick = 0.48, 1
    (tw, th), _ = cv.getTextSize(text, font, scale, thick)
    pad_x, pad_y = 8, 5
    w = tw + 2 * pad_x
    h = th + 2 * pad_y
    if x + w > img.shape[1] - 10:
        return x
    cv.rectangle(img, (x, y), (x + w, y + h), bg_bgr, -1)
    if border_bgr is not None:
        cv.rectangle(img, (x, y), (x + w, y + h), border_bgr, 1)
    cv.putText(img, text, (x + pad_x, y + h - pad_y - 1), font, scale, text_bgr, thick, cv.LINE_AA)
    return x + w + 6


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
) -> np.ndarray:
    """Draws compact bottom status bar (words, state, FPS) and optional debug HUD directly on img."""
    fh, fw = img.shape[:2]
    state_label = state.value if isinstance(state, TrackerState) else str(state)
    found = [w for w in word_results if w.found]
    not_found = [w for w in word_results if not w.found]
    colors = assign_word_colors(word_results, cfg.palette_bgr)

    bar_h = 68 if not_found else 40
    y0 = max(0, fh - bar_h)

    roi = img[y0:fh, :]
    dark = _get_solid_bg(_BAR_BG_CACHE, fh - y0, fw, (38, 26, 18))
    cv.addWeighted(dark, cfg.status_bar_alpha, roi, 1.0 - cfg.status_bar_alpha, 0.0, dst=roi)

    font = cv.FONT_HERSHEY_SIMPLEX
    header = f"FOUND {len(found)}/{len(word_results)}" if word_results else "AR WORD SEARCH"
    cv.putText(img, header, (12, y0 + 24), font, 0.52, (240, 240, 240), 1, cv.LINE_AA)

    x = 132 if word_results else 170
    for item in found:
        label = f"{item.word}?" if item.uncertain else item.word
        x = _draw_pill(img, label, x, y0 + 8, colors[item.word])

    right_text = f"{state_label} | {fps_ema:.1f} FPS"
    (rw, _), _ = cv.getTextSize(right_text, font, 0.52, 1)
    state_color = _STATE_COLORS.get(state_label, (120, 255, 160))
    cv.putText(img, right_text, (max(12, fw - rw - 14), y0 + 24), font, 0.52, state_color, 1, cv.LINE_AA)

    if not_found:
        cv.putText(img, "NOT FOUND", (12, y0 + 54), font, 0.48, (180, 180, 195), 1, cv.LINE_AA)
        x = 132
        for item in not_found:
            x = _draw_pill(
                img, item.word, x, y0 + 38,
                cfg.not_found_bg_bgr, border_bgr=cfg.not_found_border_bgr, text_bgr=(215, 215, 225),
            )

    if debug_mode:
        reproj = stats.reprojection_error_px if stats is not None else 0.0
        blur = packet.blur_score if packet is not None else 0.0
        cache_tag = "HIT" if (stats is not None and stats.overlay_cache_hit) else "MISS"
        line1 = (
            f"DEBUG | Med FPS: {fps_med:.1f} | Reproj: {reproj:.2f}px | "
            f"Cache: {cache_tag} | Blur: {blur:.0f}"
        )
        line2 = (
            f"T1:{timings.t1_ms:.1f}  T2:{timings.t2_ms:.1f}  "
            f"T3:{timings.t3_ms:.1f}  T4:{timings.t4_ms:.1f}  "
            f"T5:{timings.t5_ms:.1f} | Tot:{timings.total_ms:.1f} ms"
        )
        extra = ""
        if tracking is not None:
            t2_pct = f" | T2:{100.0 * t2_ratio:.0f}%" if t2_ratio is not None else ""
            msg = f" | {tracking.message}" if tracking.message else ""
            extra = f"T4 pts:{tracking.tracked_points} err:{tracking.reprojection_error:.2f}px{t2_pct}{msg}"

        dh = 80 if extra else 58
        dw = min(fw - 20, 720)
        d_roi = img[10 : 10 + dh, 10 : 10 + dw]
        dbg_bg = _get_solid_bg(_DEBUG_BG_CACHE, dh, dw, (0, 0, 0))
        cv.addWeighted(dbg_bg, 0.72, d_roi, 0.28, 0.0, dst=d_roi)
        cv.putText(img, line1, (18, 32), font, 0.50, (0, 255, 120), 1, cv.LINE_AA)
        cv.putText(img, line2, (18, 56), font, 0.48, (200, 255, 200), 1, cv.LINE_AA)
        if extra:
            cv.putText(img, extra, (18, 78), font, 0.45, (180, 230, 255), 1, cv.LINE_AA)

        if packet is not None and packet.binary is not None:
            iw = min(UI_CFG.debug_inset_size[0], fw // 4)
            ih = min(UI_CFG.debug_inset_size[1], fh // 4)
            inset = cv.cvtColor(cv.resize(packet.binary, (iw, ih)), cv.COLOR_GRAY2BGR)
            img[10 : 10 + ih, fw - iw - 10 : fw - 10] = inset

    if toast:
        (tw, _), _ = cv.getTextSize(toast, font, 0.68, 2)
        cv.putText(img, toast, ((fw - tw) // 2, max(30, y0 - 16)), font, 0.68, (0, 255, 120), 2, cv.LINE_AA)

    return img