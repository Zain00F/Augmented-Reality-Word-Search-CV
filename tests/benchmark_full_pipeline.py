"""Full-pipeline (T1 -> T2 -> T3 -> T4 -> T5) accuracy, speed, distance & letter-size benchmark.

Uses real puzzle sheets (imgs/1.png, imgs/2.jpg) plus generated 1280x720 word-search
puzzles with known ground-truth word placements across all 8 directions.

Run:
    python tests/benchmark_full_pipeline.py
"""
from __future__ import annotations

import csv
import math
import statistics
import sys
import time
from pathlib import Path
import cv2 as cv
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from common.config import AR_CFG, PREPROCESS_CFG, TRACKING_CFG, WORDS_PATH
from common.models import StageTimings, TrackerState, TrackingResult, WordResult
from main import search_stabilized_grid
from t1.preprocess import Preprocessor
from t2.grid_detector import GridDetector
from t3_recognition.letter_reader import analyze
from t3_recognition.template_matcher import GLYPH_SIZE, TemplateMatcher
from t3_recognition.word_search_engine import load_words
from t4.tracker import Tracker
from t5.ar_overlay import AROverlayRenderer
from t5.status_bar import draw_status_bar

DEFAULT_WORDS = ["CAMERA", "PIXEL", "KERNEL", "FILTER", "CORNER", "VISION", "MATRIX", "EDGE", "ROBOT"]
PRESENT_WORDS = ["CAMERA", "PIXEL", "KERNEL", "FILTER", "CORNER", "VISION", "MATRIX", "EDGE"]
_DIRS = [(0, 1), (0, -1), (1, 0), (-1, 0), (1, 1), (1, -1), (-1, 1), (-1, -1)]


def build_puzzle_grid(
    rows: int, cols: int, words_to_place: list[str], seed: int = 42
) -> tuple[list[list[str]], dict[str, list[tuple[int, int]]]]:
    """Build a valid word-search letter matrix with exact known paths for every placed word."""
    rng = np.random.default_rng(seed)
    grid: list[list[str]] = [["" for _ in range(cols)] for _ in range(rows)]
    placed: dict[str, list[tuple[int, int]]] = {}

    for idx, word in enumerate(sorted(words_to_place, key=len, reverse=True)):
        ok = False
        dirs = _DIRS[idx % len(_DIRS) :] + _DIRS[: idx % len(_DIRS)]
        for _ in range(400):
            dr, dc = dirs[int(rng.integers(0, len(dirs)))]
            r0 = int(rng.integers(0, rows))
            c0 = int(rng.integers(0, cols))
            r1 = r0 + dr * (len(word) - 1)
            c1 = c0 + dc * (len(word) - 1)
            if not (0 <= r1 < rows and 0 <= c1 < cols):
                continue
            path = [(r0 + dr * k, c0 + dc * k) for k in range(len(word))]
            if all(grid[r][c] in ("", ch) for (r, c), ch in zip(path, word)):
                for (r, c), ch in zip(path, word):
                    grid[r][c] = ch
                placed[word] = path
                ok = True
                break
        if not ok:
            raise RuntimeError(f"Could not place '{word}' in {rows}x{cols} grid")

    alphabet = list("ABCDEFGHIJKLMNPQSTUVWXYZ")
    for r in range(rows):
        for c in range(cols):
            if not grid[r][c]:
                grid[r][c] = alphabet[int(rng.integers(0, len(alphabet)))]
    return grid, placed


def render_puzzle_sheet(
    letters: list[list[str]],
    frame_w: int = 1280,
    frame_h: int = 720,
    grid_height_frac: float = 0.65,
    font_ratio: float = 0.56,
    thickness_ratio: float = 0.085,
    tilt_deg: float = 0.0,
    persp_skew: float = 0.0,
    shadow_strength: float = 0.0,
    hand_occlusion: bool = False,
) -> tuple[np.ndarray, dict[str, float]]:
    """Render a realistic 1280x720 camera frame of a printed word-search sheet on a desk."""
    rows, cols = len(letters), len(letters[0])
    cell_hi = 80
    gw, gh = cols * cell_hi, rows * cell_hi
    pad_x, pad_top, pad_bot = int(0.9 * cell_hi), int(1.6 * cell_hi), int(1.1 * cell_hi)
    sheet_w, sheet_h = gw + 2 * pad_x, gh + pad_top + pad_bot

    sheet = np.full((sheet_h, sheet_w, 3), 244, dtype=np.uint8)
    cv.putText(
        sheet, "WORD SEARCH", (pad_x + max(0, gw // 2 - 190), int(pad_top * 0.62)),
        cv.FONT_HERSHEY_SIMPLEX, 1.5, (25, 25, 25), 3, cv.LINE_AA,
    )
    bx0, by0, bx1, by1 = pad_x, pad_top, pad_x + gw, pad_top + gh
    cv.rectangle(sheet, (bx0, by0), (bx1, by1), (20, 20, 20), 6)

    font = cv.FONT_HERSHEY_SIMPLEX
    (_, base_h), _ = cv.getTextSize("M", font, 1.0, 2)
    font_scale = max(0.35, (cell_hi * font_ratio) / max(1, base_h))
    thick = max(1, int(round(cell_hi * thickness_ratio)))

    for r in range(rows):
        for c in range(cols):
            ch = letters[r][c]
            (tw, th), _ = cv.getTextSize(ch, font, font_scale, thick)
            cx = bx0 + int((c + 0.5) * cell_hi) - tw // 2
            cy = by0 + int((r + 0.5) * cell_hi) + th // 2
            cv.putText(sheet, ch, (cx, cy), font, font_scale, (22, 22, 22), thick, cv.LINE_AA)

    bg = np.empty((frame_h, frame_w, 3), dtype=np.uint8)
    grad = np.linspace(85, 115, frame_w, dtype=np.float32)
    bg[:, :, 0] = np.clip(grad * 0.70, 0, 255).astype(np.uint8)
    bg[:, :, 1] = np.clip(grad * 0.90, 0, 255).astype(np.uint8)
    bg[:, :, 2] = np.clip(grad * 1.15, 0, 255).astype(np.uint8)

    scale = (frame_h * grid_height_frac) / float(gh)
    sw, sh = sheet_w * scale, sheet_h * scale
    cx, cy = frame_w * 0.5, frame_h * 0.5

    src_sheet = np.array([[0, 0], [sheet_w, 0], [sheet_w, sheet_h], [0, sheet_h]], dtype=np.float32)
    dst_sheet = np.array(
        [
            [cx - sw / 2 + sw * persp_skew, cy - sh / 2 + sh * persp_skew * 0.4],
            [cx + sw / 2 - sw * persp_skew, cy - sh / 2 - sh * persp_skew * 0.2],
            [cx + sw / 2 + sw * persp_skew * 0.5, cy + sh / 2 + sh * persp_skew * 0.2],
            [cx - sw / 2 - sw * persp_skew * 0.5, cy + sh / 2 - sh * persp_skew * 0.3],
        ],
        dtype=np.float32,
    )

    if abs(tilt_deg) > 1e-3:
        rad = math.radians(tilt_deg)
        R = np.array([[math.cos(rad), -math.sin(rad)], [math.sin(rad), math.cos(rad)]], dtype=np.float32)
        center = np.array([[cx, cy]], dtype=np.float32)
        dst_sheet = (dst_sheet - center) @ R.T + center

    H = cv.getPerspectiveTransform(src_sheet, dst_sheet)
    warped_sheet = cv.warpPerspective(sheet, H, (frame_w, frame_h), flags=cv.INTER_AREA)
    sheet_mask = cv.warpPerspective(
        np.full((sheet_h, sheet_w), 255, dtype=np.uint8), H, (frame_w, frame_h), flags=cv.INTER_NEAREST
    )
    frame = bg.copy()
    frame[sheet_mask > 0] = warped_sheet[sheet_mask > 0]

    if shadow_strength > 0:
        x_grad = np.linspace(1.0, 1.0 - shadow_strength, frame_w, dtype=np.float32)[None, :, None]
        frame = np.clip(frame.astype(np.float32) * x_grad, 0, 255).astype(np.uint8)

    if hand_occlusion:
        pts = np.array(
            [[int(cx + sw * 0.12), frame_h], [int(cx + sw * 0.05), int(cy + sh * 0.12)],
             [int(cx + sw * 0.18), int(cy + sh * 0.08)], [int(cx + sw * 0.30), frame_h]],
            dtype=np.int32,
        )
        cv.fillPoly(frame, [pts], (125, 155, 205))

    cell_px_screen = (frame_h * grid_height_frac) / float(rows)
    letter_px_screen = cell_px_screen * font_ratio
    return frame, {
        "cell_px": round(cell_px_screen, 1),
        "letter_px": round(letter_px_screen, 1),
        "grid_h_px": round(frame_h * grid_height_frac, 1),
    }


def evaluate_case(
    name: str,
    frame: np.ndarray,
    words: list[str],
    expected_present: set[str],
    expected_paths: dict[str, list[tuple[int, int]]] | None,
    matcher: TemplateMatcher,
    out_dir: Path,
    meta_extra: dict[str, float] | None = None,
) -> dict:
    """Run single-frame T1->T2->T3->T5 solve and verify words, paths, and timings."""
    pre = Preprocessor(PREPROCESS_CFG)
    det = GridDetector()
    renderer = AROverlayRenderer(AR_CFG)
    timings = StageTimings()

    t0 = time.perf_counter()
    packet = pre.process(frame)
    timings.t1_ms = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    grid = det.detect(packet)
    timings.t2_ms = (time.perf_counter() - t0) * 1000.0

    word_results = [WordResult(w, False) for w in words]
    letter_grid = None
    if grid.found:
        t0 = time.perf_counter()
        out = analyze(grid, words, tolerant=True, matcher=matcher)
        timings.t3_ms = (time.perf_counter() - t0) * 1000.0
        if out is not None:
            letter_grid, word_results = out

    tracking = TrackingResult(
        state=TrackerState.TRACK if grid.found else TrackerState.SEARCH,
        corners_original=grid.corners_original if grid.found else None,
        H_warped_to_original=grid.H_warped_to_original if grid.found else None,
        letters=letter_grid,
    )
    t0 = time.perf_counter()
    rendered = renderer.render(
        packet.full_bgr, tracking, word_results,
        grid_shape=(grid.rows, grid.cols) if grid.found else None,
        in_place=False,
    )
    vis = draw_status_bar(
        rendered, word_results, tracking.state, 30.0, 30.0, timings,
        debug_mode=True, stats=renderer.last_stats, packet=packet, tracking=tracking,
    )
    timings.t5_ms = (time.perf_counter() - t0) * 1000.0
    cv.imwrite(str(out_dir / f"{name}.png"), vis)

    found_map = {w.word: w for w in word_results if w.found}
    tp = len(set(found_map) & expected_present)
    fp = len(set(found_map) - expected_present)

    path_ok = 0
    if expected_paths and grid.found and letter_grid is not None:
        for w, gt_path in expected_paths.items():
            if w in found_map and len(found_map[w].path) == len(gt_path):
                res_letters = "".join(letter_grid.letters[r][c] for r, c in found_map[w].path)
                if sum(a == b for a, b in zip(res_letters, w)) >= len(w) - 1:
                    path_ok += 1

    cell_px = meta_extra["cell_px"] if meta_extra else (
        float(np.linalg.norm(grid.corners_original[1] - grid.corners_original[0]) / max(1, grid.cols))
        if grid.found and grid.corners_original is not None else 0.0
    )
    letter_px = meta_extra["letter_px"] if meta_extra else round(cell_px * 0.56, 1)

    return {
        "case": name,
        "grid_ok": grid.found,
        "grid_rc": f"{grid.rows}x{grid.cols}" if grid.found else "-",
        "cell_px": round(cell_px, 1),
        "letter_px": round(letter_px, 1),
        "found": f"{tp}/{len(expected_present)}",
        "fp": fp,
        "path_ok": f"{path_ok}/{len(expected_paths)}" if expected_paths else "-",
        "t1_ms": round(timings.t1_ms, 1),
        "t2_ms": round(timings.t2_ms, 1),
        "t3_ms": round(timings.t3_ms, 1),
        "t5_ms": round(timings.t5_ms, 2),
        "solve_ms": round(timings.total_ms, 1),
    }


def benchmark_live_tracking_speed(
    frame: np.ndarray, words: list[str], matcher: TemplateMatcher, n_frames: int = 40
) -> dict:
    """Simulate a 40-frame live 1280x720 camera stream with handheld jitter through T1->T2->T3->T4->T5."""
    pre = Preprocessor(PREPROCESS_CFG)
    det = GridDetector()
    tracker = Tracker(TRACKING_CFG)
    renderer = AROverlayRenderer(AR_CFG)
    word_results = [WordResult(w, False) for w in words]

    frame_ms: list[float] = []
    t1_list, t2_list, t3_list, t4_list, t5_list = [], [], [], [], []
    h, w = frame.shape[:2]

    for i in range(n_frames):
        if i < 12:
            cur = frame
        else:
            dx = 8.0 * math.sin(i * 0.25)
            dy = 5.0 * math.cos(i * 0.20)
            M = np.array([[1.0, 0.0, dx], [0.0, 1.0, dy]], dtype=np.float32)
            cur = cv.warpAffine(frame, M, (w, h), borderMode=cv.BORDER_REPLICATE)

        t_frame0 = time.perf_counter()
        timings = StageTimings()

        t0 = time.perf_counter()
        packet = pre.process(cur)
        timings.t1_ms = (time.perf_counter() - t0) * 1000.0

        t0 = time.perf_counter()
        grid = det.detect(packet) if tracker.needs_detection() else None
        timings.t2_ms = (time.perf_counter() - t0) * 1000.0

        t0 = time.perf_counter()
        lg = None
        if tracker.needs_reading(packet):
            rg = tracker.reading_grid(packet)
            if rg is not None:
                out = analyze(rg, words, tolerant=True, matcher=matcher)
                lg = out[0] if out is not None else None
        timings.t3_ms = (time.perf_counter() - t0) * 1000.0

        t0 = time.perf_counter()
        tracking = tracker.update(packet, grid, lg)
        timings.t4_ms = (time.perf_counter() - t0) * 1000.0

        if tracking.state in (TrackerState.LOST, TrackerState.SEARCH):
            word_results = [WordResult(wd, False) for wd in words]
        elif tracking.grid_changed and tracking.letters is not None:
            t0 = time.perf_counter()
            word_results = search_stabilized_grid(tracking.letters, words)
            timings.t3_ms += (time.perf_counter() - t0) * 1000.0

        t0 = time.perf_counter()
        rendered = renderer.render(packet.full_bgr, tracking, word_results, in_place=False)
        draw_status_bar(
            rendered, word_results, tracking.state, 30.0, 30.0, timings,
            debug_mode=False, stats=renderer.last_stats, packet=packet, tracking=tracking,
            t2_ratio=tracker.stats.detect_ratio,
        )
        timings.t5_ms = (time.perf_counter() - t0) * 1000.0
        total_ms = (time.perf_counter() - t_frame0) * 1000.0

        if i >= 12:
            frame_ms.append(total_ms)
            t1_list.append(timings.t1_ms)
            t2_list.append(timings.t2_ms)
            t3_list.append(timings.t3_ms)
            t4_list.append(timings.t4_ms)
            t5_list.append(timings.t5_ms)

    med_ms = statistics.median(frame_ms)
    return {
        "final_state": tracking.state.value,
        "found": sum(1 for r in word_results if r.found),
        "total_words": len(words),
        "median_fps": round(1000.0 / max(med_ms, 1e-3), 1),
        "median_ms": round(med_ms, 2),
        "t1_med": round(statistics.median(t1_list), 2),
        "t2_med": round(statistics.median(t2_list), 2),
        "t3_med": round(statistics.median(t3_list), 2),
        "t4_med": round(statistics.median(t4_list), 2),
        "t5_med": round(statistics.median(t5_list), 2),
        "t2_ratio_pct": round(100.0 * tracker.stats.detect_ratio, 1),
        "cache_hit": renderer.last_stats.overlay_cache_hit,
    }


def main() -> None:
    out_dir = ROOT / "imgs" / "tests" / "full_pipeline"
    out_dir.mkdir(parents=True, exist_ok=True)

    words = load_words(WORDS_PATH) if WORDS_PATH.is_file() else DEFAULT_WORDS
    expected_present = set(w for w in PRESENT_WORDS if w in words)

    print("Warming up T3 TemplateMatcher...")
    matcher = TemplateMatcher()
    matcher.match_batch(np.zeros((1, GLYPH_SIZE, GLYPH_SIZE), dtype=np.float32))

    rows_out: list[dict] = []

    # 1. Real reference images (if present)
    for tag, rel in [("01_real_example_1", "imgs/1.png"), ("02_real_example_2", "imgs/2.jpg")]:
        p = ROOT / rel
        if p.is_file():
            img = cv.imread(str(p))
            if img is not None:
                rows_out.append(evaluate_case(tag, img, words, expected_present, None, matcher, out_dir))

    grid10, paths10 = build_puzzle_grid(10, 10, PRESENT_WORDS, seed=7)

    # 2. Distance sweep (paper grid height from 72% down to 16% of 720p frame)
    for idx, frac in enumerate([0.72, 0.55, 0.42, 0.30, 0.22, 0.16], start=3):
        frame, meta = render_puzzle_sheet(grid10, grid_height_frac=frac)
        rows_out.append(
            evaluate_case(
                f"{idx:02d}_dist_{int(frac*100)}pct", frame, DEFAULT_WORDS,
                set(PRESENT_WORDS), paths10, matcher, out_dir, meta,
            )
        )

    # 3. Letter size sweep (font_ratio from tiny 0.28 up to large 0.72 at 55% frame height)
    for idx, (label, fr, tr) in enumerate(
        [("tiny", 0.28, 0.05), ("small", 0.40, 0.065), ("normal", 0.56, 0.085), ("large", 0.72, 0.11)],
        start=9,
    ):
        frame, meta = render_puzzle_sheet(grid10, grid_height_frac=0.55, font_ratio=fr, thickness_ratio=tr)
        rows_out.append(
            evaluate_case(
                f"{idx:02d}_letter_{label}", frame, DEFAULT_WORDS,
                set(PRESENT_WORDS), paths10, matcher, out_dir, meta,
            )
        )

    # 4. Grid density sweep (8x8, 12x12, 16x16)
    for idx, (r, c) in enumerate([(8, 8), (12, 12), (16, 16)], start=13):
        g, pths = build_puzzle_grid(r, c, PRESENT_WORDS, seed=10 + idx)
        frame, meta = render_puzzle_sheet(g, grid_height_frac=0.68)
        rows_out.append(
            evaluate_case(
                f"{idx:02d}_grid_{r}x{c}", frame, DEFAULT_WORDS,
                set(PRESENT_WORDS), pths, matcher, out_dir, meta,
            )
        )

    # 5. Geometry, lighting & occlusion stress cases
    stress_specs = [
        ("16_persp_tilt_25deg", dict(grid_height_frac=0.58, tilt_deg=25.0, persp_skew=0.08)),
        ("17_rotated_90deg", dict(grid_height_frac=0.58, tilt_deg=90.0)),
        ("18_rotated_180deg", dict(grid_height_frac=0.58, tilt_deg=180.0)),
        ("19_shadow_45pct", dict(grid_height_frac=0.58, shadow_strength=0.45)),
        ("20_hand_occlusion", dict(grid_height_frac=0.58, hand_occlusion=True)),
    ]
    for name, kwargs in stress_specs:
        frame, meta = render_puzzle_sheet(grid10, **kwargs)
        rows_out.append(
            evaluate_case(name, frame, DEFAULT_WORDS, set(PRESENT_WORDS), paths10, matcher, out_dir, meta)
        )

    hdr = f"{'case':22s} {'det':>4s} {'grid':>6s} {'cell':>6s} {'ltr':>6s} {'found':>6s} {'fp':>3s} {'T1':>5s} {'T2':>6s} {'T3':>6s} {'T5':>5s} {'tot':>6s}"
    print("\n" + hdr)
    print("-" * len(hdr))
    for r in rows_out:
        print(
            f"{r['case']:22s} {str(r['grid_ok']):>4s} {r['grid_rc']:>6s} "
            f"{r['cell_px']:5.1f}p {r['letter_px']:5.1f}p {r['found']:>6s} {r['fp']:3d} "
            f"{r['t1_ms']:5.1f} {r['t2_ms']:6.1f} {r['t3_ms']:6.1f} {r['t5_ms']:5.2f} {r['solve_ms']:6.1f}"
        )

    live_frame, _ = render_puzzle_sheet(grid10, grid_height_frac=0.60, tilt_deg=8.0, persp_skew=0.04)
    live = benchmark_live_tracking_speed(live_frame, DEFAULT_WORDS, matcher, n_frames=40)
    print("\n=== Live 40-Frame T1->T2->T3->T4->T5 Benchmark (1280x720) ===")
    print(
        f"State: {live['final_state']} | Found: {live['found']}/{len(PRESENT_WORDS)} | "
        f"Steady-state Median FPS: {live['median_fps']:.1f} ({live['median_ms']:.2f} ms/frame) "
        f"[Target >= 15 FPS: {'PASS' if live['median_fps'] >= 15.0 else 'FAIL'}]"
    )
    print(
        f"Stage medians (ms): T1={live['t1_med']}  T2={live['t2_med']}  T3={live['t3_med']}  "
        f"T4={live['t4_med']}  T5={live['t5_med']} | T2 rate={live['t2_ratio_pct']}% | Cache hit={live['cache_hit']}"
    )

    csv_path = out_dir / "summary.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows_out[0].keys()))
        w.writeheader()
        w.writerows(rows_out)
    print(f"\nSaved {len(rows_out)} annotated outputs + report to '{out_dir}'.")


if __name__ == "__main__":
    main()