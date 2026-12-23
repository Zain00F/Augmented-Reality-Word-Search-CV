import argparse
from collections import deque
from dataclasses import replace
from pathlib import Path
import statistics
import time
import cv2 as cv
import numpy as np

from common.config import (
    AR_CFG,
    BASE_DIR,
    PREPROCESS_CFG,
    TRACKING_CFG,
    UI_CFG,
    VIDEO_CFG,
    VIDEOSOURCE_DIR,
    WORDS_PATH,
)
from common.models import FramePacket, LetterGrid, StageTimings, TrackerState, TrackingResult, WordResult
from t1.preprocess import Preprocessor
from t1.video_capture import Video, window_closed
from t2.grid_detector import GridDetector
from t3_recognition.letter_reader import analyze, map_cell_to_original
from t3_recognition.template_matcher import GLYPH_SIZE, TemplateMatcher
from t3_recognition.word_search_engine import find_words, load_words
from t4.tracker import Tracker
from t5.ar_overlay import AROverlayRenderer
from t5.status_bar import draw_status_bar


def _rotate_nested(matrix: list[list], k: int) -> list[list]:
    rows, cols = len(matrix), len(matrix[0])
    arr = np.empty((rows, cols), dtype=object)
    for r in range(rows):
        for c in range(cols):
            arr[r, c] = matrix[r][c]
    rot = np.rot90(arr, k % 4)
    return [[rot[r, c] for c in range(rot.shape[1])] for r in range(rot.shape[0])]


def search_stabilized_grid(letter_grid: LetterGrid, words: list[str]) -> list[WordResult]:
    """Rotate stabilized grid upright by its orientation, search words, then map paths back to T2 indexing."""
    rows, cols = len(letter_grid.letters), len(letter_grid.letters[0])
    k = int(letter_grid.orientation) % 4
    raw = find_words(
        _rotate_nested(letter_grid.letters, k),
        words,
        candidates=_rotate_nested(letter_grid.candidates, k),
        confidence=_rotate_nested(letter_grid.confidence, k),
        tolerant=True,
    )
    mapped: list[WordResult] = []
    for item in raw:
        if not item.found or not item.path:
            mapped.append(WordResult(word=item.word, found=False))
            continue
        path = [map_cell_to_original(r, c, rows, cols, k) for r, c in item.path]
        direction = (path[1][0] - path[0][0], path[1][1] - path[0][1]) if len(path) >= 2 else (0, 0)
        mapped.append(WordResult(item.word, True, path[0], direction, path, item.uncertain))
    return mapped


def _get_lk_points_full(tracker: Tracker) -> np.ndarray | None:
    paper = getattr(tracker, "paper", None)
    if paper is not None and paper.is_active and paper._cur_pts is not None and len(paper._cur_pts) > 0:
        s = float(paper._scale) if paper._scale > 0 else 1.0
        return paper._cur_pts / s
    return None


def _mirror_tracking_for_display(
    tracking: TrackingResult, lk_pts: np.ndarray | None, fw: int
) -> tuple[TrackingResult, np.ndarray | None]:
    if tracking.corners_original is not None:
        mc = tracking.corners_original.copy()
        mc[:, 0] = (fw - 1) - mc[:, 0]
        # Swap TL<->TR and BL<->BR so corner order stays consistent after horizontal flip
        mc = mc[[1, 0, 3, 2]]
        tracking = replace(tracking, corners_original=mc)
    if lk_pts is not None:
        lk_pts = lk_pts.copy()
        lk_pts[:, 0] = (fw - 1) - lk_pts[:, 0]
    return tracking, lk_pts


def _default_words_path() -> str:
    if WORDS_PATH.is_file():
        return str(WORDS_PATH)
    alt = BASE_DIR / "words.txt"
    return str(alt) if alt.is_file() else str(WORDS_PATH)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Classical CV Real-Time AR Word Search Solver")
    parser.add_argument("--source", default=VIDEOSOURCE_DIR[0], help="Camera index (0), video file, image, or folder")
    parser.add_argument("--words", default=_default_words_path(), help="Path to target words list (one word per line)")
    parser.add_argument("--mirror", action="store_true", help="Mirror display horizontally (keeps letters readable for T3)")
    parser.add_argument("--debug", action="store_true", help="Start with Debug Mode enabled")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    words_path = Path(args.words)
    if not words_path.is_file():
        print(f"Words file not found: {words_path}\nCreate it with one word per line or pass --words <path>.")
        return

    words = load_words(words_path)
    if not words:
        print(f"Words file is empty or has no valid A-Z words: {words_path}")
        return

    keys = UI_CFG.keys
    window_name = UI_CFG.window_name
    mirror_display = bool(args.mirror or VIDEO_CFG.mirror)
    video_cfg = replace(VIDEO_CFG, mirror=False)

    # Warm up T3 template bank before opening the live stream
    matcher = TemplateMatcher()
    matcher.match_batch(np.zeros((1, GLYPH_SIZE, GLYPH_SIZE), dtype=np.float32))

    preprocessor = Preprocessor(PREPROCESS_CFG)
    detector = GridDetector()
    tracker = Tracker(TRACKING_CFG)
    renderer = AROverlayRenderer(AR_CFG)

    cv.namedWindow(window_name, cv.WINDOW_NORMAL)

    fps_history: deque[float] = deque(maxlen=UI_CFG.fps_window_size)
    fps_ema = 0.0
    prev_time = time.perf_counter()
    paused = False
    debug_mode = bool(args.debug)
    toast, toast_until = "", 0.0

    word_results: list[WordResult] = [WordResult(w, False) for w in words]
    last_rendered: np.ndarray | None = None
    last_packet: FramePacket | None = None
    last_tracking = TrackingResult(state=TrackerState.SEARCH)
    last_lk_pts: np.ndarray | None = None
    last_grid_shape: tuple[int, int] | None = None
    last_timings = StageTimings()

    def _reset_pipeline() -> None:
        nonlocal word_results, last_tracking, last_lk_pts, last_grid_shape
        tracker.reset()
        renderer.reset()
        word_results = [WordResult(w, False) for w in words]
        last_tracking = TrackingResult(state=TrackerState.SEARCH)
        last_lk_pts = None
        last_grid_shape = None

    with Video(source=args.source, cfg=video_cfg) as src:
        try:
            running = True
            while running:
                restarted = False
                for raw_frame in src:
                    while paused:
                        if last_rendered is not None:
                            active_toast = toast if time.perf_counter() < toast_until else ""
                            fps_med = statistics.median(fps_history) if fps_history else 0.0
                            view = draw_status_bar(
                                last_rendered.copy(), word_results, "PAUSED",
                                fps_ema, fps_med, last_timings,
                                debug_mode=debug_mode, stats=renderer.last_stats,
                                packet=last_packet, tracking=last_tracking,
                                t2_ratio=None if src.is_single_image else tracker.stats.detect_ratio,
                                toast=active_toast, lk_points=last_lk_pts, grid_shape=last_grid_shape,
                            )
                            cv.imshow(window_name, view)

                        pkey = cv.waitKey(30) & 0xFF
                        if pkey in keys.quit_keys or window_closed(window_name):
                            return
                        elif pkey == keys.pause:
                            paused, prev_time = False, time.perf_counter()
                        elif pkey == keys.restart:
                            paused = False
                            src.restart()
                            _reset_pipeline()
                            toast, toast_until = "Restarted", time.perf_counter() + UI_CFG.toast_duration_sec
                            restarted = True
                            break
                        elif pkey == keys.snapshot and last_rendered is not None:
                            toast, toast_until = src.save_snapshot(last_rendered), time.perf_counter() + UI_CFG.toast_duration_sec
                        elif pkey == keys.debug:
                            debug_mode = not debug_mode

                    if restarted:
                        break

                    timings = StageTimings()

                    # T1: Preprocessing
                    t0 = time.perf_counter()
                    packet = preprocessor.process(raw_frame)
                    timings.t1_ms = (time.perf_counter() - t0) * 1000.0

                    if src.is_single_image:
                        t0 = time.perf_counter()
                        grid = detector.detect(packet)
                        timings.t2_ms = (time.perf_counter() - t0) * 1000.0

                        t0 = time.perf_counter()
                        letter_grid = None
                        if grid.found:
                            out = analyze(grid, words, tolerant=True, matcher=matcher)
                            if out is not None:
                                letter_grid, word_results = out
                            else:
                                word_results = [WordResult(w, False) for w in words]
                        else:
                            word_results = [WordResult(w, False) for w in words]
                        timings.t3_ms = (time.perf_counter() - t0) * 1000.0

                        tracking = TrackingResult(
                            state=TrackerState.TRACK if grid.found else TrackerState.SEARCH,
                            corners_original=grid.corners_original if grid.found else None,
                            H_warped_to_original=grid.H_warped_to_original if grid.found else None,
                            H_original_to_warped=grid.H_original_to_warped if grid.found else None,
                            letters=letter_grid,
                        )
                        grid_shape = (grid.rows, grid.cols) if grid.found else None
                        lk_pts = None
                    else:
                        t0 = time.perf_counter()
                        grid = detector.detect(packet) if tracker.needs_detection() else None
                        timings.t2_ms = (time.perf_counter() - t0) * 1000.0

                        t0 = time.perf_counter()
                        letter_grid = None
                        if tracker.needs_reading(packet):
                            rg = tracker.reading_grid(packet)
                            if rg is not None:
                                out = analyze(rg, words, tolerant=True, matcher=matcher)
                                letter_grid = out[0] if out is not None else None
                        timings.t3_ms = (time.perf_counter() - t0) * 1000.0

                        t0 = time.perf_counter()
                        tracking = tracker.update(packet, grid, letter_grid)
                        timings.t4_ms = (time.perf_counter() - t0) * 1000.0

                        if tracking.state in (TrackerState.LOST, TrackerState.SEARCH):
                            word_results = [WordResult(w, False) for w in words]
                            grid_shape = None
                        else:
                            if tracking.grid_changed and tracking.letters is not None:
                                t0 = time.perf_counter()
                                word_results = search_stabilized_grid(tracking.letters, words)
                                timings.t3_ms += (time.perf_counter() - t0) * 1000.0
                            grid_shape = (grid.rows, grid.cols) if (grid is not None and grid.found) else last_grid_shape

                        lk_pts = _get_lk_points_full(tracker) if debug_mode else None

                    # T5: Cached AR overlay projection (ROI-only)
                    t0 = time.perf_counter()
                    rendered = renderer.render(
                        packet.full_bgr, tracking, word_results, grid_shape=grid_shape, in_place=False
                    )
                    disp_tracking, disp_lk = tracking, lk_pts
                    if mirror_display:
                        rendered = cv.flip(rendered, 1)
                        disp_tracking, disp_lk = _mirror_tracking_for_display(tracking, lk_pts, rendered.shape[1])
                    timings.t5_ms = (time.perf_counter() - t0) * 1000.0

                    now = time.perf_counter()
                    dt = now - prev_time
                    prev_time = now
                    if dt > 0:
                        inst_fps = 1.0 / dt
                        fps_ema = inst_fps if fps_ema == 0.0 else (0.9 * fps_ema + 0.1 * inst_fps)
                        fps_history.append(inst_fps)
                    fps_med = statistics.median(fps_history) if fps_history else 0.0

                    last_rendered = rendered
                    last_packet = packet
                    last_tracking = disp_tracking
                    last_lk_pts = disp_lk
                    last_grid_shape = grid_shape
                    last_timings = timings

                    active_toast = toast if time.perf_counter() < toast_until else ""
                    t0 = time.perf_counter()
                    view = draw_status_bar(
                        rendered.copy(), word_results, disp_tracking.state,
                        fps_ema, fps_med, timings,
                        debug_mode=debug_mode, stats=renderer.last_stats,
                        packet=packet, tracking=disp_tracking,
                        t2_ratio=None if src.is_single_image else tracker.stats.detect_ratio,
                        toast=active_toast, lk_points=disp_lk, grid_shape=grid_shape,
                    )
                    timings.t5_ms += (time.perf_counter() - t0) * 1000.0
                    cv.imshow(window_name, view)

                    key = cv.waitKey(1) & 0xFF
                    if key in keys.quit_keys or window_closed(window_name):
                        return
                    elif key == keys.pause:
                        paused = True
                    elif key == keys.restart:
                        src.restart()
                        _reset_pipeline()
                        toast, toast_until = "Restarted", time.perf_counter() + UI_CFG.toast_duration_sec
                        restarted = True
                        break
                    elif key == keys.snapshot:
                        toast, toast_until = src.save_snapshot(rendered), time.perf_counter() + UI_CFG.toast_duration_sec
                    elif key == keys.debug:
                        debug_mode = not debug_mode

                if restarted:
                    prev_time = time.perf_counter()
                    continue

                if not video_cfg.hold_on_end or last_rendered is None:
                    break

                end_label = "IMAGE" if src.is_single_image else "END"
                while True:
                    active_toast = toast if time.perf_counter() < toast_until else ""
                    fps_med = statistics.median(fps_history) if fps_history else 0.0
                    view = draw_status_bar(
                        last_rendered.copy(), word_results, end_label,
                        fps_ema, fps_med, last_timings,
                        debug_mode=debug_mode, stats=renderer.last_stats,
                        packet=last_packet, tracking=last_tracking,
                        t2_ratio=None if src.is_single_image else tracker.stats.detect_ratio,
                        toast=active_toast, lk_points=last_lk_pts, grid_shape=last_grid_shape,
                    )
                    cv.imshow(window_name, view)

                    ekey = cv.waitKey(30) & 0xFF
                    if ekey in keys.quit_keys or window_closed(window_name):
                        return
                    elif ekey == keys.restart:
                        src.restart()
                        _reset_pipeline()
                        prev_time = time.perf_counter()
                        toast, toast_until = "Restarted", time.perf_counter() + UI_CFG.toast_duration_sec
                        break
                    elif ekey == keys.snapshot and last_rendered is not None:
                        toast, toast_until = src.save_snapshot(last_rendered), time.perf_counter() + UI_CFG.toast_duration_sec
                    elif ekey == keys.debug:
                        debug_mode = not debug_mode
        finally:
            cv.destroyAllWindows()


if __name__ == "__main__":
    main()