import argparse
import os
# Set before NumPy import; respect explicitly configured environment.
for _var in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ.setdefault(_var, "1")
from collections import deque
from dataclasses import replace
from pathlib import Path
import statistics
import time
import cv2 as cv
import numpy as np
from common.cycle_logger import CycleLogger
from common.read_scheduler import ReadScheduler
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
    parser.add_argument("--log-file", default=None, help="Path for cycle log file (default: logs/cycle_<ts>.log)")
    parser.add_argument("--no-log", action="store_true", help="Disable per-cycle file logging")
    parser.add_argument("--verbose-log", action="store_true", help="Include raw OCR grids on each read")
    parser.add_argument("--sync-t3", action="store_true", help="Run T3 synchronously (diagnostic mode)")
    parser.add_argument("--read-interval", type=float, default=0.15, help="Minimum camera OCR submission interval in seconds")
    parser.add_argument("--cv-threads", type=int, default=2, help="OpenCV worker thread count")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    if args.read_interval < 0 or args.cv_threads < 1:
        raise ValueError("read interval must be nonnegative and cv threads positive")
    cv.setNumThreads(args.cv_threads)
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
    tracker = Tracker(replace(TRACKING_CFG, detect_during_lock=False))
    renderer = AROverlayRenderer(AR_CFG)

    cv.namedWindow(window_name, cv.WINDOW_NORMAL)

    fps_history: deque[float] = deque(maxlen=UI_CFG.fps_window_size)
    fps_ema = 0.0
    inst_fps = 0.0
    prev_time = time.perf_counter()
    paused = False
    debug_mode = bool(args.debug)
    toast, toast_until = "", 0.0

    word_results: list[WordResult] = [WordResult(w, False) for w in words]
    last_sheet_letters: np.ndarray | None = None
    last_rendered: np.ndarray | None = None
    last_view: np.ndarray | None = None
    last_packet: FramePacket | None = None
    last_tracking = TrackingResult(state=TrackerState.SEARCH)
    last_lk_pts: np.ndarray | None = None
    last_grid_shape: tuple[int, int] | None = None
    last_timings = StageTimings()

    def _reset_pipeline() -> None:
        nonlocal word_results, last_tracking, last_lk_pts, last_grid_shape, fps_ema
        fps_history.clear()
        fps_ema = 0.0
        reader.invalidate()
        tracker.reset()
        renderer.reset()
        word_results = [WordResult(w, False) for w in words]
        last_tracking = TrackingResult(state=TrackerState.SEARCH)
        last_lk_pts = None
        last_grid_shape = None
        nonlocal last_sheet_letters

    with CycleLogger(log_path=args.log_file, enabled=not args.no_log, verbose=args.verbose_log) as logger, Video(source=args.source, cfg=video_cfg) as src, ReadScheduler(
        lambda rg: analyze(rg, words, tolerant=True, matcher=matcher, search_results=False),
        asynchronous=src.is_live_camera and not args.sync_t3,
        interval=args.read_interval if src.is_live_camera else 0.0,
        frame_interval=1 if src.is_live_camera else 3,
    ) as reader:
        logger.log_header_info(str(args.source), words, mirror_display, debug_mode)
        logger.log_event(f"opencv={cv.__version__} numpy={np.__version__} cv_threads={cv.getNumThreads()} async_t3={reader.pool is not None} interval={reader.interval} frame_interval={reader.frame_interval}")
        try:
            running = True
            while running:
                restarted = False
                for raw_frame in src:
                    held_key = None
                    was_paused = paused
                    while paused:
                        if last_rendered is not None:
                            active_toast = toast if time.perf_counter() < toast_until else ""
                            fps_med = statistics.median(fps_history) if fps_history else 0.0
                            view_key = (debug_mode, active_toast)
                            if view_key != held_key:
                                held_key = view_key
                                view = draw_status_bar(
                                    last_rendered.copy(), word_results, "PAUSED",
                                    fps_ema, fps_med, last_timings,
                                    debug_mode=debug_mode, stats=renderer.last_stats,
                                    packet=last_packet, tracking=last_tracking,
                                    t2_ratio=None if src.is_single_image else tracker.stats.detect_ratio,
                                    toast=active_toast, lk_points=last_lk_pts, grid_shape=last_grid_shape,
                                )
                                last_view = view
                                cv.imshow(window_name, view)

                        pkey = cv.waitKey(30) & 0xFF
                        if pkey in keys.quit_keys or window_closed(window_name):
                            return
                        elif pkey == keys.pause:
                            paused, prev_time = False, time.perf_counter()
                            logger.log_event("resume")
                        elif pkey == keys.restart:
                            paused = False
                            src.restart()
                            _reset_pipeline()
                            toast, toast_until = "Restarted", time.perf_counter() + UI_CFG.toast_duration_sec
                            restarted = True
                            break
                        elif pkey == keys.snapshot and last_view is not None:
                            toast, toast_until = src.save_snapshot(last_view), time.perf_counter() + UI_CFG.toast_duration_sec
                        elif pkey == keys.debug:
                            debug_mode = not debug_mode

                    if restarted:
                        break
                    if was_paused and src.is_live_camera:
                        # The iterator fetched this frame before the pause; do not recognize it.
                        continue

                    timings = StageTimings()
                    words_updated = False

                    # T1: Preprocessing
                    t0 = time.perf_counter()
                    detect_due = src.is_single_image or tracker.needs_detection()
                    packet = preprocessor.process(raw_frame, need_detection=detect_due or debug_mode)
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
                        grid = detector.detect(packet) if detect_due else None
                        timings.t2_ms = (time.perf_counter() - t0) * 1000.0

                        t0 = time.perf_counter()
                        reader.begin_frame()
                        tracking = tracker.update(packet, grid, read_callback=lambda: reader.step(
                            packet.frame_id, lambda: tracker.reading_grid(packet, map_cells=False)))
                        timings.t3_ms = reader.main_ms
                        timings.t4_ms = max(0.0, (time.perf_counter() - t0) * 1000.0 - reader.main_ms)
                        letter_grid = reader.completed_grid
                        timings.t3_worker_ms = reader.completed_ms
                        timings.t3_status = reader.status
                        if not tracking.is_stable or not tracking.is_sharp or tracking.state in (TrackerState.SEARCH, TrackerState.LOST):
                            reader.invalidate()

                        for ev in tracker.events:
                            if "swap" in ev or "reanchor" in ev:
                                logger.log_event(ev)
                        if tracking.paper_swapped:
                            toast = "Paper Swapped!"
                            toast_until = time.perf_counter() + 2.0
                            logger.log_event("PAPER_SWAPPED -> resetting words")

                        words_updated = False
                        if tracking.state in (TrackerState.LOST, TrackerState.SEARCH):
                            word_results = [WordResult(w, False) for w in words]
                            grid_shape = None
                        else:
                            if tracking.letters is None:
                                word_results = [WordResult(w, False) for w in words]
                            elif tracking.grid_changed:
                                # كشف التبديل الحقيقي حتى لو مرّ عبر LOST -> SEARCH
                                cur_letters = np.asarray(tracking.letters.letters, dtype="<U1")
                                if last_sheet_letters is not None:
                                    diffs = [
                                        float((np.rot90(cur_letters, r) != last_sheet_letters).mean())
                                        for r in range(4)
                                        if np.rot90(cur_letters, r).shape == last_sheet_letters.shape
                                    ]
                                    diff = min(diffs) if diffs else 1.0
                                    if diff >= TRACKING_CFG.swap_cell_diff_ratio:
                                        toast = "Paper Swapped!"
                                        toast_until = time.perf_counter() + 2.0
                                        logger.log_event(f"PAPER_SWAPPED (diff={diff:.0%}) -> new sheet")
                                        word_results = [WordResult(w, False) for w in words]
                                last_sheet_letters = cur_letters.copy()

                                t0 = time.perf_counter()
                                new_results = search_stabilized_grid(tracking.letters, words)
                                timings.t3_ms += (time.perf_counter() - t0) * 1000.0

                                # دمج الكلمات كلمة بكلمة على نفس الورقة
                                old_map = {r.word: r for r in word_results}
                                merged: list[WordResult] = []
                                for nr in new_results:
                                    old_r = old_map.get(nr.word)
                                    if nr.found and (old_r is None or not old_r.found or old_r.uncertain):
                                        merged.append(nr)
                                    elif old_r is not None and old_r.found:
                                        merged.append(old_r)
                                    else:
                                        merged.append(nr)
                                if merged != word_results:
                                    word_results = merged
                                    words_updated = True
                            grid_shape = tracker.grid_shape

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
                    timings.frame_interval_ms = dt * 1000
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

                    active_toast = toast if time.perf_counter() < toast_until else ""
                    t0 = time.perf_counter()
                    view = draw_status_bar(
                        rendered.copy(), word_results, disp_tracking.state,
                        fps_ema, fps_med, last_timings if fps_history and len(fps_history) > 1 else timings,
                        debug_mode=debug_mode, stats=renderer.last_stats,
                        packet=packet, tracking=disp_tracking,
                        t2_ratio=None if src.is_single_image else tracker.stats.detect_ratio,
                        toast=active_toast, lk_points=disp_lk, grid_shape=grid_shape,
                    )
                    last_view = view
                    timings.t5_ms += (time.perf_counter() - t0) * 1000.0
                    last_timings = timings

                    logger.log_cycle(
                        state=disp_tracking.state,
                        timings=timings,
                        fps_inst=inst_fps,
                        fps_med=fps_med,
                        packet=packet,
                        tracking=tracking,
                        stats=renderer.last_stats,
                        word_results=word_results,
                        grid_shape=grid_shape,
                        raw_t3_grid=letter_grid,
                        t2_ran=grid is not None,
                        worker_ms=reader.completed_ms if not src.is_single_image else None,
                        worker_state=reader.status if not src.is_single_image else "image",
                        grid_changed=(src.is_single_image and letter_grid is not None) or words_updated,
                    )
                    cv.imshow(window_name, view)

                    key = cv.waitKey(1) & 0xFF
                    if key in keys.quit_keys or window_closed(window_name):
                        return
                    elif key == keys.pause:
                        paused = True
                        reader.invalidate()
                        logger.log_event("pause")
                    elif key == keys.restart:
                        src.restart()
                        _reset_pipeline()
                        toast, toast_until = "Restarted", time.perf_counter() + UI_CFG.toast_duration_sec
                        restarted = True
                        break
                    elif key == keys.snapshot:
                        toast, toast_until = src.save_snapshot(view), time.perf_counter() + UI_CFG.toast_duration_sec
                    elif key == keys.debug:
                        debug_mode = not debug_mode

                if restarted:
                    prev_time = time.perf_counter()
                    continue

                if not video_cfg.hold_on_end or last_rendered is None:
                    break

                end_label = "IMAGE" if src.is_single_image else "END"
                held_key = None
                while True:
                    active_toast = toast if time.perf_counter() < toast_until else ""
                    fps_med = statistics.median(fps_history) if fps_history else 0.0
                    view_key = (debug_mode, active_toast)
                    if held_key != view_key:
                        held_key = view_key
                        view = draw_status_bar(
                            last_rendered.copy(), word_results, end_label,
                            fps_ema, fps_med, last_timings,
                            debug_mode=debug_mode, stats=renderer.last_stats,
                            packet=last_packet, tracking=last_tracking,
                            t2_ratio=None if src.is_single_image else tracker.stats.detect_ratio,
                            toast=active_toast, lk_points=last_lk_pts, grid_shape=last_grid_shape,
                        )
                        last_view = view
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
                    elif ekey == keys.snapshot and last_view is not None:
                        toast, toast_until = src.save_snapshot(last_view), time.perf_counter() + UI_CFG.toast_duration_sec
                    elif ekey == keys.debug:
                        debug_mode = not debug_mode
        finally:
            cv.destroyAllWindows()


if __name__ == "__main__":
    main()