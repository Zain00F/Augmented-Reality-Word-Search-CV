from collections import deque
import statistics
import time
import cv2 as cv
import numpy as np
from common.config import PREPROCESS_CFG, UI_CFG, VIDEO_CFG, VIDEOSOURCE_DIR, WORDS_PATH
from common.models import FramePacket, StageTimings
from t1.preprocess import Preprocessor
from t1.video_capture import Video, compose_view, window_closed
from t2.grid_detector import GridDetector
from t3_recognition import T3Recognizer, draw_t3_overlay, load_words



def main() -> None:
    keys = UI_CFG.keys
    window_name = UI_CFG.window_name
    try:
        words = load_words(WORDS_PATH)
    except FileNotFoundError:
        print(f"Words file not found: {WORDS_PATH}\nCreate it with one word per line.")
        return
    recognizer = T3Recognizer(words)
    recognizer.warm_up()                  # builds the letter templates now, not on the first frame
    detector = GridDetector()
    cv.namedWindow(window_name, cv.WINDOW_NORMAL)
    preprocessor = Preprocessor(PREPROCESS_CFG)

    fps_history: deque[float] = deque(maxlen=UI_CFG.fps_window_size)
    fps_ema = 0.0
    prev_time = time.perf_counter()
    paused = False
    debug_mode = False
    toast, toast_until = "", 0.0

    last_raw: np.ndarray | None = None
    last_base: np.ndarray | None = None
    last_packet: FramePacket | None = None
    last_timings = StageTimings()
    last_state = "SEARCH"

    with Video(source=VIDEOSOURCE_DIR[0], cfg=VIDEO_CFG) as src:
        try:
            running = True
            while running:
                restarted = False
                for raw_frame in src:
                    # Handle pause loop
                    while paused:
                        if last_base is not None and last_packet is not None:
                            active_toast = toast if time.perf_counter() < toast_until else ""
                            fps_med = statistics.median(fps_history) if fps_history else 0.0
                            view = compose_view(
                                last_base, last_packet, fps_ema, fps_med,
                                "PAUSED (SPACE: resume | R: restart)", last_timings, debug_mode, active_toast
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
                            toast, toast_until = "Restarted", time.perf_counter() + UI_CFG.toast_duration_sec
                            restarted = True
                            break
                        elif pkey == keys.snapshot and last_raw is not None:
                            toast, toast_until = src.save_snapshot(last_raw), time.perf_counter() + UI_CFG.toast_duration_sec
                        elif pkey == keys.debug:
                            debug_mode = not debug_mode

                    if restarted:
                        break

                    timings = StageTimings()









                    t0 = time.perf_counter()
                    packet = preprocessor.process(raw_frame)
                    timings.t1_ms = (time.perf_counter() - t0) * 1000.0
                    t0 = time.perf_counter()
                    grid = detector.detect(packet)
                    timings.t2_ms = (time.perf_counter() - t0) * 1000.0

                    t0 = time.perf_counter()
                    recognition = recognizer.recognize(packet, grid)
                    timings.t3_ms = (time.perf_counter() - t0) * 1000.0

                    # t0 = time.perf_counter()
                    # tracking = t4_tracker.update(packet, grid, recognition)
                    # timings.t4_ms = (time.perf_counter() - t0) * 1000.0

                    # t0 = time.perf_counter()
                    # rendered = t5_renderer.render(packet, tracking)
                    # timings.t5_ms = (time.perf_counter() - t0) * 1000.0










                    now = time.perf_counter()
                    dt = now - prev_time
                    prev_time = now
                    if dt > 0:
                        inst_fps = 1.0 / dt
                        fps_ema = inst_fps if fps_ema == 0.0 else (0.9 * fps_ema + 0.1 * inst_fps)
                        fps_history.append(inst_fps)
                    fps_med = statistics.median(fps_history) if fps_history else 0.0

                    last_raw = raw_frame
                    if recognition is not None:
                        last_base = draw_t3_overlay(packet.full_bgr, grid, recognition[1])
                        last_state = "READ"
                    else:
                        last_base = packet.full_bgr
                        last_state = "BLURRY" if recognizer.skipped_blurry else "SEARCH"
                    last_packet = packet
                    last_timings = timings

                    active_toast = toast if time.perf_counter() < toast_until else ""
                    view = compose_view(
                        last_base, last_packet, fps_ema, fps_med, last_state, timings, debug_mode, active_toast
                    )
                    cv.imshow(window_name, view)

                    key = cv.waitKey(1) & 0xFF
                    if key in keys.quit_keys or window_closed(window_name):
                        return
                    elif key == keys.pause:
                        paused = True
                    elif key == keys.restart:
                        src.restart()
                        toast, toast_until = "Restarted", time.perf_counter() + UI_CFG.toast_duration_sec
                        restarted = True
                        break
                    elif key == keys.snapshot:
                        toast, toast_until = src.save_snapshot(raw_frame), time.perf_counter() + UI_CFG.toast_duration_sec
                    elif key == keys.debug:
                        debug_mode = not debug_mode

                if restarted:
                    prev_time = time.perf_counter()
                    continue

                # End of stream (single image, folder end, or video EOF): wait for human input
                if not VIDEO_CFG.hold_on_end or last_base is None or last_packet is None:
                    break

                end_label = "IMAGE (R: restart | Q/ESC: quit)" if src.is_single_image else "END (R: restart | Q/ESC: quit)"
                while True:
                    active_toast = toast if time.perf_counter() < toast_until else ""
                    fps_med = statistics.median(fps_history) if fps_history else 0.0
                    view = compose_view(
                        last_base, last_packet, fps_ema, fps_med, end_label, last_timings, debug_mode, active_toast
                    )
                    cv.imshow(window_name, view)

                    ekey = cv.waitKey(30) & 0xFF
                    if ekey in keys.quit_keys or window_closed(window_name):
                        return
                    elif ekey == keys.restart:
                        src.restart()
                        prev_time = time.perf_counter()
                        toast, toast_until = "Restarted", time.perf_counter() + UI_CFG.toast_duration_sec
                        break
                    elif ekey == keys.snapshot and last_raw is not None:
                        toast, toast_until = src.save_snapshot(last_raw), time.perf_counter() + UI_CFG.toast_duration_sec
                    elif ekey == keys.debug:
                        debug_mode = not debug_mode
        finally:
            cv.destroyAllWindows()


if __name__ == "__main__":
    main()
