import time
import cv2 as cv
from t1.video_capture import Video


def main() -> None:

    src = Video(source="0", width=1280, height=720)
    window_name = "VideoSource Stream Test"
    cv.namedWindow(window_name, cv.WINDOW_NORMAL)
    prev_time = time.perf_counter()
    fps = 0.0
    try:
        for frame in src:
            now = time.perf_counter()
            dt = now - prev_time
            prev_time = now
            if dt > 0:
                instant_fps = 1.0 / dt
                fps = instant_fps if fps == 0.0 else (0.9 * fps + 0.1 * instant_fps)
            display = frame.copy()
            cv.putText(
                display,
                f"FPS: {fps:.1f}",
                (20, 36),
                cv.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 0),
                2,
            )
            cv.imshow(window_name, display)

            if (cv.waitKey(1) & 0xFF) == ord("q"):
                break
    finally:
        src.release()
        cv.destroyAllWindows()


if __name__ == "__main__":
    main()