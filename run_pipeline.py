"""Run T1 -> T2 -> T3 on an image, a folder of images, a video or the webcam.

Examples (from the project root):

    python run_pipeline.py --source imgs/1_solution.png
    python run_pipeline.py --source imgs --save results/pipeline --no-gui
    python run_pipeline.py --source 0                      # webcam, Q or ESC quits

It prints what each stage returned and saves, per frame, the annotated image
and the warped grid (the exact picture T3 reads), which is the first thing to
look at when a word is missed. T4 and T5 do not exist yet; the lines drawn here
come from t3_recognition/debug_overlay.py.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import cv2 as cv
import numpy as np

from common.config import PREPROCESS_CFG, VIDEO_CFG, VIDEOSOURCE_DIR, WORDS_PATH
from t1.preprocess import Preprocessor
from t1.video_capture import Video
from t2.grid_detector import GridDetector
from t3_recognition import T3Recognizer, draw_t3_overlay, load_words


def _upright_text(letter_grid) -> str:
    upright = np.rot90(np.array(letter_grid.letters), letter_grid.orientation)
    return "\n".join(" ".join(row) for row in upright)


def main() -> None:
    parser = argparse.ArgumentParser(description="T1 -> T2 -> T3 on images, video or webcam.")
    parser.add_argument("--source", default=VIDEOSOURCE_DIR[0],
                        help="image, folder, video file, or a camera index such as 0")
    parser.add_argument("--words", default=str(WORDS_PATH), help="text file, one word per line")
    parser.add_argument("--save", default=None, help="folder for annotated images and warped grids")
    parser.add_argument("--no-gui", action="store_true", help="no windows (for a quick headless run)")
    parser.add_argument("--print-letters", action="store_true", help="print the letters T3 read, upright")
    parser.add_argument("--ignore-blur", action="store_true", help="read even blurry frames")
    parser.add_argument("--max-frames", type=int, default=0, help="stop after N frames (0 = all)")
    args = parser.parse_args()

    words = load_words(args.words)
    print(f"{len(words)} words from {args.words}: {', '.join(words)}")
    recognizer = T3Recognizer(words, reread_every=1,
                              min_blur_score=0.0 if args.ignore_blur else None)
    recognizer.warm_up()
    preprocessor = Preprocessor(PREPROCESS_CFG)
    detector = GridDetector()
    save_dir = Path(args.save) if args.save else None
    if save_dir:
        save_dir.mkdir(parents=True, exist_ok=True)

    with Video(source=args.source, cfg=VIDEO_CFG) as src:
        for index, frame in enumerate(src, start=1):
            t0 = time.perf_counter()
            packet = preprocessor.process(frame)
            t1 = time.perf_counter()
            grid = detector.detect(packet)
            t2 = time.perf_counter()
            recognition = recognizer.recognize(packet, grid)
            t3 = time.perf_counter()
            ms = f"T1 {1000 * (t1 - t0):.0f} | T2 {1000 * (t2 - t1):.0f} | T3 {1000 * (t3 - t2):.0f} ms"

            if not grid.found:
                print(f"[{index}] T2: no grid ({grid.rejection_reason}) | blur {packet.blur_score:.0f} | {ms}")
                shown = frame
            elif recognition is None:
                why = "blurry frame" if recognizer.skipped_blurry else "nothing read"
                print(f"[{index}] T2: grid {grid.rows}x{grid.cols} | T3: {why} (blur {packet.blur_score:.0f}) | {ms}")
                shown = frame
            else:
                letter_grid, results = recognition
                found = [r.word for r in results if r.found]
                doubt = [r.word for r in results if r.found and r.uncertain]
                missing = [r.word for r in results if not r.found]
                unreadable = sum(ch == "?" for row in letter_grid.letters for ch in row)
                print(f"[{index}] T2: grid {grid.rows}x{grid.cols} | T3: orientation {letter_grid.orientation}, "
                      f"found {len(found)}/{len(results)}, unreadable cells {unreadable} | {ms}")
                if doubt:
                    print(f"      found with doubt: {', '.join(doubt)}")
                if missing:
                    print(f"      not found: {', '.join(missing)}")
                if args.print_letters:
                    print(_upright_text(letter_grid))
                shown = draw_t3_overlay(frame, grid, results)
                if save_dir:
                    cv.imwrite(str(save_dir / f"frame_{index:04d}_warped.png"), grid.warped_grid)
            if save_dir:
                cv.imwrite(str(save_dir / f"frame_{index:04d}.png"), shown)

            if not args.no_gui:
                cv.imshow("T1 -> T2 -> T3", shown)
                key = cv.waitKey(0 if src.is_single_image else 1) & 0xFF
                if key in (27, ord("q")):
                    break
            if args.max_frames and index >= args.max_frames:
                break
    if not args.no_gui:
        cv.destroyAllWindows()


if __name__ == "__main__":
    main()
