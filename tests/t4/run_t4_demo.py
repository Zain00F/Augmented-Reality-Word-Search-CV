"""
tests/t4/run_t4_demo.py - live T1 + T2 + T4 (+ T3 reading) demo with terminal logging.

Usage (from the repository root):
    python tests/t4/run_t4_demo.py                                   # uses data/words.txt
    python tests/t4/run_t4_demo.py --words path/to/words.txt         # custom word list
    python tests/t4/run_t4_demo.py --source clip.mp4 --no-window

Keys: r = reset, q / ESC = quit.
Terminal: one status line per second, one line per event (state change, anchor,
re-anchor with measured drift, swap suspicion, loss reason, words found) and a
statistical summary on exit (also on Ctrl+C).
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from common.config import TRACKING_CFG, WORDS_PATH                       # noqa: E402
from common.models import LetterGrid, TrackerState as S, WordResult      # noqa: E402
from t1.preprocess import Preprocessor                                   # noqa: E402
from t1.video_capture import Video                                       # noqa: E402
from t2.grid_detector import GridDetector                                # noqa: E402
from t3_recognition.debug_overlay import draw_t3_overlay                 # noqa: E402
from t3_recognition.letter_reader import analyze, map_cell_to_original   # noqa: E402
from t3_recognition.template_matcher import GLYPH_SIZE, TemplateMatcher  # noqa: E402
from t3_recognition.word_search_engine import find_words, load_words     # noqa: E402
from t4.tracker import Tracker                                           # noqa: E402

COLORS = {S.SEARCH: (200, 200, 200), S.LOCK: (0, 255, 255), S.READ: (0, 165, 255),
          S.TRACK: (0, 255, 0), S.LOST: (0, 0, 255)}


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


def summarize_words(results) -> str:
    found = [getattr(r, "word", "?") for r in results if getattr(r, "found", False)]
    return f"{len(found)}/{len(results)} found: {', '.join(found) or '-'}"


def draw(view, res, fps, tracker, word_results, overlay_ok):
    if res.corners_original is not None:
        if word_results and overlay_ok[0]:
            tg = tracker.tracked_grid()
            if tg is not None:
                try:
                    view = draw_t3_overlay(view, tg, word_results)
                except (TypeError, AttributeError) as exc:
                    overlay_ok[0] = False
                    print(f"[demo] draw_t3_overlay disabled ({exc!r})")
        cv2.polylines(view, [res.corners_original.astype(np.int32).reshape(-1, 1, 2)],
                      True, COLORS[res.state], 2)
    cv2.rectangle(view, (0, 0), (view.shape[1], 30), (0, 0, 0), -1)
    cv2.putText(view, f"{res.state.value}  FPS {fps:4.1f}  T2 {100 * tracker.stats.detect_ratio:4.1f}%  "
                      f"pts {res.tracked_points}  err {res.reprojection_error:.2f}px  {res.message}",
                (8, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.55, COLORS[res.state], 1)
    return view


def print_summary(tracker, dts, t_total):
    st, cfg = tracker.stats, TRACKING_CFG
    fps = 1.0 / np.asarray(dts) if dts else np.zeros(1)
    med_fps = float(np.median(fps))
    print("\n" + "=" * 64 + "\nT4 SUMMARY")
    print(f"frames {st.frames}  duration {t_total:.1f}s  FPS median {med_fps:.1f} "
          f"(p5 {np.percentile(fps, 5):.1f})  target >= 15: {'PASS' if med_fps >= 15 else 'FAIL'}")
    print(f"T2 frames {st.t2_frames} = {100 * st.detect_ratio:.1f}%  budget <= 20% (static scene): "
          f"{'PASS' if st.detect_ratio <= 0.20 else 'FAIL'}")
    share = ", ".join(f"{k} {100 * v / max(st.frames, 1):.0f}%" for k, v in st.state_frames.most_common())
    print(f"time in states: {share}")
    print(f"anchors {st.anchors}  re-anchors {st.reanchors}  reads {st.reads}  resets {st.resets}")
    if st.drift_px:
        d = np.asarray(st.drift_px)
        print(f"drift at re-anchor: mean {d.mean():.1f}px  max {d.max():.1f}px  (n={len(d)})")
    print(f"losses {sum(st.losses.values())}: {dict(st.losses) or '-'}  "
          f"swaps {st.swaps}  swap suspects {st.swap_suspects}")
    print(f"config: reanchor every {cfg.reanchor_interval_frames}f / {cfg.reanchor_rotation_deg:.0f}deg, "
          f"cooldown {cfg.reanchor_cooldown_frames}f, max reproj err {cfg.max_reproj_error_px}px")
    print("=" * 64)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="0", help="camera index, video path or image path")
    ap.add_argument("--words", default=str(WORDS_PATH), help="text file, one word per line")
    ap.add_argument("--no-window", action="store_true", help="terminal output only")
    ap.add_argument("--max-frames", type=int, default=0, help="stop after N frames (0 = no limit)")
    args = ap.parse_args()
    source = int(args.source) if args.source.isdigit() else args.source

    words_path = Path(args.words)
    if not words_path.is_file():
        sys.exit(f"words file not found: {words_path}\nPut words.txt at {WORDS_PATH} or pass --words <path>.")
    words = load_words(words_path)
    if not words:
        sys.exit(f"words file is empty or has no valid A-Z words: {words_path}")

    print(f"[demo] warming up T3 template bank ({len(words)} words from {words_path.name})...")
    matcher = TemplateMatcher()
    matcher.match_batch(np.zeros((1, GLYPH_SIZE, GLYPH_SIZE), dtype=np.float32))

    pre, detector, tracker = Preprocessor(), GridDetector(), Tracker()
    dts, word_results, overlay_ok = [], None, [True]
    t_start = t_prev = t_log = time.perf_counter()
    fps = 0.0
    print(f"[demo] source={args.source} words={len(words)}  keys: r=reset q/ESC=quit")
    try:
        with Video(source) as video:
            for item in video:
                frame = item[-1] if isinstance(item, tuple) else item
                packet = pre.process(frame)

                grid = detector.detect(packet) if tracker.needs_detection() else None
                letter_grid = None
                if tracker.needs_reading(packet):
                    rg = tracker.reading_grid(packet)
                    if rg is not None:
                        out = analyze(rg, words, tolerant=True, matcher=matcher)
                        letter_grid = out[0] if out else None
                res = tracker.update(packet, grid, letter_grid)

                for event in tracker.events:
                    print(f"[f{packet.frame_id:5d}] {event}")
                if res.state in (S.LOST, S.SEARCH):
                    word_results = None
                if res.grid_changed and res.letters is not None:
                    word_results = search_stabilized_grid(res.letters, words)
                    print(f"[f{packet.frame_id:5d}] WORDS {summarize_words(word_results)}")

                now = time.perf_counter()
                dts.append(max(now - t_prev, 1e-6))
                fps = 1.0 / dts[-1] if not fps else 0.9 * fps + 0.1 / dts[-1]
                t_prev = now
                if now - t_log >= 1.0:
                    t_log = now
                    st = tracker.stats
                    print(f"[{now - t_start:6.1f}s] {res.state.value:<6} fps={fps:5.1f} pts={res.tracked_points:3d} "
                          f"err={res.reprojection_error:4.2f}px motion={res.paper_motion_px:4.1f}px "
                          f"T2={100 * st.detect_ratio:4.1f}% anchors={st.anchors}+{st.reanchors} "
                          f"lost={sum(st.losses.values())}")

                if not args.no_window:
                    view = draw(packet.full_bgr.copy(), res, fps, tracker, word_results, overlay_ok)
                    cv2.imshow("T4 demo", view)
                    key = cv2.waitKey(1) & 0xFF
                    if key in (ord("q"), 27):
                        break
                    if key == ord("r"):
                        tracker.reset()
                        word_results = None
                        print(f"[f{packet.frame_id:5d}] manual reset")
                if args.max_frames and tracker.stats.frames >= args.max_frames:
                    break
    except KeyboardInterrupt:
        print("\n[demo] interrupted")
    finally:
        cv2.destroyAllWindows()
        print_summary(tracker, dts, time.perf_counter() - t_start)


if __name__ == "__main__":
    main()