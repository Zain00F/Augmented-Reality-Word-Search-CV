"""
tests/t4/run_tracker_live.py - live check of PaperTracker with the real T1 and T2.

Usage (from the repository root):
    python tests/t4/run_tracker_live.py                 # laptop webcam (source 0)
    python tests/t4/run_tracker_live.py --source clip.mp4
    python tests/t4/run_tracker_live.py --source Examples/sheet.jpg

Loop logic:
    tracker inactive -> run T2 (GridDetector) and try tracker.initialize()
    tracker active   -> skip T2, run tracker.update() only

Keys: r = reset tracker, q / ESC = quit.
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

from t1.video_capture import Video          # noqa: E402
from t1.preprocess import Preprocessor      # noqa: E402
from t2.grid_detector import GridDetector   # noqa: E402
from t4.paper_tracker import PaperTracker   # noqa: E402


# # --- ADAPTER: the only places that depend on the exact T1 API. ---------------
# # If your Video/Preprocessor signatures differ, fix these two helpers only.
# def read_frame(video):
#     """Return the next full-resolution BGR frame, or None when the source ends."""
#     out = video.read()
#     frame = out[1] if isinstance(out, tuple) else out   # accepts (ok, frame) or frame
#     return frame


def make_packet(pre, frame):
    """Run T1 preprocessing and return a FramePacket."""
    return pre.process(frame)
# -----------------------------------------------------------------------------


def draw_overlay(view, tracker, pose, scale, mode, fps, detect_pct, last_reason):
    """Draw the tracked quad, inlier/outlier points and the info bar."""
    if pose is not None and pose.valid:
        quad = pose.corners_original.astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(view, [quad], True, (0, 255, 255), 2)
        for x, y in tracker._cur_pts / scale:            # inliers (debug access to tracker internals)
            cv2.circle(view, (int(x), int(y)), 2, (0, 255, 0), -1)
        if pose.outlier_points_original is not None:
            for x, y in pose.outlier_points_original:    # RANSAC outliers (occlusion candidates)
                cv2.circle(view, (int(x), int(y)), 3, (0, 0, 255), -1)

    tracked = pose.tracked_points if pose is not None else 0
    err = pose.reprojection_error if pose is not None else 0.0
    cv2.rectangle(view, (0, 0), (view.shape[1], 52), (0, 0, 0), -1)
    cv2.putText(view, f"Mode: {mode}   FPS: {fps:4.1f}   T2 frames: {detect_pct:4.1f}%",
                (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
    cv2.putText(view, f"tracked: {tracked}   reproj err: {err:4.2f}px   last loss: {last_reason or '-'}",
                (8, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="0", help="camera index, video path or image path")
    args = ap.parse_args()
    source = int(args.source) if args.source.isdigit() else args.source

    pre, detector, tracker = Preprocessor(), GridDetector(), PaperTracker()
    last_reason, fps, prev_t = "", 0.0, time.perf_counter()
    frames = detect_frames = 0

    with Video(source) as video:
        for frame in video:
            packet = make_packet(pre, frame)
            frames += 1
            pose = None

            if not tracker.is_active:
                mode = "DETECT"
                detect_frames += 1
                grid = detector.detect(packet)
                if not tracker.initialize(packet, grid) and grid is not None and not grid.found:
                    last_reason = grid.rejection_reason or last_reason
            else:
                mode = "TRACK"
                pose = tracker.update(packet)
                if not pose.valid:
                    last_reason = pose.reason

            now = time.perf_counter()
            fps = 0.9 * fps + 0.1 / max(now - prev_t, 1e-6) if fps else 1.0 / max(now - prev_t, 1e-6)
            prev_t = now

            view = packet.full_bgr.copy()
            draw_overlay(view, tracker, pose, packet.scale_factor, mode, fps,
                         100.0 * detect_frames / frames, last_reason)
            cv2.imshow("T4 live", view)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord("r"):
                tracker.reset()
                last_reason = "manual reset"

    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()