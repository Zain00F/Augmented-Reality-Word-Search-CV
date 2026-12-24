# python tests/t4/evaluate_t4.py --image example_1.png --words data/words.txt [--camera-sim] [--out path.json]
from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import replace
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from common.config import PREPROCESS_CFG, TRACKING_CFG         
from common.models import TrackerState as S                    
from main import search_stabilized_grid                         
from t1.preprocess import Preprocessor                          
from t2.grid_detector import GridDetector                       
from t3_recognition.letter_reader import analyze                
from t3_recognition.template_matcher import GLYPH_SIZE, TemplateMatcher  
from t3_recognition.word_search_engine import load_words        
from t4.tracker import Tracker                                  

W, H_FRAME, FOCAL = 1280, 720, 1100.0
VARIANTS = 3


def summarize_words(results) -> Dict[str, Tuple[bool, Optional[tuple]]]:
    out = {}
    for r in results:
        word = str(r.word).upper()
        found = bool(r.found)
        path = tuple((int(a), int(b)) for a, b in r.path) if (found and r.path) else None
        out[word] = (found, path)
    return out


class Scene:
    """Projects the sheet image with a pinhole camera into a 1280x720 frame."""

    def __init__(self, image_path: str, pre: Preprocessor, det: GridDetector) -> None:
        self.src = cv2.imread(image_path, cv2.IMREAD_COLOR)
        if self.src is None:
            sys.exit(f"Cannot read image: {image_path}")
        self.h, self.w = self.src.shape[:2]
        self._pyr: Dict[int, np.ndarray] = {}
        yy = np.linspace(118, 98, H_FRAME, dtype=np.float32)[:, None]
        self.bg = np.repeat(np.repeat(yy[:, :, None], W, axis=1), 3, axis=2) * np.float32([1.0, 1.02, 1.04])
        self._calibrate(pre, det)

    def _similarity_H(self, scale: float) -> np.ndarray:
        return np.array([
            [scale, 0, W / 2 - scale * self.w / 2],
            [0, scale, H_FRAME / 2 - scale * self.h / 2],
            [0, 0, 1],
        ], np.float64)

    def pose_H(self, cell_px: float, pitch: float = 0.0, roll: float = 0.0) -> np.ndarray:
        d = FOCAL * self.cell_src / cell_px
        p, r = np.deg2rad([pitch, roll])
        rx = np.array([[1, 0, 0], [0, math.cos(p), -math.sin(p)], [0, math.sin(p), math.cos(p)]])
        rz = np.array([[math.cos(r), -math.sin(r), 0], [math.sin(r), math.cos(r), 0], [0, 0, 1]])
        R = rz @ rx
        K = np.array([[FOCAL, 0, W / 2], [0, FOCAL, H_FRAME / 2], [0, 0, 1]])
        M = K @ np.column_stack([R[:, 0], R[:, 1], [0.0, 0.0, d]])
        cx, cy = self.grid_src.mean(axis=0)
        return M @ np.array([[1, 0, -cx], [0, 1, -cy], [0, 0, 1]], np.float64)

    def cell_px(self, H: np.ndarray) -> float:
        c = cv2.perspectiveTransform(self.grid_src.reshape(-1, 1, 2), H).reshape(4, 2)
        wd = (np.linalg.norm(c[1] - c[0]) + np.linalg.norm(c[2] - c[3])) / 2 / self.cols
        ht = (np.linalg.norm(c[3] - c[0]) + np.linalg.norm(c[2] - c[1])) / 2 / self.rows
        return float(min(wd, ht))

    def screen_height_pct(self, cell_px: float) -> float:
        return round((cell_px * self.rows / H_FRAME) * 100.0, 1)

    def _level(self, k: int) -> np.ndarray:
        if k not in self._pyr:
            self._pyr[k] = cv2.resize(self.src, None, fx=0.5 ** k, fy=0.5 ** k, interpolation=cv2.INTER_AREA)
        return self._pyr[k]

    def render(self, H: np.ndarray, camera: bool, rng: np.random.Generator) -> np.ndarray:
        c = self.grid_src.mean(axis=0) if hasattr(self, "grid_src") else np.float64([self.w / 2, self.h / 2])
        at = lambda x, y: cv2.perspectiveTransform(np.float64([[[x, y]]]), H)[0, 0]
        s = min(np.linalg.norm(at(c[0] + 1, c[1]) - at(*c)), np.linalg.norm(at(c[0], c[1] + 1) - at(*c)))
        k = max(0, int(math.floor(-math.log2(max(float(s), 1e-3)))))
        src, Hk = self._level(k), H @ np.diag([2.0 ** k, 2.0 ** k, 1.0])
        paper = cv2.warpPerspective(src, Hk, (W, H_FRAME), flags=cv2.INTER_LINEAR)
        mask = cv2.warpPerspective(np.full(src.shape[:2], 255, np.uint8), Hk, (W, H_FRAME)) > 127
        frame = np.where(mask[..., None], paper, self.bg).astype(np.float32)
        if camera:
            frame = cv2.GaussianBlur(frame, (0, 0), 0.9) + rng.normal(0.0, 3.0, frame.shape).astype(np.float32)
        return np.clip(frame, 0, 255).astype(np.uint8)

    def _calibrate(self, pre: Preprocessor, det: GridDetector) -> None:
        rng = np.random.default_rng(0)
        for fit in (0.80, 0.60, 1.00, 0.45):
            H0 = self._similarity_H(min(W * fit / self.w, H_FRAME * fit / self.h))
            grid = det.detect(pre.process(self.render(H0, False, rng)))
            if getattr(grid, "found", False):
                c = np.asarray(grid.corners_original, np.float32).reshape(-1, 1, 2)
                self.grid_src = cv2.perspectiveTransform(c, np.linalg.inv(H0)).reshape(4, 2)
                self.rows, self.cols = int(grid.rows), int(grid.cols)
                wd = np.linalg.norm(self.grid_src[1] - self.grid_src[0])
                ht = np.linalg.norm(self.grid_src[3] - self.grid_src[0])
                self.cell_src = float((wd / self.cols + ht / self.rows) / 2)
                return
        sys.exit("Calibration failed: T2 did not find the grid.")


class Pipeline:
    def __init__(self, words: List[str], matcher: TemplateMatcher) -> None:
        self.words, self.matcher = words, matcher
        self.pre = Preprocessor(PREPROCESS_CFG)
        self.det = GridDetector()
        self.tracker = Tracker(replace(TRACKING_CFG, detect_during_lock=False))
        self.results: Optional[dict] = None
        self.t2_found = False

    def step(self, frame: np.ndarray):
        packet = self.pre.process(frame)
        grid = self.det.detect(packet) if self.tracker.needs_detection() else None
        if grid is not None and getattr(grid, "found", False):
            self.t2_found = True
        letters = None
        if self.tracker.needs_reading(packet):
            rg = self.tracker.reading_grid(packet)
            out = analyze(rg, self.words, tolerant=True, matcher=self.matcher) if rg is not None else None
            letters = out[0] if out else None
        res = self.tracker.update(packet, grid, letters)
        if res.grid_changed and res.letters is not None:
            self.results = summarize_words(search_stabilized_grid(res.letters, self.words))
        return res


def score(results: Optional[dict], truth: List[str], fake: List[str], ref_paths: dict) -> Tuple[int, int]:
    correct = fp = 0
    results = results or {}
    for w in truth:
        found, path = results.get(w, (False, None))
        if not found:
            continue
        ref = ref_paths.get(w)
        if ref is None or path is None or path == ref or path[::-1] == ref:
            correct += 1
        else:
            fp += 1
    fp += sum(1 for w in fake if results.get(w, (False, None))[0])
    return correct, fp


def run_static(scene: Scene, H: np.ndarray, words: List[str], truth: List[str], fake: List[str],
               ref_paths: dict, matcher: TemplateMatcher, camera: bool, rng: np.random.Generator, max_frames: int):
    frames = [scene.render(H, camera, rng) for _ in range(VARIANTS)]
    pipe = Pipeline(words, matcher)
    reached_track = False
    for i in range(max_frames):
        if pipe.step(frames[i % VARIANTS]).state is S.TRACK:
            reached_track = True
            break
    ok_words, fp = score(pipe.results, truth, fake, ref_paths)
    passed = reached_track and ok_words == len(truth) and fp == 0
    return scene.cell_px(H), pipe.t2_found, ok_words, fp, passed


def run_continuous(scene: Scene, H_fn, steps: int, value_fn, words: List[str],
                   matcher: TemplateMatcher, camera: bool, rng: np.random.Generator, max_frames: int):
    pipe = Pipeline(words, matcher)
    f0 = scene.render(H_fn(0), camera, rng)
    for _ in range(max_frames):
        if pipe.step(f0).state is S.TRACK:
            break
    else:
        return None, "failed to lock"
    last_ok = value_fn(0)
    for i in range(1, steps + 1):
        res = pipe.step(scene.render(H_fn(i), camera, rng))
        if res.state is not S.TRACK:
            return last_ok, f"LOST ({res.message})"
        last_ok = value_fn(i)
    return last_ok, "never lost"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", default="example_1.png")
    ap.add_argument("--words", default="data/words.txt")
    ap.add_argument("--fake", nargs="*", default=["ROBOT"])
    ap.add_argument("--camera-sim", action="store_true")
    ap.add_argument("--max-frames", type=int, default=120)
    ap.add_argument("--out", default=None, help="Output JSON path (default: logs/t4_evaluation_*.json)")
    args = ap.parse_args()

    rng = np.random.default_rng(0)
    words = load_words(Path(args.words))
    fake = [w.upper() for w in args.fake]
    truth = [w.upper() for w in words if w.upper() not in fake]
    n = len(truth)

    matcher = TemplateMatcher()
    matcher.match_batch(np.zeros((1, GLYPH_SIZE, GLYPH_SIZE), dtype=np.float32))
    scene = Scene(args.image, Preprocessor(PREPROCESS_CFG), GridDetector())

    # Reference reading on frontal view
    ref_pipe = Pipeline(words, matcher)
    ref_frame = scene.render(scene.pose_H(45.0), False, rng)
    for _ in range(args.max_frames):
        if ref_pipe.step(ref_frame).state is S.TRACK:
            break
    ref_paths = {w: p for w, (f, p) in (ref_pipe.results or {}).items() if f}
    if set(ref_paths) != set(truth):
        sys.exit(f"Reference reading failed: got {sorted(ref_paths)}, expected {sorted(truth)}")

    mode = "camera_sim=True" if args.camera_sim else "camera_sim=False"
    print(f"# T4 Evaluation ({mode})\n")

    # 1. Smallest readable cell size
    print("## 1. Min Cell Size (Reading)\n")
    print("| cell (px) | screen % | T2 | words | result |\n|---|---|---|---|---|")
    min_cell = None
    min_cell_rows = []
    for s in [50, 40, 35, 30, 27, 24, 21, 18, 16, 14, 12, 10]:
        cell, t2_ok, ok_w, fp, passed = run_static(
            scene, scene.pose_H(s), words, truth, fake, ref_paths, matcher, args.camera_sim, rng, args.max_frames
        )
        pct = scene.screen_height_pct(cell)
        print(f"| {cell:.1f} | {pct:.1f}% | {'yes' if t2_ok else 'no'} | {ok_w}/{n} (FP={fp}) | {'PASS' if passed else 'FAIL'} |")
        min_cell_rows.append({
            "cell_px": round(cell, 1),
            "screen_height_pct": pct,
            "t2_found": t2_ok,
            "words_ok": ok_w,
            "words_total": n,
            "false_positives": fp,
            "result": "PASS" if passed else "FAIL",
        })
        if passed:
            min_cell = cell

    # 2. Largest readable tilt angle
    print("\n## 2. Max Tilt Angle (Reading, frontal cell = 40 px)\n")
    print("| tilt (deg) | cell (px) | screen % | T2 | words | result |\n|---|---|---|---|---|---|")
    max_tilt = 0
    tilt_rows = []
    for a in range(0, 71, 5):
        cell, t2_ok, ok_w, fp, passed = run_static(
            scene, scene.pose_H(40.0, pitch=float(a)), words, truth, fake, ref_paths,
            matcher, args.camera_sim, rng, args.max_frames
        )
        pct = scene.screen_height_pct(cell)
        print(f"| {a} | {cell:.1f} | {pct:.1f}% | {'yes' if t2_ok else 'no'} | {ok_w}/{n} (FP={fp}) | {'PASS' if passed else 'FAIL'} |")
        tilt_rows.append({
            "tilt_deg": a,
            "cell_px": round(cell, 1),
            "screen_height_pct": pct,
            "t2_found": t2_ok,
            "words_ok": ok_w,
            "words_total": n,
            "false_positives": fp,
            "result": "PASS" if passed else "FAIL",
        })
        if passed:
            max_tilt = a

    # 3. Continuous tracking (zoom-out, tilt, 180 deg rotation)
    zoom_val, zoom_end = run_continuous(
        scene, lambda i: scene.pose_H(45.0 * (0.995 ** i)), 600,
        lambda i: scene.cell_px(scene.pose_H(45.0 * (0.995 ** i))),
        words, matcher, args.camera_sim, rng, args.max_frames,
    )
    tilt_val, tilt_end = run_continuous(
        scene, lambda i: scene.pose_H(40.0, pitch=float(i)), 75,
        lambda i: float(i), words, matcher, args.camera_sim, rng, args.max_frames,
    )
    roll_val, roll_end = run_continuous(
        scene, lambda i: scene.pose_H(40.0, roll=1.5 * i), 120,
        lambda i: 1.5 * i, words, matcher, args.camera_sim, rng, args.max_frames,
    )

    min_cell_pct = scene.screen_height_pct(min_cell) if min_cell is not None else None
    zoom_pct = scene.screen_height_pct(zoom_val) if zoom_val is not None else None

    print("\n## Summary\n")
    print(f"- Min readable cell size (8/8, 0 FP): **{min_cell:.1f} px ({min_cell_pct:.1f}% of screen height)**")
    print(f"- Max readable tilt angle (8/8, 0 FP): **{max_tilt} deg**")
    print(f"- Continuous tracking zoom-out: down to **{zoom_val:.1f} px ({zoom_pct:.1f}% of screen height)** ({zoom_end})")
    print(f"- Continuous tracking tilt: up to **{tilt_val:.0f} deg** ({tilt_end})")
    print(f"- Continuous tracking rotation: up to **{roll_val:.0f} deg** ({roll_end})")

    # Save JSON file for deliverables
    suffix = "camera_sim" if args.camera_sim else "clean"
    out_path = Path(args.out) if args.out else (ROOT / "results" / "t4" / f"t4_evaluation_{suffix}.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "image": args.image,
        "camera_sim": args.camera_sim,
        "frame_size": [W, H_FRAME],
        "grid_shape": [scene.rows, scene.cols],
        "summary": {
            "min_readable_cell_px": round(min_cell, 1) if min_cell is not None else None,
            "min_readable_screen_height_pct": min_cell_pct,
            "max_readable_tilt_deg": max_tilt,
            "tracking_zoom_out_min_cell_px": round(zoom_val, 1) if zoom_val is not None else None,
            "tracking_zoom_out_screen_height_pct": zoom_pct,
            "tracking_zoom_out_end": zoom_end,
            "tracking_max_tilt_deg": round(tilt_val, 1) if tilt_val is not None else None,
            "tracking_tilt_end": tilt_end,
            "tracking_max_rotation_deg": round(roll_val, 1) if roll_val is not None else None,
            "tracking_rotation_end": roll_end,
        },
        "min_cell_size_trials": min_cell_rows,
        "max_tilt_angle_trials": tilt_rows,
    }
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved results to: {out_path}")


if __name__ == "__main__":
    main()