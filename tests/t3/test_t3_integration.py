"""T1 -> T2 -> T3 together, on synthetic photos with perspective (no camera needed).

Run: python -m unittest tests.t3.test_t3_integration -v
Skipped automatically when the t1 / t2 packages are not in the project.
"""

from __future__ import annotations

from pathlib import Path
import sys
import unittest

import cv2
import numpy as np

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

try:
    from common.config import PREPROCESS_CFG
    from t1.preprocess import Preprocessor
    from t2.grid_detector import GridDetector
    HAVE_STAGES = True
except ImportError:                                   # pragma: no cover
    HAVE_STAGES = False

from t3_recognition import T3Recognizer, analyze, draw_t3_overlay  # noqa: E402
from tests.t3.synthetic_data import make_upright_matrix, render_upright  # noqa: E402

PLANTED = ["PYTHON", "RADAR", "CAMERA", "LEVEL", "VISION", "KNIGHT"]
WORDS = PLANTED + ["ZEBRA"]


def make_photo(rows, cols, rot_deg, keystone, seed, grid_lines=True, cell_px=64):
    """A 1280x720 'camera frame': the printed grid on a desk, rotated and tilted."""
    rng = np.random.default_rng(seed)
    matrix = make_upright_matrix(rows, cols, PLANTED, ["ZEBRA"], rng)
    grid = render_upright(matrix, cell_px=cell_px)
    if grid_lines:
        for r in range(1, rows):
            cv2.line(grid, (0, r * cell_px), (cols * cell_px, r * cell_px), (60, 60, 60), 1, cv2.LINE_AA)
        for c in range(1, cols):
            cv2.line(grid, (c * cell_px, 0), (c * cell_px, rows * cell_px), (60, 60, 60), 1, cv2.LINE_AA)
    height, width = 720, 1280
    frame = np.full((height, width, 3), (150, 160, 170), np.uint8)
    gh, gw = grid.shape[:2]
    scale = min(0.78 * height / gh, 0.62 * width / gw)
    src = np.float32([[0, 0], [gw, 0], [gw, gh], [0, gh]])
    half = np.float32([[-gw, -gh], [gw, -gh], [gw, gh], [-gw, gh]]) * scale / 2
    angle = np.deg2rad(rot_deg)
    rot = np.float32([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    dst = half @ rot.T + [width / 2, height / 2]
    dst[:, 0] += np.float32([-keystone, keystone, keystone, -keystone]) * gw * scale * 0.5
    matrix_h = cv2.getPerspectiveTransform(src, dst.astype(np.float32))
    mask = cv2.warpPerspective(np.full(grid.shape[:2], 255, np.uint8), matrix_h, (width, height))
    warped = cv2.warpPerspective(grid, matrix_h, (width, height), flags=cv2.INTER_LINEAR)
    frame[mask > 0] = warped[mask > 0]
    return frame


@unittest.skipUnless(HAVE_STAGES, "t1/t2 not available")
class PipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pre = Preprocessor(PREPROCESS_CFG)
        cls.detector = GridDetector()

    def _run(self, **photo_args):
        frame = make_photo(**photo_args)
        packet = self.pre.process(frame)
        grid = self.detector.detect(packet)
        return frame, packet, grid

    def test_words_found_through_the_real_t1_t2(self):
        cases = [
            dict(rows=10, cols=10, rot_deg=0, keystone=0.0, seed=1),
            dict(rows=10, cols=10, rot_deg=0, keystone=0.0, seed=2, grid_lines=False),
            dict(rows=12, cols=9, rot_deg=0, keystone=0.05, seed=3),
            dict(rows=10, cols=10, rot_deg=90, keystone=0.04, seed=4),
            dict(rows=9, cols=12, rot_deg=180, keystone=0.0, seed=5),
            dict(rows=10, cols=10, rot_deg=-90, keystone=0.05, seed=6, grid_lines=False),
            dict(rows=14, cols=14, rot_deg=5, keystone=0.06, seed=7),
        ]
        for args in cases:
            with self.subTest(**args):
                _, _, grid = self._run(**args)
                self.assertTrue(grid.found, grid.rejection_reason)
                self.assertEqual((grid.rows, grid.cols), (args["rows"], args["cols"]),
                                 "T2 mis-read the grid size")
                letter_grid, results = analyze(grid, WORDS)
                by_word = {r.word: r for r in results}
                for word in PLANTED:
                    self.assertTrue(by_word[word].found, f"{word} not found")
                    self.assertFalse(by_word[word].uncertain, f"{word} only through the tolerant search")
                self.assertFalse(by_word["ZEBRA"].found)

    def test_found_paths_lie_on_the_word_in_the_camera_image(self):
        """The centres T3 points at must be the ones T2 maps back to the camera image."""
        frame, _, grid = self._run(rows=10, cols=10, rot_deg=90, keystone=0.04, seed=4)
        _, results = analyze(grid, WORDS)
        for res in results:
            if not res.found:
                continue
            pts = np.array([grid.cells[r][c].center_original for r, c in res.path])
            steps = np.diff(pts, axis=0)
            self.assertLess(float(np.abs(pts).max()), max(frame.shape) * 1.2)
            # Perspective bends the spacing a little, but never the direction of the line.
            unit = steps / np.linalg.norm(steps, axis=1, keepdims=True)
            self.assertGreater(float((unit @ unit[0]).min()), 0.97)

    def test_overlay_marks_found_words(self):
        frame, _, grid = self._run(rows=10, cols=10, rot_deg=0, keystone=0.0, seed=1)
        _, results = analyze(grid, WORDS)
        out = draw_t3_overlay(frame, grid, results)
        self.assertEqual(out.shape, frame.shape)
        self.assertGreater(int(np.count_nonzero(out != frame)), 5000)
        self.assertTrue(np.array_equal(draw_t3_overlay(frame, type(grid)(found=False), results), frame))

    def test_recognizer_reads_once_then_rereads_and_resets(self):
        _, packet, grid = self._run(rows=10, cols=10, rot_deg=0, keystone=0.0, seed=1)
        recognizer = T3Recognizer(WORDS, reread_every=5, min_blur_score=0.0)
        first = recognizer.recognize(replace_frame(packet, 100), grid)
        self.assertIsNotNone(first)
        self.assertIs(recognizer.recognize(replace_frame(packet, 103), grid), first)        # cached
        self.assertIsNot(recognizer.recognize(replace_frame(packet, 105), grid), first)     # re-read
        lost = type(grid)(found=False, rejection_reason="gone")
        self.assertIsNone(recognizer.recognize(replace_frame(packet, 106), lost))
        self.assertIsNone(recognizer.last)

    def test_recognizer_skips_blurry_frames(self):
        _, packet, grid = self._run(rows=10, cols=10, rot_deg=0, keystone=0.0, seed=1)
        recognizer = T3Recognizer(WORDS, reread_every=1, min_blur_score=1e9)
        self.assertIsNone(recognizer.recognize(packet, grid))
        self.assertTrue(recognizer.skipped_blurry)


class RecognizerPolicyTests(unittest.TestCase):
    """The keep-the-better-reading rule, with a scripted analyze (no images needed)."""

    @staticmethod
    def _result(found_flags):
        from common.models import LetterGrid, WordResult
        words = [WordResult(word=f"W{i}", found=flag) for i, flag in enumerate(found_flags)]
        return LetterGrid(letters=[], confidence=[], candidates=[]), words

    def _recognizer(self, scripted):
        import t3_recognition.recognizer as module
        from common.models import GridResult
        queue = list(scripted)
        original = module.analyze
        module.analyze = lambda *a, **k: queue.pop(0)
        self.addCleanup(setattr, module, "analyze", original)
        grid = GridResult(found=True, rows=10, cols=10)
        return T3Recognizer(["W0", "W1", "W2"], reread_every=1, min_blur_score=0.0), grid

    @staticmethod
    def _packet(frame_id):
        return replace_frame(type("P", (), {"blur_score": 999.0})(), frame_id)

    def test_a_worse_reading_does_not_replace_a_good_one(self):
        good, bad = self._result([True, True, True]), self._result([True, False, False])
        rec, grid = self._recognizer([good, bad, bad, bad])
        self.assertIs(rec.recognize(self._packet(1), grid), good)
        self.assertIs(rec.recognize(self._packet(2), grid), good)       # worse read 1: kept
        self.assertIs(rec.recognize(self._packet(3), grid), good)       # worse read 2: kept
        self.assertIs(rec.recognize(self._packet(4), grid), bad)        # third in a row: sheet changed

    def test_a_better_or_equal_reading_replaces_the_old_one(self):
        first, better = self._result([True, False, False]), self._result([True, True, False])
        rec, grid = self._recognizer([first, better])
        self.assertIs(rec.recognize(self._packet(1), grid), first)
        self.assertIs(rec.recognize(self._packet(2), grid), better)


def replace_frame(packet, frame_id):
    """FramePacket uses slots, so build a light copy with another frame_id."""
    class _Packet:
        pass
    copy = _Packet()
    copy.frame_id = frame_id
    copy.blur_score = packet.blur_score
    return copy


if __name__ == "__main__":
    unittest.main()

