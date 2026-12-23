"""Unit tests for T3 (letter recognition and word search).

Run from the project root, no extra packages needed::

    python -m unittest tests.t3.test_t3 -v

They use synthetic grids (tests/t3/synthetic_data.py) and do not need T1 or T2.
"""

from __future__ import annotations

import ast
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest

import cv2
import numpy as np

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from t3_recognition import (  # noqa: E402
    analyze, find_word_exact, find_words, generate_templates, load_words,
    map_cell_to_original, template_feature_table,
)
from t3_recognition import letter_reader  # noqa: E402
from t3_recognition import template_matcher  # noqa: E402
from t3_recognition.letter_reader import choose_orientation  # noqa: E402
from common.models import GridResult, LetterCandidate, LetterGrid, WordResult  # noqa: E402
from tests.t3.synthetic_data import (  # noqa: E402
    HELD_OUT_FONTS, IN_TEMPLATE_FONTS, _truth_after_rotation, make_synthetic_grid,
)

PLANTED = ("PYTHON", "RADAR", "CAMERA", "LEVEL", "VISION")
ABSENT = ("ZEBRA", "WALRUS")
WORDS = list(PLANTED) + list(ABSENT)


def _check_words(test: unittest.TestCase, synth, results) -> None:
    """Every present word is found on one of its true paths; absent ones are not."""
    by_word = {r.word: r for r in results}
    for word, occurrences in synth.present.items():
        res = by_word[word]
        test.assertTrue(res.found, f"{word} was not found")
        test.assertFalse(res.uncertain, f"{word} should be an exact hit")
        test.assertTrue(any(set(res.path) == set(o) for o in occurrences),
                        f"{word}: path {res.path} is not one of {occurrences}")
    for word in synth.absent:
        test.assertFalse(by_word[word].found, f"{word} is absent but was reported found")


class ContractTests(unittest.TestCase):
    def test_not_found_returns_none(self):
        self.assertIsNone(analyze(GridResult(found=False), WORDS))

    def test_output_types_and_candidates(self):
        synth = make_synthetic_grid(rows=8, cols=8, plant_words=PLANTED[:3], seed=1)
        letter_grid, results = analyze(synth.grid_result, WORDS)
        self.assertIsInstance(letter_grid, LetterGrid)
        self.assertTrue(all(isinstance(r, WordResult) for r in results))
        self.assertEqual(len(results), len(WORDS))
        self.assertEqual([r.word for r in results], WORDS)
        for r in range(synth.rows):
            for c in range(synth.cols):
                top = letter_grid.candidates[r][c]
                self.assertEqual(len(top), 3)
                scores = [cand.confidence for cand in top]
                self.assertEqual(scores, sorted(scores, reverse=True))
                self.assertEqual(len({cand.letter for cand in top}), 3)
                self.assertEqual(top[0].letter, letter_grid.letters[r][c])
                self.assertAlmostEqual(top[0].confidence, letter_grid.confidence[r][c])
                self.assertTrue(0.0 <= scores[-1] <= scores[0] <= 1.0)

    def test_word_result_fields_are_consistent(self):
        synth = make_synthetic_grid(rows=9, cols=9, rotation_k=1, seed=2)
        _, results = analyze(synth.grid_result, WORDS)
        for res in results:
            if not res.found:
                self.assertEqual(res.path, [])
                continue
            self.assertEqual(res.start_cell, res.path[0])
            dr, dc = res.direction
            self.assertIn((dr, dc), [(a, b) for a in (-1, 0, 1) for b in (-1, 0, 1) if (a, b) != (0, 0)])
            for i, (r, c) in enumerate(res.path):
                self.assertEqual((r, c), (res.path[0][0] + i * dr, res.path[0][1] + i * dc))

    def test_secondary_features_switch_runs(self):
        synth = make_synthetic_grid(rows=8, cols=8, seed=3)
        for flag in (True, False):
            letter_grid, _ = analyze(synth.grid_result, WORDS, use_secondary_features=flag)
            self.assertEqual(letter_grid.letters, synth.truth_letters)

    def test_t3_does_not_import_other_stages(self):
        forbidden = ("t1", "t2", "t4", "t5", "t1_video", "t2_grid", "t4_tracking", "t5_ar")
        for path in (_ROOT / "t3_recognition").glob("*.py"):
            tree = ast.parse(path.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                names = []
                if isinstance(node, ast.Import):
                    names = [a.name for a in node.names]
                elif isinstance(node, ast.ImportFrom) and node.module:
                    names = [node.module]
                for name in names:
                    self.assertNotIn(name.split(".")[0], forbidden, f"{path.name} imports {name}")


class OrientationTests(unittest.TestCase):
    def test_all_rotations_square_and_rectangular(self):
        for rows, cols in ((10, 10), (8, 12), (12, 9)):
            for k in range(4):
                with self.subTest(rows=rows, cols=cols, rotation=k):
                    synth = make_synthetic_grid(rows=rows, cols=cols, rotation_k=k, seed=10 + k)
                    self.assertEqual((synth.grid_result.rows, synth.grid_result.cols),
                                     (synth.rows, synth.cols))
                    letter_grid, results = analyze(synth.grid_result, WORDS)
                    self.assertEqual(letter_grid.orientation, synth.expected_orientation)
                    self.assertEqual(letter_grid.letters, synth.truth_letters)
                    _check_words(self, synth, results)

    def test_map_cell_to_original_matches_pixel_geometry(self):
        """Independent check: pixel arithmetic vs the index trick in the reader."""
        rows_up, cols_up, px = 5, 7, 40
        for rotation in range(4):
            expected_k = (-rotation) % 4
            to_t2 = _truth_after_rotation(rows_up, cols_up, px, rotation)
            t2_rows, t2_cols = (rows_up, cols_up) if rotation % 2 == 0 else (cols_up, rows_up)
            for (r, c), t2_cell in to_t2.items():
                self.assertEqual(map_cell_to_original(r, c, t2_rows, t2_cols, expected_k), t2_cell)

    def test_map_cell_to_original_is_a_bijection(self):
        for rows, cols in ((4, 6), (6, 4), (5, 5)):
            for k in range(4):
                up_rows, up_cols = (rows, cols) if k % 2 == 0 else (cols, rows)
                seen = {map_cell_to_original(r, c, rows, cols, k)
                        for r in range(up_rows) for c in range(up_cols)}
                self.assertEqual(seen, {(r, c) for r in range(rows) for c in range(cols)})

    def test_symmetric_letters_still_give_correct_cells_at_180(self):
        """H N O S X Z I look the same upside down, so only the words can decide."""
        filler = "HNOSXZI"
        for k in (0, 2):
            synth = make_synthetic_grid(rows=9, cols=9, plant_words=("NOSH", "ZOOS"),
                                        absent_words=("XIZNS",), rotation_k=k, seed=20 + k, filler=filler)
            _, results = analyze(synth.grid_result, ["NOSH", "ZOOS", "XIZNS"])
            _check_words(self, synth, results)

    def test_path_centres_are_collinear_for_t5(self):
        """T5 draws straight lines through the cell centres, so the path must be straight."""
        synth = make_synthetic_grid(rows=10, cols=10, rotation_k=3, seed=5)
        centres = {(c.row, c.col): c.center for c in synth.grid_result.cells}
        _, results = analyze(synth.grid_result, WORDS)
        for res in results:
            if res.found and len(res.path) > 2:
                pts = np.array([centres[p] for p in res.path])
                steps = np.diff(pts, axis=0)
                self.assertTrue(np.allclose(steps, steps[0], atol=1e-6))

    def test_choose_orientation_rules(self):
        self.assertEqual(choose_orientation([0, 2, 0, 0], [0, 9, 0, 0], [.9, .5, .9, .9]), 1)
        self.assertEqual(choose_orientation([1, 1, 0, 0], [5, 8, 0, 0], [.5, .5, .9, .9]), 1)
        self.assertEqual(choose_orientation([1, 1, 0, 0], [5, 5, 0, 0], [.5, .7, .9, .9]), 1)
        self.assertEqual(choose_orientation([1, 1, 1, 1], [5, 5, 5, 5], [.5, .5, .5, .5]), 0)
        # No exact hit anywhere: tolerant counts decide, then confidence.
        self.assertEqual(choose_orientation([0] * 4, [0] * 4, [.9, .5, .5, .5], [0, 0, 2, 0]), 2)
        self.assertEqual(choose_orientation([0] * 4, [0] * 4, [.2, .9, .5, .5]), 1)
        with self.assertRaises(ValueError):
            choose_orientation([0, 0], [0, 0], [0, 0])


class RobustnessTests(unittest.TestCase):
    def test_in_template_and_held_out_fonts_clean(self):
        for name, font in {**IN_TEMPLATE_FONTS, **HELD_OUT_FONTS}.items():
            with self.subTest(font=name):
                synth = make_synthetic_grid(rows=10, cols=10, font=font, rotation_k=1, seed=30)
                letter_grid, results = analyze(synth.grid_result, WORDS)
                correct = sum(letter_grid.letters[r][c] == synth.truth_letters[r][c]
                              for r in range(synth.rows) for c in range(synth.cols))
                self.assertGreaterEqual(correct / 100.0, 0.99)
                _check_words(self, synth, results)

    def test_noise_light_and_contrast_keep_words(self):
        cases = {"noise": {"noise_sigma": 25.0}, "light": {"illumination": 0.5},
                 "contrast": {"contrast": 0.4}, "mild_blur": {"gauss_blur": 0.8}}
        for name, deg in cases.items():
            with self.subTest(condition=name):
                synth = make_synthetic_grid(rows=10, cols=10, rotation_k=2, seed=40, degradation=deg)
                _, results = analyze(synth.grid_result, WORDS)
                _check_words(self, synth, results)

    def test_absent_words_are_never_found_under_noise(self):
        """False positives are the costly error: an announced word that is not there."""
        degradations = [{"noise_sigma": 35.0}, {"salt_pepper": 0.05}, {"gauss_blur": 1.5},
                        {"motion_blur": 7, "motion_angle": 30.0}, {"contrast": 0.4, "noise_sigma": 20.0}]
        for seed, deg in enumerate(degradations * 2):
            synth = make_synthetic_grid(rows=12, cols=12, rotation_k=seed % 4, seed=50 + seed,
                                        degradation=deg)
            _, results = analyze(synth.grid_result, WORDS)
            for res in results:
                if res.word in synth.absent:
                    self.assertFalse(res.found, f"false positive {res.word} under {deg}")

    def test_occluded_cells_read_as_unknown(self):
        covered = [(2, 2), (2, 3), (6, 1)]
        synth = make_synthetic_grid(rows=10, cols=10, rotation_k=1, seed=60,
                                    occluded_upright_cells=covered)
        letter_grid, results = analyze(synth.grid_result, WORDS)
        self.assertEqual(len(synth.occluded_cells), 3)
        for r, c in synth.occluded_cells:
            self.assertEqual(letter_grid.letters[r][c], "?")
            self.assertEqual(letter_grid.confidence[r][c], 0.0)
            self.assertEqual(letter_grid.candidates[r][c], [])
        # Words that avoid the hand are still found on a true path.
        by_word = {r.word: r for r in results}
        hidden = set(synth.occluded_cells)
        for word, occurrences in synth.present.items():
            if any(not (set(o) & hidden) for o in occurrences):
                self.assertTrue(by_word[word].found, word)

    def test_large_letters_are_not_mistaken_for_the_frame(self):
        """Regression: letters filling >75% of the cell used to be dropped (all '?')."""
        for height in (0.64,):
            with self.subTest(letter_height=height):
                synth = make_synthetic_grid(rows=10, cols=10, letter_height=height, rotation_k=1, seed=33)
                letter_grid, results = analyze(synth.grid_result, WORDS)
                unknown = sum(ch == "?" for row in letter_grid.letters for ch in row)
                self.assertEqual(unknown, 0)
                self.assertEqual(letter_grid.letters, synth.truth_letters)
                _check_words(self, synth, results)

    def test_16x16_grid_with_ten_words_is_fast(self):
        synth = make_synthetic_grid(rows=16, cols=16, plant_words=PLANTED + ("KNIGHT", "QUIZ", "JUMBO"),
                                    rotation_k=1, seed=70)
        analyze(synth.grid_result, WORDS)   # first call builds the template bank
        import time
        start = time.perf_counter()
        letter_grid, results = analyze(synth.grid_result, WORDS + ["KNIGHT", "QUIZ", "JUMBO"])
        elapsed = time.perf_counter() - start
        self.assertLess(elapsed, 1.0)       # goal is ~0.5 s; 1 s keeps the test from flaking
        _check_words(self, synth, results)


class EngineTests(unittest.TestCase):
    MATRIX = [list(row) for row in (
        "RADARQ",
        "XEMTCK",
        "CAMELB",
        "NOPQRS",
    )]

    def test_palindrome_is_one_occurrence(self):
        paths = find_word_exact(self.MATRIX, "RADAR")
        self.assertEqual(len(paths), 1)
        self.assertEqual(paths[0], [(0, 0), (0, 1), (0, 2), (0, 3), (0, 4)])

    def test_reverse_and_diagonal_directions(self):
        matrix = [list("ABCD"), list("EFGH"), list("IJKL"), list("MNOP")]
        self.assertEqual(find_word_exact(matrix, "DCBA")[0], [(0, 3), (0, 2), (0, 1), (0, 0)])
        self.assertEqual(find_word_exact(matrix, "AFKP")[0], [(0, 0), (1, 1), (2, 2), (3, 3)])
        self.assertEqual(find_word_exact(matrix, "PKFA")[0], [(3, 3), (2, 2), (1, 1), (0, 0)])
        self.assertEqual(find_word_exact(matrix, "MJGD")[0], [(3, 0), (2, 1), (1, 2), (0, 3)])
        self.assertEqual(find_word_exact(matrix, "DHLP")[0], [(0, 3), (1, 3), (2, 3), (3, 3)])
        self.assertEqual(find_word_exact(matrix, "ABCDE"), [])

    def test_crossing_words_share_a_cell(self):
        # CAMEL runs across row 2; MAT is not there but CAME / "AMP" cross at (2,2).
        results = find_words(self.MATRIX, ["CAMEL", "EMA", "ZZZ"], tolerant=False)
        self.assertTrue(results[0].found and results[1].found)
        self.assertFalse(results[2].found)
        self.assertIn((2, 2), results[0].path)
        self.assertIn((2, 2), results[1].path)
        self.assertNotEqual(results[0].path, results[1].path)

    def test_repeated_word_all_occurrences(self):
        matrix = [list("CATX"), list("XXXX"), list("CATX"), list("XXXX")]
        self.assertEqual(len(find_word_exact(matrix, "CAT")), 2)
        first = find_words(matrix, ["CAT"], tolerant=False)
        self.assertEqual(len(first), 1)
        many = find_words(matrix, ["CAT"], tolerant=False, all_occurrences=True)
        self.assertEqual(len(many), 2)
        self.assertNotEqual(set(many[0].path), set(many[1].path))

    def test_load_words(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "words.txt"
            path.write_text("python\n\n  Radar \nPYTHON\nab1\nice cream\nlevel\n", encoding="utf-8")
            self.assertEqual(load_words(path), ["PYTHON", "RADAR", "LEVEL"])

    # ---- tolerant search -------------------------------------------------

    @staticmethod
    def _cell(letter, conf, others=()):
        return [LetterCandidate(letter, conf)] + [LetterCandidate(l, s) for l, s in others]

    def _noisy_row(self, wrong_conf, alternatives):
        """CAMXRA where X (instead of E) has the given confidence and alternatives."""
        letters = [list("CAMXRA")]
        confidence = [[0.95, 0.95, 0.95, wrong_conf, 0.95, 0.95]]
        candidates = [[self._cell(ch, 0.95, [("Z", 0.3), ("Y", 0.2)]) for ch in "CAMXRA"]]
        candidates[0][3] = self._cell("X", wrong_conf, alternatives)
        return letters, confidence, candidates

    def test_tolerant_finds_word_through_one_unsure_cell(self):
        letters, confidence, candidates = self._noisy_row(0.30, [("E", 0.28), ("F", 0.10)])
        exact = find_words(letters, ["CAMERA"], tolerant=False)[0]
        self.assertFalse(exact.found)
        res = find_words(letters, ["CAMERA"], candidates=candidates, confidence=confidence)[0]
        self.assertTrue(res.found and res.uncertain)
        self.assertEqual(res.path, [(0, i) for i in range(6)])

    def test_tolerant_refuses_to_edit_a_confident_cell(self):
        letters, confidence, candidates = self._noisy_row(0.90, [("E", 0.28), ("F", 0.10)])
        res = find_words(letters, ["CAMERA"], candidates=candidates, confidence=confidence)[0]
        self.assertFalse(res.found)

    def test_tolerant_needs_the_letter_among_the_candidates(self):
        letters, confidence, candidates = self._noisy_row(0.30, [("F", 0.28), ("G", 0.10)])
        res = find_words(letters, ["CAMERA"], candidates=candidates, confidence=confidence)[0]
        self.assertFalse(res.found)

    def test_near_tie_lets_a_confident_but_undecided_cell_be_repaired(self):
        """Real case: G read as O at 0.71 while G scored 0.65. Confidence is high, but it is a near tie."""
        near = [[self._cell("O", 0.71, [("Q", 0.66), ("G", 0.65)])] + [self._cell(ch, 0.95) for ch in "NSOU"]]
        letters = [list("ONSOU")]
        res = find_words(letters, ["GNSOU"], candidates=near, confidence=[[0.71, 0.95, 0.95, 0.95, 0.95]])[0]
        self.assertTrue(res.found and res.uncertain)
        self.assertEqual(res.path, [(0, i) for i in range(5)])

    def test_near_tie_does_not_repair_a_cell_that_is_clearly_another_letter(self):
        letters = [list("ONSOU")]
        far = [[self._cell("O", 0.90, [("Q", 0.60), ("G", 0.40)])] + [self._cell(ch, 0.95) for ch in "NSOU"]]
        res = find_words(letters, ["GNSOU"], candidates=far, confidence=[[0.90, 0.95, 0.95, 0.95, 0.95]])[0]
        self.assertFalse(res.found)

    def test_near_tie_uses_candidates_beyond_the_top_three(self):
        """The reader keeps 5 candidates for the search, but the output still has 3."""
        synth = make_synthetic_grid(rows=8, cols=8, seed=3)
        letter_grid, _ = analyze(synth.grid_result, WORDS)
        self.assertTrue(all(len(cell) == 3 for row in letter_grid.candidates for cell in row))
        letters = [list("ONSOU")]
        five = [[self._cell("O", 0.70, [("Q", 0.66), ("D", 0.65), ("C", 0.64), ("G", 0.63)])]
                + [self._cell(ch, 0.95) for ch in "NSOU"]]
        res = find_words(letters, ["GNSOU"], candidates=five, confidence=[[0.70, 0.95, 0.95, 0.95, 0.95]])[0]
        self.assertTrue(res.found and res.uncertain)

    # ---- tolerance by word length (numbers copied from real warped grids) ------------

    def test_words_under_four_letters_are_matched_exactly_only(self):
        """About 5% of random absent 3-letter words slipped in with one free letter."""
        letters = [list("ABX")]
        cands = [[self._cell("A", .95), self._cell("B", .95), self._cell("X", .30, [("C", .29)])]]
        res = find_words(letters, ["ABC"], candidates=cands, confidence=[[.95, .95, .30]])[0]
        self.assertFalse(res.found)
        self.assertTrue(find_words(letters, ["ABX"], candidates=cands, confidence=[[.95, .95, .30]])[0].found)

    def test_long_words_use_a_wider_near_tie_margin(self):
        """Mono font: M read as N at 0.78 while M scored 0.64 (gap 0.14), as in MHSNY."""
        letters = [list("NHSNY")]
        conf = [[.78, .80, .80, .80, .80]]
        cands = [[self._cell("N", .78, [("H", .78), ("M", .64)])] + [self._cell(ch, .80) for ch in "HSNY"]]
        res = find_words(letters, ["MHSNY"], candidates=cands, confidence=conf)[0]
        self.assertTrue(res.found and res.uncertain)
        # The same gap is not enough for a 4-letter word (margin 0.12).
        res4 = find_words([list("NHSN")], ["MHSN"], candidates=[cands[0][:4]], confidence=[conf[0][:4]])[0]
        self.assertFalse(res4.found)

    def test_a_five_letter_word_may_repair_two_cells(self):
        """Arial: both Q of QOENQ read as O (0.74 / 0.79) with Q at 0.73."""
        letters = [list("OOENO")]
        conf = [[.74, .84, .85, .81, .79]]
        cands = [[self._cell("O", .74, [("Q", .73)]), self._cell("O", .84), self._cell("E", .85),
                  self._cell("N", .81), self._cell("O", .79, [("Q", .73)])]]
        res = find_words(letters, ["QOENQ"], candidates=cands, confidence=conf)[0]
        self.assertTrue(res.found and res.uncertain)
        self.assertEqual(res.path, [(0, i) for i in range(5)])

    def test_a_four_letter_word_may_repair_only_one_cell(self):
        letters = [list("OOEN")]
        cands = [[self._cell("O", .74, [("Q", .73)]), self._cell("O", .80, [("Q", .76)]),
                  self._cell("E", .9), self._cell("N", .9)]]
        res = find_words(letters, ["QQEN"], candidates=cands, confidence=[[.74, .80, .9, .9]])[0]
        self.assertFalse(res.found)

    def test_tolerant_substitution_budget(self):
        # 3 unsure cells for a 6-letter word: budget is min(2, 6 // 3) = 2.
        letters = [list("CXMXRX")]
        confidence = [[0.95, 0.3, 0.95, 0.3, 0.95, 0.3]]
        alt = {1: "A", 3: "E", 5: "A"}
        candidates = [[self._cell(letters[0][i], confidence[0][i], [(alt[i], 0.25)] if i in alt else [])
                       for i in range(6)]]
        res = find_words(letters, ["CAMERA"], candidates=candidates, confidence=confidence)[0]
        self.assertFalse(res.found)
        # Short words get a smaller budget: 2 letters allow no substitution at all.
        res = find_words([list("AX")], ["AB"], candidates=[[self._cell("A", .95),
                         self._cell("X", .3, [("B", .25)])]], confidence=[[.95, .3]])[0]
        self.assertFalse(res.found)

    def test_unreadable_cell_is_a_wildcard_costing_one_substitution(self):
        letters = [list("CAM?RA")]
        confidence = [[0.95, 0.95, 0.95, 0.0, 0.95, 0.95]]
        candidates = [[self._cell(ch, 0.95) for ch in "CAM"] + [[]] + [self._cell(ch, 0.95) for ch in "RA"]]
        res = find_words(letters, ["CAMERA"], candidates=candidates, confidence=confidence)[0]
        self.assertTrue(res.found and res.uncertain)

    def test_tolerant_never_invents_words_when_everything_is_confident(self):
        rng = np.random.default_rng(0)
        for _ in range(20):
            matrix = [[chr(65 + int(rng.integers(26))) for _ in range(10)] for _ in range(10)]
            confidence = [[0.95] * 10 for _ in range(10)]
            candidates = [[self._cell(ch, 0.95, [("A", 0.4), ("B", 0.3)]) for ch in row] for row in matrix]
            res = find_words(matrix, ["ZEBRA", "WALRUS", "GIRAFFE"], candidates=candidates,
                             confidence=confidence)
            if not any(find_word_exact(matrix, r.word) for r in res):
                self.assertFalse(any(r.found for r in res))

    def test_tolerant_hit_from_real_synthetic_misread(self):
        """End to end: corrupt one cell's confidence so the exact search cannot rely on it."""
        synth = make_synthetic_grid(rows=10, cols=10, plant_words=("CAMERA",), absent_words=("ZEBRA",),
                                    seed=80)
        letter_grid, _ = analyze(synth.grid_result, ["CAMERA"])
        path = synth.present["CAMERA"][0]
        r, c = path[3]
        right = letter_grid.letters[r][c]
        wrong = "X" if right != "X" else "Y"
        letter_grid.letters[r][c] = wrong
        letter_grid.confidence[r][c] = 0.2
        letter_grid.candidates[r][c] = [LetterCandidate(wrong, 0.2), LetterCandidate(right, 0.18),
                                        LetterCandidate("Q", 0.1)]
        res = find_words(letter_grid.letters, ["CAMERA"], candidates=letter_grid.candidates,
                         confidence=letter_grid.confidence)[0]
        self.assertTrue(res.found and res.uncertain)
        self.assertEqual(set(res.path), set(path))


class AdapterAndTemplateTests(unittest.TestCase):
    def _synth(self):
        return make_synthetic_grid(rows=8, cols=10, rotation_k=1, seed=90)

    def test_adapter_accepts_flat_nested_and_bounds_warped(self):
        synth = self._synth()
        base = analyze(synth.grid_result, WORDS)[0].letters
        grid = synth.grid_result
        flat_warped = [SimpleNamespace(row=c.row, col=c.col, bounds_warped=c.bounds) for c in grid.cells]
        nested = [[None] * grid.cols for _ in range(grid.rows)]
        for c in grid.cells:
            nested[c.row][c.col] = SimpleNamespace(bounds_warped=c.bounds)
        for cells in (flat_warped, nested):
            variant = GridResult(found=True, rows=grid.rows, cols=grid.cols, warped_grid=grid.warped_grid,
                                 cells=cells)
            self.assertEqual(analyze(variant, WORDS)[0].letters, base)

    def test_adapter_accepts_every_cell_layout_t2_might_use(self):
        """Flat/nested objects, dicts with or without row/col, bare boxes."""
        base = None
        for style in ("object", "dict", "dict_no_index", "nested", "boxes", "nested_boxes"):
            with self.subTest(cell_style=style):
                synth = make_synthetic_grid(rows=8, cols=10, rotation_k=1, seed=90, cell_style=style)
                letter_grid, results = analyze(synth.grid_result, WORDS)
                base = base or letter_grid.letters
                self.assertEqual(letter_grid.letters, base)
                self.assertEqual(letter_grid.letters, synth.truth_letters)
                _check_words(self, synth, results)

    def test_missing_cells_give_a_clear_error(self):
        grid = self._synth().grid_result
        for cells in (None, []):
            broken = GridResult(found=True, rows=grid.rows, cols=grid.cols,
                                warped_grid=grid.warped_grid, cells=cells)
            with self.assertRaises(ValueError):
                analyze(broken, WORDS)

    def test_works_with_the_team_grid_result_fields(self):
        """T3 must only depend on found/rows/cols/warped_grid/cells of the shared model."""
        grid = self._synth().grid_result
        for name in ("corners_original", "H_original_to_warped", "H_warped_to_original",
                     "neighbors", "rejection_reason"):
            self.assertTrue(hasattr(grid, name), name)
        minimal = GridResult(found=True, rows=grid.rows, cols=grid.cols,
                             warped_grid=grid.warped_grid, cells=grid.cells)
        self.assertEqual(analyze(minimal, WORDS)[0].letters, analyze(grid, WORDS)[0].letters)

    def test_word_result_defaults(self):
        res = WordResult(word="X", found=False)
        self.assertEqual(res.path, [])
        self.assertIsNone(res.start_cell)
        self.assertFalse(res.uncertain)

    def test_adapter_rejects_wrong_cell_count_and_bad_grid(self):
        grid = self._synth().grid_result
        broken = GridResult(found=True, rows=grid.rows, cols=grid.cols, warped_grid=grid.warped_grid,
                            cells=grid.cells[:-1])
        with self.assertRaises(ValueError):
            analyze(broken, WORDS)
        with self.assertRaises(ValueError):
            analyze(GridResult(found=True, rows=3, cols=3, warped_grid=None), WORDS)

    def test_bounds_format_switch_to_xywh(self):
        synth = self._synth()
        grid = synth.grid_result
        base = analyze(grid, WORDS)[0].letters
        xywh = [SimpleNamespace(row=c.row, col=c.col,
                                bounds=(c.bounds[0], c.bounds[1], c.bounds[2] - c.bounds[0], c.bounds[3] - c.bounds[1]))
                for c in grid.cells]
        variant = GridResult(found=True, rows=grid.rows, cols=grid.cols, warped_grid=grid.warped_grid, cells=xywh)
        old = letter_reader.BOUNDS_FORMAT
        letter_reader.BOUNDS_FORMAT = "xywh"
        try:
            self.assertEqual(analyze(variant, WORDS)[0].letters, base)
        finally:
            letter_reader.BOUNDS_FORMAT = old

    def test_gray_and_color_warped_images_agree(self):
        synth = self._synth()
        grid = synth.grid_result
        gray = GridResult(found=True, rows=grid.rows, cols=grid.cols, cells=grid.cells,
                          warped_grid=cv2.cvtColor(grid.warped_grid, cv2.COLOR_BGR2GRAY))
        self.assertEqual(analyze(gray, WORDS)[0].letters, analyze(grid, WORDS)[0].letters)

    def test_templates_cover_alphabet_with_at_least_four_fonts(self):
        self.assertGreaterEqual(len(template_matcher.TEMPLATE_FONTS), 4)
        bank = generate_templates()
        self.assertEqual(sorted(bank), list("ABCDEFGHIJKLMNOPQRSTUVWXYZ"))
        per_letter = len(template_matcher.TEMPLATE_FONTS) * len(template_matcher.TEMPLATE_STROKE_RATIOS)
        for letter, glyphs in bank.items():
            self.assertEqual(len(glyphs), per_letter, letter)

    def test_measured_feature_table(self):
        table = template_feature_table()
        self.assertEqual(table["O"]["holes"], 1.0)
        self.assertEqual(table["B"]["holes"], 2.0)
        self.assertEqual(table["I"]["holes"], 0.0)
        self.assertEqual(table["L"]["holes"], 0.0)
        self.assertGreater(table["I"]["aspect"], table["L"]["aspect"])      # I is the tall thin one
        self.assertGreater(table["D"]["stem"], table["O"]["stem"])          # D has a straight stem
        self.assertGreater(table["Q"]["tail"], table["O"]["tail"])          # Q has the tail

    def test_blank_cell_is_unknown_and_glyph_is_normalized(self):
        self.assertIsNone(letter_reader.extract_glyph(np.full((64, 64, 3), 230, np.uint8)))
        cell = np.full((64, 64), 235, np.uint8)
        cv2.putText(cell, "E", (14, 46), cv2.FONT_HERSHEY_SIMPLEX, 1.4, 20, 3, cv2.LINE_AA)
        glyph = letter_reader.extract_glyph(cell)
        self.assertEqual(glyph.shape, (32, 32))
        self.assertTrue(set(np.unique(glyph)) <= {0.0, 1.0})

    def test_frame_pixels_do_not_become_a_glyph(self):
        cell = np.full((64, 64), 235, np.uint8)
        cv2.rectangle(cell, (0, 0), (63, 63), 20, 4)       # only the grid frame, no letter
        self.assertIsNone(letter_reader.extract_glyph(cell))


def _drifted_grid_with_thick_lines(seed=0, rows=14, cols=11, scale=1.045, line_px=4):
    """What a slightly wrong T2 warp looks like: thick lines, and a scale error that
    pushes letters and lines away from the 48 px boxes (about half a cell at the far edge)."""
    synth = make_synthetic_grid(rows=rows, cols=cols, cell_px=48, rotation_k=0, seed=seed)
    image = synth.grid_result.warped_grid.copy()
    for r in range(1, rows):
        cv2.line(image, (0, r * 48), (cols * 48, r * 48), (45, 45, 45), line_px)
    for c in range(1, cols):
        cv2.line(image, (c * 48, 0), (c * 48, rows * 48), (45, 45, 45), line_px)
    matrix = np.float32([[scale, 0, 0], [0, scale, 0]])
    image = cv2.warpAffine(image, matrix, (cols * 48, rows * 48), borderMode=cv2.BORDER_REPLICATE)
    grid = GridResult(found=True, rows=rows, cols=cols, warped_grid=image, cells=synth.grid_result.cells)
    return synth, grid


class GridCleanupTests(unittest.TestCase):
    def test_lines_are_removed_but_letters_stay(self):
        from t3_recognition.grid_cleanup import remove_grid_lines
        synth, grid = _drifted_grid_with_thick_lines(scale=1.0)
        gray = cv2.cvtColor(grid.warped_grid, cv2.COLOR_BGR2GRAY)
        plain = cv2.cvtColor(synth.grid_result.warped_grid, cv2.COLOR_BGR2GRAY)   # same letters, no lines
        cleaned = remove_grid_lines(gray, 48.0)
        # Lines are painted with paper colour.
        self.assertLess(float(gray[48 - 2:48 + 2, 6:12].mean()), 120.0)
        self.assertGreater(float(cleaned[48 - 2:48 + 2, 6:12].mean()), 200.0)
        # Away from the lines the ink is exactly the letters' ink.
        away = np.ones(plain.shape, bool)
        for k in range(0, 16):
            away[max(0, k * 48 - 6):k * 48 + 7, :] = False
            away[:, max(0, k * 48 - 6):k * 48 + 7] = False
        letters = int(((plain < 110) & away).sum())
        kept = int(((cleaned < 110) & away).sum())
        self.assertGreater(letters, 5000)
        self.assertGreaterEqual(kept, 0.98 * letters)
        self.assertLessEqual(kept, 1.02 * letters)

    def test_grid_without_lines_is_left_untouched(self):
        """Only the printed outer frame (a long line too) may change, never the letters."""
        from t3_recognition.grid_cleanup import remove_grid_lines
        synth = make_synthetic_grid(rows=10, cols=10, cell_px=48, seed=1)
        gray = cv2.cvtColor(synth.grid_result.warped_grid, cv2.COLOR_BGR2GRAY)
        cleaned = remove_grid_lines(gray, 48.0)
        self.assertTrue(np.array_equal(cleaned[8:-8, 8:-8], gray[8:-8, 8:-8]))

    def test_centred_letters_need_no_shift(self):
        from t3_recognition.grid_cleanup import estimate_cell_shifts
        synth = make_synthetic_grid(rows=10, cols=10, cell_px=48, seed=2)
        gray = cv2.cvtColor(synth.grid_result.warped_grid, cv2.COLOR_BGR2GRAY)
        shifts = estimate_cell_shifts(gray, synth.cell_bounds, 10, 10)
        self.assertLessEqual(max(max(abs(dx), abs(dy)) for dx, dy in shifts.values()), 1)

    def test_a_drifting_warp_with_thick_lines_is_still_read(self):
        letters_ok = []
        for seed in range(4):
            synth, grid = _drifted_grid_with_thick_lines(seed=seed)
            letter_grid, results = analyze(grid, WORDS)
            total = synth.rows * synth.cols
            # The last column/row are partly outside the picture after the scale error:
            inner = [(r, c) for r in range(synth.rows - 1) for c in range(synth.cols - 1)]
            ok = sum(letter_grid.letters[r][c] == synth.truth_letters[r][c] for r, c in inner)
            letters_ok.append(ok / len(inner))
            for res in results:
                if res.word in synth.absent:
                    self.assertFalse(res.found)
        self.assertGreaterEqual(min(letters_ok), 0.93, letters_ok)

    def test_without_the_cleanup_the_same_grid_fails(self):
        """Guards the test above: it must be the cleanup that makes the difference."""
        import t3_recognition.letter_reader as module
        synth, grid = _drifted_grid_with_thick_lines(seed=0)
        saved = module.remove_grid_lines, module.estimate_cell_shifts
        module.remove_grid_lines = lambda gray, cell: gray
        module.estimate_cell_shifts = lambda gray, bounds, rows, cols: {key: (0, 0) for key in bounds}
        try:
            letter_grid, _ = analyze(grid, WORDS)
        finally:
            module.remove_grid_lines, module.estimate_cell_shifts = saved
        inner = [(r, c) for r in range(synth.rows - 1) for c in range(synth.cols - 1)]
        ok = sum(letter_grid.letters[r][c] == synth.truth_letters[r][c] for r, c in inner) / len(inner)
        self.assertLess(ok, 0.8)


class ForbiddenToolsTests(unittest.TestCase):
    FORBIDDEN = {"torch", "tensorflow", "keras", "sklearn", "scipy", "onnx", "onnxruntime", "pytesseract",
                 "easyocr", "paddleocr", "keras_ocr", "PIL", "pandas", "matplotlib", "skimage", "joblib"}
    FORBIDDEN_CV2_ATTRS = {"ml", "dnn", "text"}

    def test_no_forbidden_imports_or_cv2_modules(self):
        sources = list((_ROOT / "t3_recognition").glob("*.py"))
        sources += [_ROOT / "tests" / "t3" / "synthetic_data.py", _ROOT / "common" / "config.py",
                    _ROOT / "common" / "models.py"]
        for path in sources:
            tree = ast.parse(path.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        self.assertNotIn(alias.name.split(".")[0], self.FORBIDDEN, f"{path.name}: {alias.name}")
                elif isinstance(node, ast.ImportFrom) and node.module:
                    self.assertNotIn(node.module.split(".")[0], self.FORBIDDEN, f"{path.name}: {node.module}")
                elif isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) \
                        and node.value.id in ("cv2", "cv") and node.attr in self.FORBIDDEN_CV2_ATTRS:
                    self.fail(f"{path.name} uses cv2.{node.attr}")


if __name__ == "__main__":
    unittest.main()




