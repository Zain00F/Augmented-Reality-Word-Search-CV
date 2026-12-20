import sys
import time
import unittest
from pathlib import Path

import cv2

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from t3_recognition.letter_reader import analyze
from t3_recognition.word_search_engine import find_words
from tests.t3.synthetic_data import make_synthetic_grid


class ExtraT3ExperimentsTests(unittest.TestCase):
    """اختبارات إضافية لتجربة T3 في سيناريوهات عملية وحالات حافة."""

    def test_heavy_lighting_and_blur_on_grid(self):
        """تجربة شبكة مدوّرة تحت إضاءة غير متجانسة + تمويه + ضجيج خفيف."""
        planted = ("VISION", "GRID", "SEARCH", "PATH")
        absent = ("ZEBRA", "QUANTUM", "MATRIX", "ROBOT")

        sg = make_synthetic_grid(
            rows=10,
            cols=10,
            plant_words=planted,
            absent_words=absent,
            rotation_k=1,          # دوران 90 درجة عكس عقارب الساعة
            cell_px=68,
            font=cv2.FONT_HERSHEY_DUPLEX,
            degradation={
                "noise_sigma": 6.0,
                "gauss_blur": 1.2,
                "illumination": 0.35,
                "contrast": 0.85,
            },
            seed=101,
        )

        letter_grid, word_results = analyze(
            sg.grid_result,
            list(planted) + list(absent),
            use_secondary_features=True,
            tolerant=True,
        )

        self.assertIsNotNone(letter_grid)
        self.assertEqual(letter_grid.orientation, sg.expected_orientation)

        # حساب دقة قراءة الحروف مقابل الحقيقة الأرضية (بأبعاد T2 الفعلية بعد الدوران)
        total_cells = sg.rows * sg.cols
        correct_cells = sum(
            1
            for r in range(sg.rows)
            for c in range(sg.cols)
            if letter_grid.letters[r][c] == sg.truth_letters[r][c]
        )
        char_accuracy = correct_cells / total_cells
        print(f"\n[Heavy Lighting + Blur] Char Accuracy: {char_accuracy:.2%}")
        self.assertGreaterEqual(char_accuracy, 0.85)

        results_by_word = {res.word: res for res in word_results}

        # التحقق من العثور على الكلمات المزروعة وتطابق المسار
        for w in sg.present:
            res = results_by_word[w]
            self.assertTrue(res.found, f"Expected planted word '{w}' to be found")
            self.assertIn(res.path, sg.present[w], f"Path mismatch for '{w}'")

        # التحقق من عدم إعلان كلمات غائبة زوراً
        for w in sg.absent:
            self.assertFalse(
                results_by_word[w].found,
                f"Absent word '{w}' should not be found",
            )

    def test_crossing_palindromes_and_all_directions(self):
        """تجربة كلمات متقاطعة، كلمات عكسية وقطرية، وPalindrome."""
        grid_letters = [
            ["R", "A", "D", "A", "R", "X"],
            ["O", "T", "T", "E", "P", "X"],
            ["S", "T", "A", "R", "S", "T"],
            ["E", "M", "A", "G", "A", "S"],
            ["L", "E", "V", "E", "L", "O"],
            ["K", "A", "Y", "A", "K", "T"],
        ]
        # RADAR: أفقي صف 0 (0,0)..(0,4) [Palindrome]
        # ROSE: عمودي عمود 0 من (0,0) إلى (3,0) [متقاطع مع RADAR عند R]
        # STAR: أفقي صف 2 من (2,0) إلى (2,3) [متقاطع مع ROSE عند S]
        # LEVEL: أفقي صف 4 من (4,0) إلى (4,4) [Palindrome]
        # KAYAK: أفقي صف 5 من (5,0) إلى (5,4) [Palindrome]
        # TAG: قطري نزولاً يميناً من (1,1) إلى (3,3) -> T(1,1), A(2,2), G(3,3)
        # PET: عكسي من اليمين لليسار في صف 1 أعمدة 4..2 -> P(1,4), E(1,3), T(1,2)
        # (تم تصحيح الشبكة: في النسخة السابقة لم تكن TAG ولا PET موجودتين فيها فعلاً)
        words = ["RADAR", "LEVEL", "KAYAK", "ROSE", "STAR", "TAG", "PET", "NOTHERE"]

        found_results = find_words(grid_letters, words, tolerant=False, all_occurrences=False)
        by_word = {r.word: r for r in found_results}

        for w in ["RADAR", "LEVEL", "KAYAK", "ROSE", "STAR", "TAG", "PET"]:
            self.assertTrue(by_word[w].found, f"'{w}' should be found")
            self.assertFalse(by_word[w].uncertain)

        self.assertEqual(by_word["TAG"].path, [(1, 1), (2, 2), (3, 3)])
        self.assertEqual(by_word["PET"].path, [(1, 4), (1, 3), (1, 2)])

        # التأكد من أن RADAR تُرجع مساراً واحداً فقط وليس تكراراً عكسياً
        radar_all = find_words(grid_letters, ["RADAR"], tolerant=False, all_occurrences=True)
        self.assertEqual(len(radar_all), 1)
        self.assertEqual(radar_all[0].path, [(0, 0), (0, 1), (0, 2), (0, 3), (0, 4)])

        self.assertFalse(by_word["NOTHERE"].found)

    def test_tolerant_vs_strict_mode_with_occluded_cell(self):
        """مقارنة البحث الصارم (tolerant=False) بالبحث المتسامح (tolerant=True) عند حجب خلية."""
        planted = ("PYTHON", "LAPTOP")
        absent = ("NONEXISTENTWORD", "RANDOMXYZ")

        sg = make_synthetic_grid(
            rows=8,
            cols=8,
            plant_words=planted,
            absent_words=absent,
            rotation_k=0,
            cell_px=72,
            font=cv2.FONT_HERSHEY_SIMPLEX,
            occluded_upright_cells=((1, 2),),
            seed=202,
        )

        _, strict_res = analyze(sg.grid_result, list(planted) + list(absent), tolerant=False)
        _, tolerant_res = analyze(sg.grid_result, list(planted) + list(absent), tolerant=True)

        strict_map = {r.word: r for r in strict_res}
        tolerant_map = {r.word: r for r in tolerant_res}

        # الكلمات الغائبة يجب أن تبقى غير موجودة في كلا الوضعين
        for w in sg.absent:
            self.assertFalse(strict_map[w].found)
            self.assertFalse(tolerant_map[w].found)

        # في الوضع المتسامح لا يجب أن يقل عدد الكلمات المكتشفة عن الوضع الصارم
        strict_found_count = sum(1 for r in strict_res if r.found)
        tolerant_found_count = sum(1 for r in tolerant_res if r.found)
        print(
            f"\n[Strict vs Tolerant] Strict found: {strict_found_count}, "
            f"Tolerant found: {tolerant_found_count}"
        )
        self.assertGreaterEqual(tolerant_found_count, strict_found_count)

    def test_benchmark_large_grid_latency(self):
        """قياس زمن التنفيذ على شبكة 16x16 مع مجموعة كلمات متنوعة."""
        planted = ("ALGORITHM", "COMPUTER", "NETWORK", "MATRIX", "VISION", "VECTOR")
        absent = ("SHADOW", "FALCON", "CIPHER", "TURBINE", "PRISM", "ORBIT")

        sg = make_synthetic_grid(
            rows=16,
            cols=16,
            plant_words=planted,
            absent_words=absent,
            rotation_k=2,
            cell_px=48,
            font=cv2.FONT_HERSHEY_COMPLEX,
            degradation={"noise_sigma": 4.0},
            seed=303,
        )

        all_words = list(planted) + list(absent)

        # تسخين الكاش مرة واحدة قبل القياس
        _ = analyze(sg.grid_result, all_words, tolerant=True)

        t0 = time.perf_counter()
        letter_grid, word_results = analyze(sg.grid_result, all_words, tolerant=True)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        print(f"\n[16x16 Benchmark] Elapsed time: {elapsed_ms:.2f} ms")
        self.assertIsNotNone(letter_grid)
        self.assertEqual(len(word_results), len(all_words))
        self.assertLess(elapsed_ms, 5000.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)

