"""Evaluate T3 on synthetic grids and write report-ready results (dev tool).

Run from the project root::

    python -m t3_recognition.evaluation            # full run
    python -m t3_recognition.evaluation --quick    # fast sanity run

Outputs go to ``results/``:

* ``t3_confusion_in_template.csv`` / ``t3_confusion_held_out.csv`` - 26x26
  confusion matrices (plus a ``?`` column for unreadable cells). Rows are the
  true letter, columns the predicted one.
* ``t3_metrics.json`` - accuracy per font split and degradation, word
  precision/recall, false positives, orientation accuracy, the secondary-feature
  ablation, the smallest readable cell size, timing, the most confused pairs.
* ``t3_error_cases.json`` and ``t3_errors/*.png`` - misread cells for the
  "analyse at least five errors" part of the report.

Everything here is synthetic. Hershey fonts are not the printer font of the
real sheet, so the absolute numbers are an upper bound: re-run on real
snapshots once T1/T2 can produce them. The held-out fonts (PLAIN,
COMPLEX_SMALL) are not used to build templates, which is the honest part.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import statistics
import sys
import time

import cv2
import numpy as np

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from t3_recognition.letter_reader import analyze  # noqa: E402
from tests.t3.synthetic_data import (  # noqa: E402
    ALPHABET, HELD_OUT_FONTS, IN_TEMPLATE_FONTS, make_synthetic_grid,
)

COLUMNS = ALPHABET + "?"

PLANTED = ("PYTHON", "RADAR", "CAMERA", "LEVEL", "VISION", "KNIGHT", "QUIZ", "JUMBO")
ABSENT = ("ZEBRA", "WALRUS")
ALL_WORDS = list(PLANTED) + list(ABSENT)

CONDITIONS: dict[str, dict] = {
    "clean": {},
    "gaussian_noise": {"degradation": {"noise_sigma": 18.0}},
    "salt_pepper": {"degradation": {"salt_pepper": 0.03}},
    "gauss_blur_0.8": {"degradation": {"gauss_blur": 0.8}},
    "gauss_blur_1.5": {"degradation": {"gauss_blur": 1.5}},
    "gauss_blur_2.5": {"degradation": {"gauss_blur": 2.5}},
    "noise_50": {"degradation": {"noise_sigma": 50.0}},
    "salt_pepper_10": {"degradation": {"salt_pepper": 0.10}},
    "motion_blur_11": {"degradation": {"motion_blur": 11, "motion_angle": 30.0}},
    "contrast_0.2_noise": {"degradation": {"contrast": 0.2, "noise_sigma": 15.0}},
    "thin_strokes": {"stroke_ratio": 0.05},
    "bold_strokes": {"stroke_ratio": 0.18},
    "small_cells_28px": {"cell_px": 28},
    "motion_blur": {"degradation": {"motion_blur": 5, "motion_angle": 20.0}},
    "uneven_light": {"degradation": {"illumination": 0.5}},
    "low_contrast": {"degradation": {"contrast": 0.4}},
    "large_letters": {"letter_height": 0.64},
    "occlusion": {"occluded_upright_cells": [(1, 1), (1, 2), (2, 1), (5, 6), (6, 6), (8, 3)]},
}


def _new_confusion() -> np.ndarray:
    return np.zeros((26, 27), dtype=np.int64)


def _same_cells(path, occurrence) -> bool:
    return set(map(tuple, path)) == set(map(tuple, occurrence))


def _score_words(synth, results, occluded) -> dict:
    """Compare found words with the brute-force occurrences."""
    out = {"present": 0, "correct": 0, "wrong_path": 0, "missed": 0,
           "false_positive": 0, "uncertain": 0, "absent": len(synth.absent)}
    by_word = {r.word: r for r in results}
    for word, occurrences in synth.present.items():
        # With occlusion, a word that was hidden by the hand cannot be read.
        # Only words that have a fully visible occurrence must be found.
        visible = [o for o in occurrences if not (set(o) & set(occluded))]
        if occluded and not visible:
            continue
        out["present"] += 1
        res = by_word.get(word)
        if res is None or not res.found:
            out["missed"] += 1
        elif any(_same_cells(res.path, o) for o in occurrences):
            out["correct"] += 1
            out["uncertain"] += int(res.uncertain)
        else:
            out["wrong_path"] += 1
    for word in synth.absent:
        res = by_word.get(word)
        if res is not None and res.found:
            out["false_positive"] += 1
    return out


def _evaluate_grid(synth, use_secondary: bool, confusion, errors, label):
    t0 = time.perf_counter()
    outcome = analyze(synth.grid_result, ALL_WORDS, use_secondary_features=use_secondary)
    elapsed = time.perf_counter() - t0
    if outcome is None:
        return None
    letter_grid, results = outcome
    occluded = set(synth.occluded_cells)
    correct = total = unknown = 0
    for r in range(synth.rows):
        for c in range(synth.cols):
            truth = synth.truth_letters[r][c]
            pred = letter_grid.letters[r][c]
            if (r, c) in occluded:
                continue
            total += 1
            correct += int(pred == truth)
            unknown += int(pred == "?")
            if confusion is not None:
                confusion[ALPHABET.index(truth), COLUMNS.index(pred)] += 1
            if pred != truth and errors is not None:
                errors.append({"label": label, "truth": truth, "pred": pred, "cell": (r, c),
                               "confidence": letter_grid.confidence[r][c],
                               "top3": [(cand.letter, round(cand.confidence, 3))
                                        for cand in letter_grid.candidates[r][c]],
                               "synth": synth})
    occluded_unknown = sum(letter_grid.letters[r][c] == "?" for r, c in occluded)
    return {
        "letters_correct": correct, "letters_total": total, "unknown": unknown,
        "orientation_ok": int(letter_grid.orientation == synth.expected_orientation),
        "occluded": len(occluded), "occluded_unknown": occluded_unknown,
        "seconds": elapsed, "words": _score_words(synth, results, occluded),
    }


def _merge(acc: dict, item: dict) -> None:
    for key in ("letters_correct", "letters_total", "unknown", "orientation_ok",
                "occluded", "occluded_unknown", "grids"):
        acc[key] = acc.get(key, 0) + (1 if key == "grids" else item[key])
    acc.setdefault("seconds", []).append(item["seconds"])
    words = acc.setdefault("words", {})
    for key, value in item["words"].items():
        words[key] = words.get(key, 0) + value


def _summarize(acc: dict) -> dict:
    words = acc["words"]
    found = words["correct"] + words["wrong_path"] + words["false_positive"]
    return {
        "grids": acc["grids"],
        "letter_accuracy": round(acc["letters_correct"] / max(acc["letters_total"], 1), 4),
        "unreadable_cells": acc["unknown"],
        "orientation_accuracy": round(acc["orientation_ok"] / max(acc["grids"], 1), 4),
        "word_recall": round(words["correct"] / max(words["present"], 1), 4),
        "word_precision": round(words["correct"] / max(found, 1), 4),
        "words_present": words["present"], "words_correct": words["correct"],
        "words_wrong_path": words["wrong_path"], "words_missed": words["missed"],
        "words_found_uncertain": words["uncertain"],
        "false_positives_on_absent_words": words["false_positive"],
        "absent_words_tested": words["absent"] * acc["grids"],
        "occluded_cells_reported_unknown": f'{acc["occluded_unknown"]}/{acc["occluded"]}',
        "median_ms": round(1000 * statistics.median(acc["seconds"]), 1),
    }


def _confused_pairs(confusion: np.ndarray, top: int = 10) -> list[dict]:
    pairs = []
    for i, truth in enumerate(ALPHABET):
        for j, pred in enumerate(COLUMNS):
            if pred != truth and confusion[i, j] > 0:
                pairs.append({"true": truth, "predicted": pred, "count": int(confusion[i, j]),
                              "of": int(confusion[i].sum())})
    pairs.sort(key=lambda p: -p["count"])
    return pairs[:top]


def _write_confusion(path: Path, confusion: np.ndarray) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["true\\pred"] + list(COLUMNS))
        for i, letter in enumerate(ALPHABET):
            writer.writerow([letter] + [int(v) for v in confusion[i]])


def _save_errors(errors: list[dict], out_dir: Path, limit: int = 8) -> list[dict]:
    """Keep a diverse set of misreads: one per (truth, predicted) pair first."""
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob("*.png"):
        old.unlink()
    chosen, seen = [], set()
    for err in errors:
        key = (err["truth"], err["pred"])
        if key in seen:
            continue
        seen.add(key)
        chosen.append(err)
        if len(chosen) == limit:
            break
    saved = []
    for index, err in enumerate(chosen, start=1):
        synth = err["synth"]
        x0, y0, x1, y1 = synth.cell_bounds[err["cell"]]
        crop = synth.grid_result.warped_grid[y0:y1, x0:x1]
        crop = cv2.resize(crop, None, fx=3, fy=3, interpolation=cv2.INTER_NEAREST)
        banner = np.full((34, crop.shape[1], 3), 255, np.uint8)
        text = f"true {err['truth']} read {err['pred']}"
        cv2.putText(banner, text, (4, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1, cv2.LINE_AA)
        name = f"error_{index:02d}_{err['truth']}_as_{err['pred'].replace('?', 'unknown')}.png"
        cv2.imwrite(str(out_dir / name), np.vstack([banner, crop]))
        saved.append({"file": name, "label": err["label"], "true": err["truth"],
                      "read": err["pred"], "confidence": round(err["confidence"], 3),
                      "top3": err["top3"], "cell": list(err["cell"])})
    return saved


def _min_cell_size(font_map: dict, use_secondary: bool, seeds: int) -> dict:
    """Smallest cell size such that every size from there upward reads >= 98%."""
    sizes = [96, 80, 64, 56, 48, 40, 36, 32, 28, 24, 20, 16]
    curve = {}
    for px in sizes:
        correct = total = 0
        for font in font_map.values():
            for seed in range(seeds):
                synth = make_synthetic_grid(rows=8, cols=8, plant_words=PLANTED[:4], absent_words=ABSENT,
                                            cell_px=px, font=font, rotation_k=seed % 4, seed=100 + seed)
                out = analyze(synth.grid_result, ALL_WORDS, use_secondary_features=use_secondary)
                letters = out[0].letters
                for r in range(synth.rows):
                    for c in range(synth.cols):
                        correct += int(letters[r][c] == synth.truth_letters[r][c])
                        total += 1
        curve[px] = round(correct / total, 4)
    smallest = None
    for px in sizes:
        if curve[px] >= 0.98:
            smallest = px
        else:
            break
    return {"accuracy_by_cell_px": curve, "smallest_px_with_accuracy_ge_98pct": smallest}


def _timing(seeds: int = 5) -> dict:
    """Whole analyze() on a 16x16 grid with 10 words (templates already cached)."""
    synth = make_synthetic_grid(rows=16, cols=16, plant_words=PLANTED, absent_words=ABSENT,
                                cell_px=64, rotation_k=1, seed=7)
    analyze(synth.grid_result, ALL_WORDS)   # warm-up: builds the template bank
    times = []
    for _ in range(max(seeds, 5)):
        t0 = time.perf_counter()
        analyze(synth.grid_result, ALL_WORDS)
        times.append(1000 * (time.perf_counter() - t0))
    return {"grid": "16x16", "words": len(ALL_WORDS), "median_ms": round(statistics.median(times), 1),
            "max_ms": round(max(times), 1)}


def run(out_dir: Path, seeds: int) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics: dict = {"note": "Synthetic Hershey grids only; re-validate on real snapshots.",
                     "seeds_per_cell": seeds}
    splits = {"in_template_fonts": IN_TEMPLATE_FONTS, "held_out_fonts": HELD_OUT_FONTS}
    confusions = {name: _new_confusion() for name in splits}
    errors: list[dict] = []
    ablation = {True: {}, False: {}}

    for split, fonts in splits.items():
        metrics[split] = {}
        for cond_name, cond in CONDITIONS.items():
            acc: dict = {}
            for font_name, font in fonts.items():
                for seed in range(seeds):
                    rows, cols = [(10, 10), (8, 12), (12, 9), (16, 16)][seed % 4]
                    cond = dict(cond)
                    if "occluded_upright_cells" in cond:   # keep only cells that exist in this grid
                        cond["occluded_upright_cells"] = [
                            cell for cell in cond["occluded_upright_cells"] if cell[0] < rows and cell[1] < cols]
                    kwargs = {"cell_px": 64, **cond}      # a condition may override the cell size
                    synth = make_synthetic_grid(rows=rows, cols=cols, plant_words=PLANTED, absent_words=ABSENT,
                                                font=font, rotation_k=seed % 4,
                                                seed=1000 * (list(CONDITIONS).index(cond_name) + 1) + seed, **kwargs)
                    label = f"{split}/{font_name}/{cond_name}"
                    item = _evaluate_grid(synth, True, confusions[split], errors, label)
                    _merge(acc, item)
                    if cond_name != "occlusion":
                        for flag in (True, False):
                            other = item if flag else _evaluate_grid(synth, False, None, None, label)
                            _merge(ablation[flag].setdefault(split, {}).setdefault(cond_name, {}), other)
            metrics[split][cond_name] = _summarize(acc)

    # Letter accuracy with / without the secondary features, per condition. A
    # single average would hide that heavy Gaussian blur makes them hurt.
    metrics["secondary_features_ablation"] = {
        split: {cond: {"letters_with": _summarize(ablation[True][split][cond])["letter_accuracy"],
                       "letters_without": _summarize(ablation[False][split][cond])["letter_accuracy"],
                       "word_recall_with": _summarize(ablation[True][split][cond])["word_recall"],
                       "word_recall_without": _summarize(ablation[False][split][cond])["word_recall"]}
                for cond in ablation[True][split]}
        for split in splits}
    for split in splits:
        _write_confusion(out_dir / f"t3_confusion_{'in_template' if split.startswith('in') else 'held_out'}.csv",
                         confusions[split])
        metrics[split]["most_confused_pairs"] = _confused_pairs(confusions[split])
    metrics["min_cell_size"] = {
        "in_template_fonts": _min_cell_size(IN_TEMPLATE_FONTS, True, max(2, seeds // 2)),
        "held_out_fonts": _min_cell_size(HELD_OUT_FONTS, True, max(2, seeds // 2)),
    }
    metrics["timing"] = _timing()
    errors.sort(key=lambda e: (e["label"].split("/")[2] != "clean", e["label"]))
    metrics["error_cases"] = _save_errors(errors, out_dir / "t3_errors")
    with (out_dir / "t3_metrics.json").open("w", encoding="utf-8") as handle:
        json.dump(metrics, handle, indent=2, ensure_ascii=False)
    with (out_dir / "t3_error_cases.json").open("w", encoding="utf-8") as handle:
        json.dump(metrics["error_cases"], handle, indent=2, ensure_ascii=False)
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate T3 on synthetic grids.")
    parser.add_argument("--out", default=str(_ROOT / "results"))
    parser.add_argument("--quick", action="store_true", help="fewer grids, for a fast check")
    parser.add_argument("--seeds", type=int, default=None)
    args = parser.parse_args()
    seeds = args.seeds if args.seeds is not None else (4 if args.quick else 8)
    metrics = run(Path(args.out), seeds)
    for split in ("in_template_fonts", "held_out_fonts"):
        print(f"\n== {split} ==")
        for cond, row in metrics[split].items():
            if cond == "most_confused_pairs":
                continue
            print(f"{cond:15s} letters {row['letter_accuracy']:.3f}  recall {row['word_recall']:.3f}  "
                  f"precision {row['word_precision']:.3f}  FP {row['false_positives_on_absent_words']}  "
                  f"orient {row['orientation_accuracy']:.2f}")
    print("\nsecondary-features ablation (letter accuracy with / without):")
    for split, rows in metrics["secondary_features_ablation"].items():
        for cond, row in rows.items():
            print(f"  {split:18s} {cond:15s} {row['letters_with']:.4f} / {row['letters_without']:.4f}")
    print("timing:", metrics["timing"])
    print("min cell size:", {k: v["smallest_px_with_accuracy_ge_98pct"] for k, v in metrics["min_cell_size"].items()})


if __name__ == "__main__":
    main()


