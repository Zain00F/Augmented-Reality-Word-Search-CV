import atexit
from datetime import datetime
import json
import statistics
import time
import cv2 as cv
import numpy as np

from common.config import AR_CFG, BENCHMARKS_DIR
from common.models import StageTimings, TrackerState, TrackingResult, WordResult
from main import _mirror_tracking_for_display
from t5.ar_overlay import AROverlayRenderer
from t5.status_bar import _layout_pills_wrapped, draw_status_bar

JSON_OUTPUT_PATH = BENCHMARKS_DIR / "t5_unit_results.json"

_T5_REPORT: dict = {
    "task": "T5_ar_overlay_and_hud_unit_tests",
    "timestamp": datetime.now().isoformat(timespec="seconds"),
    "tests": {},
}


def _flush_t5_json() -> None:
    if not _T5_REPORT["tests"]:
        return
    passed = sum(1 for v in _T5_REPORT["tests"].values() if v.get("passed"))
    total = len(_T5_REPORT["tests"])
    _T5_REPORT["summary"] = {
        "total_tests": total,
        "passed_tests": passed,
        "failed_tests": total - passed,
        "all_passed": passed == total,
    }
    JSON_OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    JSON_OUTPUT_PATH.write_text(json.dumps(_T5_REPORT, indent=2), encoding="utf-8")


atexit.register(_flush_t5_json)


def _record_test(name: str, passed: bool, **metrics) -> None:
    _T5_REPORT["tests"][name] = {"passed": passed, **metrics}


def _synthetic_quad() -> np.ndarray:
    return np.array(
        [[340.0, 95.0], [920.0, 125.0], [965.0, 625.0], [305.0, 590.0]],
        dtype=np.float32,
    )


def _sample_words() -> list[WordResult]:
    return [
        WordResult("CAMERA", True, (4, 0), (0, 1), [(4, c) for c in range(6)]),
        WordResult("PIXEL", True, (5, 0), (1, 0), [(5 + r, 0) for r in range(5)]),
        WordResult("KERNEL", True, (0, 4), (1, 1), [(k, 4 + k) for k in range(6)]),
        WordResult("FILTER", True, (9, 1), (-1, 1), [(9 - k, 1 + k) for k in range(6)]),
        WordResult("CORNER", True, (9, 9), (0, -1), [(9, 9 - k) for k in range(6)]),
        WordResult("VISION", True, (8, 7), (-1, 0), [(8 - k, 7) for k in range(6)]),
        WordResult("MATRIX", True, (3, 6), (1, -1), [(3 + k, 6 - k) for k in range(6)]),
        WordResult("EDGE", True, (0, 0), (1, 1), [(k, k) for k in range(4)]),
        WordResult("ROBOT", False),
    ]


def test_overlay_caching_skips_redraw_on_identical_results() -> None:
    frame = np.full((720, 1280, 3), 240, dtype=np.uint8)
    renderer = AROverlayRenderer(AR_CFG)
    tracking = TrackingResult(state=TrackerState.TRACK, corners_original=_synthetic_quad())
    words = _sample_words()

    renderer.render(frame, tracking, words, grid_shape=(10, 10))
    assert renderer.overlay_redraw_count == 1
    assert not renderer.last_stats.overlay_cache_hit

    renderer.render(frame, tracking, words, grid_shape=(10, 10))
    assert renderer.overlay_redraw_count == 1
    assert renderer.last_stats.overlay_cache_hit

    updated_words = words[:-1] + [WordResult("ROBOT", True, (0, 0), (0, 1), [(0, 0), (0, 1), (0, 2)])]
    renderer.render(frame, tracking, updated_words, grid_shape=(10, 10))
    assert renderer.overlay_redraw_count == 2
    assert not renderer.last_stats.overlay_cache_hit

    _record_test(
        "overlay_caching_skips_redraw",
        True,
        redraw_count_after_3_calls=renderer.overlay_redraw_count,
        second_call_cache_hit=True,
    )


def test_inverse_homography_projection_accuracy() -> None:
    frame = np.full((720, 1280, 3), 245, dtype=np.uint8)
    renderer = AROverlayRenderer(AR_CFG)
    quad = _synthetic_quad()
    tracking = TrackingResult(state=TrackerState.TRACK, corners_original=quad)

    out = renderer.render(frame, tracking, _sample_words(), grid_shape=(10, 10))
    reproj = float(renderer.last_stats.reprojection_error_px)
    assert reproj < 1.0
    diff = np.any(out != frame, axis=2)
    assert diff.any()
    ys, xs = np.where(diff)
    assert xs.min() >= int(np.floor(quad[:, 0].min()))
    assert xs.max() <= int(np.ceil(quad[:, 0].max()))
    assert ys.min() >= int(np.floor(quad[:, 1].min()))
    assert ys.max() <= int(np.ceil(quad[:, 1].max()))

    _record_test(
        "inverse_homography_projection_accuracy",
        True,
        reprojection_error_px=round(reproj, 5),
        highlighted_pixels=int(diff.sum()),
    )


def test_occlusion_mask_preserves_covered_pixels() -> None:
    frame = np.full((720, 1280, 3), 240, dtype=np.uint8)
    renderer = AROverlayRenderer(AR_CFG)
    occ_mask = np.zeros((720, 1280), dtype=np.uint8)
    occ_mask[250:460, 450:700] = 255

    tracking = TrackingResult(state=TrackerState.TRACK, corners_original=_synthetic_quad())
    out = renderer.render(frame, tracking, _sample_words(), grid_shape=(10, 10), occlusion_mask=occ_mask)
    leak_px = int(np.count_nonzero(np.any(out[occ_mask > 0] != frame[occ_mask > 0], axis=1)))
    assert leak_px == 0
    assert np.any(out[occ_mask == 0] != frame[occ_mask == 0])

    _record_test("occlusion_mask_preserves_covered_pixels", True, leaked_pixels=leak_px)


def test_t5_nonskin_obstacle_ref_diff_cropping() -> None:
    frame = np.full((720, 1280, 3), 242, dtype=np.uint8)
    quad = _synthetic_quad()
    cv.polylines(frame, [np.round(quad).astype(np.int32).reshape(-1, 1, 2)], True, (25, 25, 25), 3)
    renderer = AROverlayRenderer(AR_CFG)
    tracking = TrackingResult(state=TrackerState.TRACK, corners_original=quad)
    words = _sample_words()

    clean_out = renderer.render(frame, tracking, words, grid_shape=(10, 10), in_place=False)
    clean_hl = np.any(clean_out != frame, axis=2)

    occ_frame = frame.copy()
    cv.rectangle(occ_frame, (440, 260), (760, 420), (30, 35, 45), -1)
    occ_region = np.zeros((720, 1280), dtype=bool)
    occ_region[270:410, 450:750] = True
    target_hl = clean_hl & occ_region
    assert target_hl.any()

    out2 = renderer.render(occ_frame, tracking, words, grid_shape=(10, 10), in_place=False)
    leaked = np.any(out2 != occ_frame, axis=2) & target_hl
    crop_ratio = 1.0 - (int(leaked.sum()) / int(target_hl.sum()))
    assert crop_ratio >= 0.85

    _record_test(
        "nonskin_obstacle_ref_diff_cropping",
        True,
        crop_ratio=round(crop_ratio, 4),
        occluded_ratio=round(float(renderer.last_stats.occluded_ratio), 4),
    )


def test_t5_warm_desk_no_false_occlusion() -> None:
    frame = np.full((720, 1280, 3), (125, 160, 210), dtype=np.uint8)
    quad = _synthetic_quad()
    cv.fillConvexPoly(frame, np.round(quad).astype(np.int32), (242, 242, 242))
    renderer = AROverlayRenderer(AR_CFG)
    tracking = TrackingResult(state=TrackerState.TRACK, corners_original=quad)

    renderer.render(frame, tracking, _sample_words(), grid_shape=(10, 10), in_place=False)
    false_occ = float(renderer.last_stats.occluded_ratio)
    assert false_occ < 0.05

    _record_test("warm_desk_no_false_occlusion", True, false_occlusion_ratio=round(false_occ, 4))


def test_pose_smoothing_and_reset() -> None:
    frame = np.full((720, 1280, 3), 240, dtype=np.uint8)
    renderer = AROverlayRenderer(AR_CFG)
    quad = _synthetic_quad()
    words = _sample_words()

    renderer.render(frame, TrackingResult(state=TrackerState.TRACK, corners_original=quad), words, grid_shape=(10, 10))
    jittered = quad + 4.0
    renderer.render(frame, TrackingResult(state=TrackerState.TRACK, corners_original=jittered), words, grid_shape=(10, 10))
    damped_err = float(renderer.last_stats.reprojection_error_px)
    assert damped_err > 1.0

    renderer.render(frame, TrackingResult(state=TrackerState.LOST), words, grid_shape=(10, 10))
    renderer.render(frame, TrackingResult(state=TrackerState.TRACK, corners_original=jittered), words, grid_shape=(10, 10))
    after_reset_err = float(renderer.last_stats.reprojection_error_px)
    assert after_reset_err < 1.0

    _record_test(
        "pose_smoothing_and_reset",
        True,
        damped_reproj_px=round(damped_err, 3),
        after_reset_reproj_px=round(after_reset_err, 4),
    )


def test_t5_velocity_adaptive_pan_lag() -> None:
    frame = np.full((720, 1280, 3), 240, dtype=np.uint8)
    renderer = AROverlayRenderer(AR_CFG)
    words = _sample_words()
    base = np.array([[100.0, 120.0], [500.0, 120.0], [500.0, 520.0], [100.0, 520.0]], dtype=np.float32)

    lags = []
    for step in range(20):
        q = base + np.array([step * 12.0, 0.0], dtype=np.float32)
        renderer.render(frame, TrackingResult(state=TrackerState.TRACK, corners_original=q), words, grid_shape=(10, 10))
        lag = float(np.linalg.norm(renderer.smoother._corners - q, axis=1).mean())
        lags.append(lag)

    max_lag = max(lags)
    assert max_lag <= 5.0

    _record_test(
        "velocity_adaptive_pan_lag",
        True,
        pan_px_per_frame=12.0,
        max_lag_px=round(max_lag, 3),
        mean_lag_px=round(statistics.mean(lags), 3),
    )


def test_t5_status_bar_multirow_wrapping_30_words() -> None:
    frame = np.full((720, 1280, 3), 200, dtype=np.uint8)
    found_w = [WordResult(f"WORD{i:02d}", True, (0, 0), (0, 1), [(0, 0), (0, 1)]) for i in range(1, 19)]
    miss_w = [WordResult(f"MISS{i:02d}", False) for i in range(1, 13)]
    all_30 = found_w + miss_w

    items_f = [(w.word, (80, 225, 90), None, (255, 255, 255)) for w in found_w]
    items_m = [(w.word, (50, 50, 55), (120, 120, 130), (220, 220, 232)) for w in miss_w]
    rows_f = _layout_pills_wrapped(items_f, start_x=124, row0_max_x=1040, other_max_x=1268, max_rows=3)
    rows_m = _layout_pills_wrapped(items_m, start_x=124, row0_max_x=1268, other_max_x=1268, max_rows=2)
    assert sum(len(r) for r in rows_f) == 18
    assert sum(len(r) for r in rows_m) == 12

    items_45 = [(f"LONGWORD{i:02d}", (80, 225, 90), None, (255, 255, 255)) for i in range(1, 46)]
    rows_45 = _layout_pills_wrapped(items_45, start_x=124, row0_max_x=1040, other_max_x=1268, max_rows=3)
    assert rows_45[-1][-1][3].startswith("+")

    tracking = TrackingResult(state=TrackerState.TRACK, corners_original=_synthetic_quad(), tracked_points=85)
    timings = StageTimings(t1_ms=2.0, t2_ms=5.0, t4_ms=4.0, t5_ms=2.0)

    t0 = time.perf_counter()
    draw_status_bar(frame.copy(), all_30, TrackerState.TRACK, 45.0, 48.0, timings, debug_mode=False, tracking=tracking, grid_shape=(10, 10))
    norm_ms = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    draw_status_bar(frame.copy(), all_30, TrackerState.TRACK, 45.0, 48.0, timings, debug_mode=True, tracking=tracking, grid_shape=(10, 10))
    dbg_ms = (time.perf_counter() - t0) * 1000.0

    _record_test(
        "status_bar_multirow_wrapping_30_words",
        True,
        found_rows=[len(r) for r in rows_f],
        missing_rows=[len(r) for r in rows_m],
        overflow_45_last_chip=rows_45[-1][-1][3],
        normal_hud_ms=round(norm_ms, 3),
        debug_hud_ms=round(dbg_ms, 3),
    )


def test_t5_mirror_display_alignment() -> None:
    fw = 1280
    quad = _synthetic_quad()
    lk = np.array([[400.0, 200.0], [900.0, 500.0]], dtype=np.float32)
    tr = TrackingResult(state=TrackerState.TRACK, corners_original=quad)

    m_tr, m_lk = _mirror_tracking_for_display(tr, lk, fw)
    assert m_tr.corners_original is not None and m_lk is not None
    assert np.isclose(m_tr.corners_original[0, 0], (fw - 1) - quad[1, 0])
    assert np.isclose(m_tr.corners_original[1, 0], (fw - 1) - quad[0, 0])
    assert np.isclose(m_lk[0, 0], (fw - 1) - lk[0, 0])

    _record_test("mirror_display_alignment", True, frame_width=fw)


def test_t5_render_latency_under_10ms_at_720p() -> None:
    frame = np.full((720, 1280, 3), 235, dtype=np.uint8)
    renderer = AROverlayRenderer(AR_CFG)
    words = _sample_words()
    tracking = TrackingResult(state=TrackerState.TRACK, corners_original=_synthetic_quad())
    timings = StageTimings(t1_ms=2.0, t2_ms=8.0, t4_ms=1.5)

    renderer.render(frame, tracking, words, grid_shape=(12, 12), in_place=False)

    latencies_ms: list[float] = []
    for _ in range(50):
        t0 = time.perf_counter()
        out = renderer.render(frame, tracking, words, grid_shape=(12, 12), in_place=False)
        draw_status_bar(out, words, TrackerState.TRACK, 30.0, 30.0, timings, debug_mode=False, stats=renderer.last_stats)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    s = sorted(latencies_ms)
    median_ms = statistics.median(s)
    p95_ms = s[int(0.95 * (len(s) - 1))]
    max_ms = s[-1]
    print(f"T5 median render+status latency at 1280x720: {median_ms:.2f} ms")
    assert median_ms < 10.0

    _record_test(
        "t5_render_latency_under_10ms_at_720p",
        True,
        resolution="1280x720",
        runs=len(s),
        median_ms=round(median_ms, 3),
        p95_ms=round(p95_ms, 3),
        max_ms=round(max_ms, 3),
        implied_fps=round(1000.0 / max(median_ms, 1e-6), 1),
    )