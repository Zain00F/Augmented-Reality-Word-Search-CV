import statistics
import time
import numpy as np

from common.config import AR_CFG
from common.models import StageTimings, TrackerState, TrackingResult, WordResult
from t5.ar_overlay import AROverlayRenderer
from t5.status_bar import draw_status_bar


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


def test_inverse_homography_projection_accuracy() -> None:
    frame = np.full((720, 1280, 3), 245, dtype=np.uint8)
    renderer = AROverlayRenderer(AR_CFG)
    quad = _synthetic_quad()
    tracking = TrackingResult(state=TrackerState.TRACK, corners_original=quad)

    out = renderer.render(frame, tracking, _sample_words(), grid_shape=(10, 10))
    assert renderer.last_stats.reprojection_error_px < 1.0
    diff = np.any(out != frame, axis=2)
    assert diff.any()
    ys, xs = np.where(diff)
    assert xs.min() >= int(np.floor(quad[:, 0].min()))
    assert xs.max() <= int(np.ceil(quad[:, 0].max()))
    assert ys.min() >= int(np.floor(quad[:, 1].min()))
    assert ys.max() <= int(np.ceil(quad[:, 1].max()))


def test_occlusion_mask_preserves_covered_pixels() -> None:
    frame = np.full((720, 1280, 3), 240, dtype=np.uint8)
    renderer = AROverlayRenderer(AR_CFG)
    occ_mask = np.zeros((720, 1280), dtype=np.uint8)
    occ_mask[250:460, 450:700] = 255

    tracking = TrackingResult(state=TrackerState.TRACK, corners_original=_synthetic_quad())
    out = renderer.render(frame, tracking, _sample_words(), grid_shape=(10, 10), occlusion_mask=occ_mask)
    assert np.array_equal(out[occ_mask > 0], frame[occ_mask > 0])
    assert np.any(out[occ_mask == 0] != frame[occ_mask == 0])


def test_pose_smoothing_and_reset() -> None:
    frame = np.full((720, 1280, 3), 240, dtype=np.uint8)
    renderer = AROverlayRenderer(AR_CFG)
    quad = _synthetic_quad()
    words = _sample_words()

    renderer.render(frame, TrackingResult(state=TrackerState.TRACK, corners_original=quad), words, grid_shape=(10, 10))
    jittered = quad + 4.0
    renderer.render(frame, TrackingResult(state=TrackerState.TRACK, corners_original=jittered), words, grid_shape=(10, 10))
    assert renderer.last_stats.reprojection_error_px > 1.0

    renderer.render(frame, TrackingResult(state=TrackerState.LOST), words, grid_shape=(10, 10))
    renderer.render(frame, TrackingResult(state=TrackerState.TRACK, corners_original=jittered), words, grid_shape=(10, 10))
    assert renderer.last_stats.reprojection_error_px < 1.0


def test_t5_render_latency_under_5ms_at_720p() -> None:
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

    median_ms = statistics.median(latencies_ms)
    print(f"T5 median render+status latency at 1280x720: {median_ms:.2f} ms")
    assert median_ms < 5.0