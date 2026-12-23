from dataclasses import replace
from threading import Event
from common.read_scheduler import ReadScheduler
from common.config import TRACKING_CFG
from common.models import TrackerState, StageTimings
from t4.state_machine import TrackingStateMachine, Observation
from common.cycle_logger import CycleLogger


def test_sync_cadence_skips_warp_and_ocr():
    calls = []
    with ReadScheduler(lambda x: (x, []), asynchronous=False, interval=0, frame_interval=3) as s:
        for frame in range(1, 8):
            s.begin_frame()
            s.step(frame, lambda: calls.append(frame) or frame)
        assert calls == [1, 4, 7]


def test_async_single_flight_and_invalidation():
    started, release = Event(), Event()
    def work(x):
        started.set()
        assert release.wait(2)
        return x, []
    with ReadScheduler(work, interval=0) as s:
        try:
            assert s.step(1, lambda: 'old') is None
            assert started.wait(2)
            assert s.step(2, lambda: (_ for _ in ()).throw(AssertionError('queued')) ) is None
            s.invalidate()
            release.set()
            s.future.result(timeout=2)
            assert s.step(3, lambda: 'new') is None
            assert s.status == 'discarded'
            assert s.step(4, lambda: 'new') is None
            s.future.result(timeout=2)
            assert s.step(5, lambda: None) == 'new'
        finally:
            release.set()


def test_lock_can_track_without_repeated_detection():
    m = TrackingStateMachine(replace(TRACKING_CFG, detect_during_lock=False))
    assert m.step(Observation(anchored=True)) is TrackerState.LOCK
    assert not m.needs_detection()
    for _ in range(TRACKING_CFG.stable_frames_required):
        m.step(Observation(tracking_ok=True))
    assert m.state is TrackerState.READ


def test_logger_distinguishes_worker_and_frame(tmp_path):
    p = tmp_path / 'cycle.log'
    with CycleLogger(p) as log:
        log.log_cycle(state='READ', timings=StageTimings(t3_ms=1), fps_inst=30, fps_med=30,
                      packet=None, tracking=None, stats=None, word_results=[],
                      worker_ms=100, worker_state='complete', t2_ran=False)
    text = p.read_text()
    assert 'frames=1' in text and 'worker_ms=100' in text and 'T2 attempts=0' in text


def test_main_pause_freezes_timing_and_logs_only_frames(tmp_path, monkeypatch):
    import main as app
    import numpy as np
    class FakeVideo:
        is_single_image = False
        is_live_camera = False
        def __init__(self, **kwargs): pass
        def __enter__(self): return self
        def __exit__(self, *args): pass
        def __iter__(self):
            for _ in range(2):
                yield np.full((720, 1280, 3), 255, np.uint8)
    monkeypatch.setattr(app, 'Video', FakeVideo)
    monkeypatch.setattr(app.cv, 'namedWindow', lambda *args: None)
    monkeypatch.setattr(app.cv, 'imshow', lambda *args: None)
    monkeypatch.setattr(app.cv, 'destroyAllWindows', lambda: None)
    monkeypatch.setattr(app, 'window_closed', lambda *args: False)
    keys = iter([ord(' '), -1, ord('d'), ord(' '), ord('q')])
    monkeypatch.setattr(app.cv, 'waitKey', lambda *args: next(keys))
    seen = []
    def hud(frame, words, state, fps, median, timings, **kwargs):
        if state == 'PAUSED': seen.append(timings.t5_ms)
        return frame
    monkeypatch.setattr(app, 'draw_status_bar', hud)
    words = tmp_path / 'words.txt'; words.write_text('CAMERA\n')
    log = tmp_path / 'cycles.log'
    app.main(['--source', 'fake', '--words', str(words), '--log-file', str(log)])
    assert len(seen) == 2 and seen[0] == seen[1]
    assert 'SUMMARY | frames=2' in log.read_text()
