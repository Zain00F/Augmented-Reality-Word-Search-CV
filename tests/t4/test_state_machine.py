"""
tests/t4/test_state_machine.py - unit tests for t4/state_machine.py.

Run from the repository root:  pytest tests/t4/test_state_machine.py -v
"""
from __future__ import annotations

import dataclasses
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from common.config import TRACKING_CFG  # noqa: E402
from common.models import TrackerState as S  # noqa: E402
from t4.state_machine import Observation, TrackingStateMachine  # noqa: E402

# Small intervals keep the tests short; behaviour is identical to the defaults.
CFG = dataclasses.replace(TRACKING_CFG, reanchor_interval_frames=20, reanchor_cooldown_frames=5,
                          stable_frames_required=3, lock_timeout_frames=10, read_timeout_frames=8)
OK = Observation(tracking_ok=True)


def to_lock(sm):
    sm.step(Observation(anchored=True, tracking_ok=True))


def to_read(sm):
    to_lock(sm)
    for _ in range(CFG.stable_frames_required):
        sm.step(Observation(anchored=True, tracking_ok=True))


def to_track(sm):
    to_read(sm)
    sm.step(Observation(tracking_ok=True, letters_ready=True))


def make(to=None):
    sm = TrackingStateMachine(CFG)
    if to:
        to(sm)
    return sm


# ---- basic transitions --------------------------------------------------------
def test_initial_state():
    sm = make()
    assert sm.state is S.SEARCH and sm.needs_detection() and not sm.needs_reading()
    assert str(sm.state) == "SEARCH" and sm.state.value == "SEARCH"


def test_search_to_lock_only_when_anchored():
    sm = make()
    sm.step(Observation(anchored=False))
    sm.step(Observation())
    assert sm.state is S.SEARCH
    sm.step(Observation(anchored=True, tracking_ok=True))
    assert sm.state is S.LOCK and sm.needs_detection()


def test_lock_to_read_needs_consecutive_steady_frames():
    sm = make(to_lock)
    sm.step(Observation(anchored=True, tracking_ok=True))
    sm.step(Observation(anchored=True, tracking_ok=True, motion_px=10.0))   # moving: counter resets
    for _ in range(CFG.stable_frames_required - 1):
        sm.step(Observation(anchored=True, tracking_ok=True))
    assert sm.state is S.LOCK
    sm.step(Observation(anchored=True, tracking_ok=True, is_sharp=False))   # blurry: counter resets
    for _ in range(CFG.stable_frames_required - 1):
        sm.step(Observation(anchored=True, tracking_ok=True))
    assert sm.state is S.LOCK
    sm.step(Observation(anchored=True, tracking_ok=True))
    assert sm.state is S.READ and not sm.needs_detection()


def test_lock_timeout_goes_lost():
    sm = make(to_lock)
    for _ in range(CFG.lock_timeout_frames):
        sm.step(Observation(anchored=True, tracking_ok=True, motion_px=10.0))
    assert sm.state is S.LOST and sm.reason == "lock_timeout"


def test_read_to_track_and_needs_reading_rules():
    sm = make(to_read)
    assert sm.needs_reading(True, 0.5)
    assert not sm.needs_reading(False, 0.5) and not sm.needs_reading(True, 50.0)
    sm.step(Observation(tracking_ok=True, letters_ready=True))
    assert sm.state is S.TRACK and not sm.needs_reading() and not sm.needs_detection()


def test_read_timeout_goes_lost():
    sm = make(to_read)
    for _ in range(CFG.read_timeout_frames):
        sm.step(OK)
    assert sm.state is S.LOST and sm.reason == "read_timeout"


# ---- LOST handling ------------------------------------------------------------
def test_tracking_failure_from_every_state_goes_lost():
    for prep in (to_lock, to_read, to_track):
        sm = make(prep)
        sm.step(Observation(tracking_ok=False, tracking_reason="low_inliers"))
        assert sm.state is S.LOST and sm.reason == "low_inliers"


def test_lost_lasts_one_frame_then_search():
    sm = make(to_track)
    sm.step(Observation(tracking_ok=False))
    assert sm.state is S.LOST and sm.needs_detection()     # T2 may already run on the next frame
    sm.step(Observation(anchored=False))
    assert sm.state is S.SEARCH


def test_grid_found_right_after_lost_goes_straight_to_lock():
    sm = make(to_track)
    sm.step(Observation(tracking_ok=False))
    sm.step(Observation(anchored=True, tracking_ok=True))
    assert sm.state is S.LOCK


def test_paper_swap_goes_lost_in_read_and_track():
    for prep in (to_read, to_track):
        sm = make(prep)
        sm.step(Observation(tracking_ok=True, paper_swapped=True))
        assert sm.state is S.LOST and sm.reason == "paper_swapped"


def test_reset_returns_to_search_and_clears_stats():
    sm = make(to_track)
    sm.reset()
    assert sm.state is S.SEARCH and sm.detect_ratio == 0.0 and sm.reason == "reset"


# ---- re-anchoring ------------------------------------------------------------
def steps_until_detection(sm, limit=200, **kw):
    n = 0
    while not sm.needs_detection() and n < limit:
        sm.step(Observation(tracking_ok=True, **kw))
        n += 1
    return n


def test_reanchor_due_after_interval_and_reset_by_success():
    sm = make(to_track)
    assert not sm.needs_detection()
    n = steps_until_detection(sm)
    assert CFG.reanchor_interval_frames - 2 <= n <= CFG.reanchor_interval_frames
    sm.step(Observation(anchored=True, tracking_ok=True))   # successful re-anchor
    assert sm.state is S.TRACK and not sm.needs_detection()
    n2 = steps_until_detection(sm)
    assert CFG.reanchor_interval_frames - 2 <= n2 <= CFG.reanchor_interval_frames


def test_reanchor_triggered_by_rotation_only_above_threshold():
    sm = make(to_track)
    for _ in range(15):                                      # 30 deg: below the 45 deg threshold
        sm.step(Observation(tracking_ok=True, rotation_deg=30.0))
    assert not sm.needs_detection()
    n = steps_until_detection(sm, rotation_deg=50.0)
    assert n <= CFG.reanchor_cooldown_frames


def test_failed_reanchor_backs_off_for_the_cooldown():
    sm = make(to_track)
    steps_until_detection(sm, rotation_deg=50.0)
    sm.step(Observation(anchored=False, tracking_ok=True, rotation_deg=50.0))   # T2 failed (hand over grid)
    assert sm.state is S.TRACK
    for _ in range(CFG.reanchor_cooldown_frames):
        assert not sm.needs_detection()
        sm.step(Observation(tracking_ok=True, rotation_deg=50.0))
    assert sm.needs_detection()


# ---- T2 budget (<= 20% of frames) ---------------------------------------------
def simulate(n=1000, rot_rate=0.0, t2_ok=lambda i: True, cfg=TRACKING_CFG):
    """Mimics the controller loop. Rotation grows by rot_rate/frame and resets on a successful anchor."""
    sm, rot, read_count = TrackingStateMachine(cfg), 0.0, 0
    for i in range(n):
        anchored = t2_ok(i) if sm.needs_detection() else None
        rot = 0.0 if anchored else rot + rot_rate
        ready = False
        if sm.state is S.READ:
            read_count += 1
            ready = read_count >= 3
        sm.step(Observation(anchored=anchored, tracking_ok=True, motion_px=0.5,
                            rotation_deg=rot, letters_ready=ready))
    return sm


def test_static_scene_budget():
    sm = simulate()
    assert sm.state is S.TRACK and sm.detect_ratio < 0.05


def test_fast_rotation_budget():
    assert simulate(rot_rate=3.0).detect_ratio <= 0.20


def test_budget_when_t2_keeps_failing_after_lock():
    sm = simulate(rot_rate=3.0, t2_ok=lambda i: i < 30)      # a hand covers the grid for good
    assert sm.state is S.TRACK and sm.detect_ratio <= 0.20


# ---- fuzz: invariants hold for arbitrary observation sequences ----------------
def test_fuzz_invariants():
    rng, sm = random.Random(0), TrackingStateMachine(CFG)
    for _ in range(5000):
        det_needed = sm.needs_detection()
        obs = Observation(
            anchored=rng.choice([None, True, False]) if det_needed else None,
            tracking_ok=rng.choice([None, True, True, True, False]),
            motion_px=rng.choice([0.5, 10.0]), is_sharp=rng.random() > 0.2,
            rotation_deg=rng.uniform(-90, 90), letters_ready=rng.random() > 0.7,
            paper_swapped=rng.random() > 0.97)
        st = sm.step(obs)
        assert isinstance(st, S)
        assert not (sm.state is S.READ and sm.needs_detection())
        assert not (sm.state is not S.READ and sm.needs_reading())