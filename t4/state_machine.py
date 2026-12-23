"""
t4/state_machine.py - explicit 5-state machine for T4 (pure logic, no OpenCV).

    SEARCH -> LOCK -> READ -> TRACK        LOST (any state) -> SEARCH

Per-frame protocol for the controller (t4/tracker.py):
    1. if sm.needs_detection():  run T2; if a grid is found, (re)initialize the
                                 tracker on it (this is the "anchor").
    2. if the tracker is active: tracker.update(packet)
    3. if sm.needs_reading(is_sharp, motion_px): run T3 reader / stabilizer
    4. sm.step(Observation(...))

LOST lasts exactly one frame (so the HUD can show it); the next frame it
behaves like SEARCH, so needs_detection() is already True there.

Re-anchoring: LK drift accumulates slowly, so while in TRACK the machine asks
for a fresh T2 detection when the last anchor is older than
`reanchor_interval_frames` or the sheet rotated more than
`reanchor_rotation_deg` since it. A cooldown between attempts (also after a
failed one, e.g. a hand covering the grid) keeps T2 well under 20% of frames.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from common.config import TRACKING_CFG, TrackingConfig
from common.models import TrackerState as S


@dataclass(frozen=True, slots=True)
class Observation:
    """What happened in the current frame (filled in by the controller)."""
    anchored: Optional[bool] = None      # None: T2 not run; True: grid found AND tracker anchored; False: T2 ran, no usable grid
    tracking_ok: Optional[bool] = None   # None: tracker not run; False: tracker lost the paper
    tracking_reason: str = ""            # tracker failure reason (for the HUD)
    motion_px: float = 0.0               # mean corner displacement between frames (full-res px)
    is_sharp: bool = True                # blur_score >= blur_threshold
    rotation_deg: float = 0.0            # in-plane rotation since the last anchor (sign ignored)
    letters_ready: bool = False          # stabilizer: letter matrix settled
    paper_swapped: bool = False          # stabilizer: a different sheet was detected
    needs_read: bool = False             # previous stable publication invalidated


class TrackingStateMachine:
    def __init__(self, cfg: TrackingConfig = TRACKING_CFG) -> None:
        self.cfg = cfg
        self.reset()

    # ------------------------------------------------------------------ state
    def reset(self) -> None:
        """Back to SEARCH with all counters and statistics cleared (the 'R' key)."""
        self._state = S.SEARCH
        self.reason = "reset"
        self._frames = 0
        self._detect_frames = 0
        self._clear_counters()

    def _clear_counters(self) -> None:
        self._state_frames = 0
        self._stable_count = 0
        self._since_anchor = 0       # frames since the last successful anchor
        self._since_attempt = 0      # frames since the last T2 run (success or not)
        self._rotation = 0.0

    def _enter(self, new: S, reason: str) -> None:
        self._state, self.reason = new, reason
        self._state_frames = 0
        self._stable_count = 0
        if new is S.SEARCH:
            self._clear_counters()

    @property
    def state(self) -> S:
        return self._state

    @property
    def detect_ratio(self) -> float:
        """Fraction of processed frames on which T2 ran (must stay <= 0.20 in a static scene)."""
        return self._detect_frames / self._frames if self._frames else 0.0

    # ---------------------------------------------------------------- queries
    def _reanchor_due(self) -> bool:
        c = self.cfg
        return (self._state is S.TRACK
                and self._since_attempt >= c.reanchor_cooldown_frames
                and (self._since_anchor >= c.reanchor_interval_frames
                     or self._rotation >= c.reanchor_rotation_deg))

    def needs_detection(self) -> bool:
        """T2 is needed in SEARCH, LOCK, the one-frame LOST bridge, and when a re-anchor is due."""
        return (self._state in (S.SEARCH, S.LOST)
                or (self._state is S.LOCK and self.cfg.detect_during_lock)
                or self._reanchor_due())

    def needs_reading(self, is_sharp: bool = True, motion_px: float = 0.0) -> bool:
        """T3 reading only in READ, on a sharp frame while the paper is steady."""
        return (self._state is S.READ and is_sharp
                and motion_px < self.cfg.stable_motion_px)

    # ------------------------------------------------------------------- step
    def step(self, obs: Observation) -> S:
        """Advance the machine by one frame and return the resulting state."""
        c = self.cfg
        self._frames += 1
        if obs.anchored is not None:
            self._detect_frames += 1
        if self._state is S.LOST:                       # one-frame bridge
            self._enter(S.SEARCH, "after_lost")

        self._state_frames += 1
        if self._state is not S.SEARCH:
            self._since_anchor += 1
            self._since_attempt += 1
            self._rotation = abs(obs.rotation_deg)
        if obs.anchored is not None:
            self._since_attempt = 0
            if obs.anchored:
                self._since_anchor = 0
                self._rotation = 0.0

        st = self._state
        if st is S.SEARCH:
            if obs.anchored:
                self._enter(S.LOCK, "grid_anchored")
        elif obs.tracking_ok is False:
            self._enter(S.LOST, obs.tracking_reason or "tracking_lost")
        elif obs.paper_swapped and st in (S.READ, S.TRACK):
            self._enter(S.LOST, "paper_swapped")
        elif st is S.LOCK:
            steady = obs.is_sharp and obs.motion_px < c.stable_motion_px
            self._stable_count = self._stable_count + 1 if steady else 0
            if self._stable_count >= c.stable_frames_required:
                self._enter(S.READ, "paper_stable")
            elif self._state_frames >= c.lock_timeout_frames:
                self._enter(S.LOST, "lock_timeout")
        elif st is S.TRACK and obs.needs_read:
            self._enter(S.READ, "grid_invalidated")
        elif st is S.READ:
            if obs.letters_ready:
                self._enter(S.TRACK, "letters_ready")
            elif self._state_frames >= c.read_timeout_frames:
                self._enter(S.LOST, "read_timeout")
        return self._state
