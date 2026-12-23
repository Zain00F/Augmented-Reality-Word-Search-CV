"""
t4/tracker.py - unified T4 controller (facade for main.py and T5).

Wires PaperTracker (LK + RANSAC), TrackingStateMachine and TemporalStabilizer.
It imports nothing from t1 / t2 / t3_recognition: T2 results arrive as a
duck-typed GridResult and T3 results as a duck-typed LetterGrid.

Per-frame protocol:
    grid = detector.detect(packet) if tracker.needs_detection() else None
    lg = None
    if tracker.needs_reading(packet):
        lg = <T3 reading of tracker.reading_grid(packet)>
    result = tracker.update(packet, grid, lg)          # -> TrackingResult

Design decisions:
  * Motion is measured by LK BEFORE any re-anchor, so in LOCK (where T2 runs
    every frame) motion_px is the real paper motion, not 0 from a fresh anchor.
  * Re-anchoring keeps the warped coordinate frame of the first anchor. T2
    orders corners relative to the SCREEN, the tracker follows PHYSICAL
    corners: the T2 corners are cyclically shifted to the tracked ones (0..3
    quarter-turns) and H_warped_to_original is rebuilt from the original
    warped frame, so letters / T3 orientation / T5 overlays stay valid after a
    90/180 degree rotation. Row/col counts are checked up to that transposition.
  * rotation_deg = in-plane rotation of the tracked quad since the last anchor.
  * paper_swapped in TRACK: a T2 detection that disagrees with the tracked quad
    (far corners or wrong grid size) is NOT used and only counts as a suspect;
    it takes `swap_confirm_frames` consecutive suspects to declare a swap, and
    one agreeing detection clears them (a single bad T2 frame is harmless).
    After every successful re-anchor a few verification readings are requested
    so a new sheet with the same size and position is caught by the stabilizer.
"""
from __future__ import annotations

import copy
import dataclasses
import math
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, List, Optional, Tuple

import cv2
import numpy as np

from common.config import TRACKING_CFG, WARP_CELL_PX, TrackingConfig
from common.models import TrackerState as S
from common.models import TrackingResult
from t4.paper_tracker import PaperTracker
from t4.state_machine import Observation, TrackingStateMachine
from t4.temporal_stabilizer import TemporalStabilizer

# A re-anchor detection is accepted only if its corners are this close to the
# tracked quad (max of the two); farther means a swapped sheet or a bad detection.
_ANCHOR_MIN_DIST_PX = 40.0
_ANCHOR_MAX_DIST_FRAC = 0.25


def _angle(c: np.ndarray) -> float:
    """Direction of the top edge (TL -> TR) in degrees."""
    return math.degrees(math.atan2(c[1, 1] - c[0, 1], c[1, 0] - c[0, 0]))


def _wrap(a: float) -> float:
    return (a + 180.0) % 360.0 - 180.0


@dataclass
class TrackerStats:
    frames: int = 0
    t2_frames: int = 0
    anchors: int = 0
    reanchors: int = 0
    reads: int = 0
    swaps: int = 0
    swap_suspects: int = 0
    resets: int = 0
    losses: Counter = field(default_factory=Counter)
    state_frames: Counter = field(default_factory=Counter)
    drift_px: List[float] = field(default_factory=list)   # tracked-vs-T2 corner gap at each re-anchor

    @property
    def detect_ratio(self) -> float:
        return self.t2_frames / self.frames if self.frames else 0.0


@dataclass
class _Frame:
    """The warped coordinate frame defined by the first anchor (kept across re-anchors)."""
    rows: int
    cols: int
    warped_corners: np.ndarray      # (4, 2) float32: where the quad corners sit in warped coordinates
    template: Any                   # the anchor GridResult (cells, neighbors, warped size)


class Tracker:
    def __init__(self, cfg: TrackingConfig = TRACKING_CFG) -> None:
        self.cfg = cfg
        self.paper = PaperTracker(cfg)
        self.sm = TrackingStateMachine(cfg)
        self.stab = TemporalStabilizer(cfg)
        self.stats = TrackerStats()
        self.events: List[str] = []          # human-readable events of the last update() call
        self._clear()

    # ------------------------------------------------------------------ state
    def _clear(self) -> None:
        self._frame: Optional[_Frame] = None
        self._cur_corners: Optional[np.ndarray] = None
        self._cur_H_w2o: Optional[np.ndarray] = None
        self._cur_H_o2w: Optional[np.ndarray] = None
        self._anchor_angle = 0.0
        self._swap_suspect = 0
        self._verify_left = 0
        self._last_motion = 0.0
        self._last_sharp = True

    def reset(self) -> None:
        """Full reset (the 'R' key): tracker, stabilizer and state machine. Statistics are kept."""
        self.paper.reset()
        self.stab.reset()
        self.sm.reset()
        self._clear()
        self.stats.resets += 1

    @property
    def state(self) -> S:
        return self.sm.state

    # ---------------------------------------------------------------- queries
    def needs_detection(self) -> bool:
        """T2 is needed in SEARCH/LOCK/LOST, when a re-anchor is due, or while a swap is being confirmed."""
        return self.sm.needs_detection() or self._swap_suspect > 0

    def needs_reading(self, packet: Any = None) -> bool:
        """T3 reading: in READ, plus a few verification readings in TRACK after a re-anchor.

        Always on a sharp frame of a steady paper (motion from the previous frame).
        """
        sharp = (packet.blur_score >= self.cfg.blur_threshold) if packet is not None else self._last_sharp
        if self.sm.state is S.READ:
            return self.sm.needs_reading(sharp, self._last_motion)
        return (self.sm.state is S.TRACK and self._verify_left > 0 and sharp
                and self._last_motion < self.cfg.stable_motion_px)

    # --------------------------------------------------------- grids for T3/T5
    def tracked_grid(self, packet: Any = None, *, map_cells: bool = True) -> Optional[Any]:
        """The anchor GridResult moved to the current pose (corners, matrices, cell centers).

        With a packet, `warped_grid` is re-rendered from that frame (use it as T3 input);
        without one the stale anchor image is kept.
        """
        f, H = self._frame, self._cur_H_w2o
        if f is None or H is None:
            return None
        t = f.template
        warped = getattr(t, "warped_grid", None)
        if packet is not None:
            size = ((warped.shape[1], warped.shape[0]) if warped is not None
                    else (f.cols * WARP_CELL_PX, f.rows * WARP_CELL_PX))
            warped = cv2.warpPerspective(packet.full_bgr, self._cur_H_o2w, size)
        cells = getattr(t, "cells", None)
        if map_cells and cells:
            flat = [c for row in t.cells for c in row]
            pts = np.array([c.center_warped for c in flat], np.float64).reshape(-1, 1, 2)
            it = iter(cv2.perspectiveTransform(pts, H).reshape(-1, 2))
            cells = [[self._move_cell(c, next(it)) for c in row] for row in t.cells]
        return dataclasses.replace(t, found=True, warped_grid=warped, cells=cells,
                                   corners_original=self._cur_corners.copy(),
                                   H_warped_to_original=H.copy(), H_original_to_warped=self._cur_H_o2w.copy())

    def reading_grid(self, packet: Any, *, map_cells: bool = True) -> Optional[Any]:
        """GridResult with a fresh warped image of THIS frame, built from the last tracked pose."""
        return self.tracked_grid(packet, map_cells=map_cells)

    @staticmethod
    def _move_cell(cell: Any, xy: np.ndarray) -> Any:
        new = (np.asarray(xy, np.float32) if isinstance(getattr(cell, "center_original", None), np.ndarray)
               else (float(xy[0]), float(xy[1])))
        if hasattr(cell, "_replace"):                       # NamedTuple
            return cell._replace(center_original=new)
        if dataclasses.is_dataclass(cell):
            return dataclasses.replace(cell, center_original=new)
        moved = copy.copy(cell)
        moved.center_original = new
        return moved

    # ----------------------------------------------------------------- update
    @property
    def grid_shape(self):
        return (self._frame.rows, self._frame.cols) if self._frame else None

    def update(self, packet: Any, grid: Any = None, letter_grid: Any = None, *, read_callback=None) -> TrackingResult:
        cfg, sm, st = self.cfg, self.sm, self.stats
        self.events = []
        st.frames += 1
        prev_state, wanted = sm.state, self.needs_detection()
        reading_active = prev_state is S.READ or (prev_state is S.TRACK and self._verify_left > 0)
        sharp = packet.blur_score >= cfg.blur_threshold

        # 1) LK tracking first: motion is measured before any re-anchor resets the reference.
        pose = self.paper.update(packet) if self.paper.is_active else None
        ok_pose = pose is not None and pose.valid
        motion = pose.motion_px if ok_pose else 0.0
        prev_H = self._cur_H_w2o
        if ok_pose:
            self._set_current(pose.corners_original, pose.H_warped_to_original, pose.H_original_to_warped)

        # 2) T2 result: define the frame (SEARCH/LOCK) or re-anchor (TRACK).
        anchored: Optional[bool] = None
        hit = False
        if grid is not None and wanted:
            st.t2_frames += 1
            if pose is not None and not pose.valid:
                anchored = False                              # tracking lost this frame: LOST wins
            else:
                anchored, hit = self._handle_detection(packet, grid)
        reanchored = bool(anchored) and prev_state is S.TRACK
        if anchored and prev_state in (S.SEARCH, S.LOST):
            st.anchors += 1
            self.events.append("anchor")

        swapped_t2 = False
        if hit:
            self._swap_suspect += 1
            st.swap_suspects += 1
            self.events.append(f"swap_suspect {self._swap_suspect}/{cfg.swap_confirm_frames}")
            swapped_t2 = self._swap_suspect >= cfg.swap_confirm_frames
        elif anchored:
            self._swap_suspect = 0
        if reanchored and self.stab.stable_grid is not None:
            self._verify_left = cfg.swap_confirm_frames      # verification readings (catches same-size swaps)

        # 3) Letter stabilizer.

        if (read_callback is not None and reading_active and ok_pose and sharp
                and motion < cfg.stable_motion_px and not hit and not anchored
                and self._swap_suspect == 0):
            letter_grid = read_callback()
        grid_changed = swapped_stab = False
        if letter_grid is not None and reading_active:
            res = self.stab.update(letter_grid, packet.blur_score, motion)
            st.reads += int(res.used)
            grid_changed, swapped_stab = res.grid_changed, res.paper_swapped
            if prev_state is S.TRACK:
                self._verify_left -= 1

        # 4) State machine.
        rotation = (_wrap(_angle(self._cur_corners) - self._anchor_angle)
                    if self._cur_corners is not None and self.paper.is_active else 0.0)
        tracking_ok, reason = None, ""
        if pose is not None:
            tracking_ok, reason = pose.valid, ("" if pose.valid else pose.reason)
        elif prev_state not in (S.SEARCH, S.LOST):
            tracking_ok, reason = False, "tracker_inactive"
        state = sm.step(Observation(
            anchored=anchored, tracking_ok=tracking_ok, tracking_reason=reason, motion_px=motion,
            is_sharp=sharp, rotation_deg=rotation, letters_ready=self.stab.ready,
            paper_swapped=swapped_stab or swapped_t2,
            needs_read=(prev_state is S.TRACK and self.stab.stable_grid is None)))

        if state is not prev_state:
            self.events.append(f"{prev_state.value}->{state.value} ({sm.reason})")
        if state is S.TRACK and prev_state is S.READ:
            self._verify_left = 0
        st.state_frames[state.value] += 1
        self._last_motion, self._last_sharp = motion, sharp

        if state is S.LOST:
            st.losses[sm.reason] += 1
            st.swaps += int(sm.reason == "paper_swapped")
            self.paper.reset()
            self.stab.reset()
            self._clear()
            return TrackingResult(state=state, needs_redetection=True, is_sharp=sharp,
                                  paper_swapped=(sm.reason == "paper_swapped"), message=sm.reason)

        # 5) Result.
        if self._cur_corners is None:                          # SEARCH: nothing anchored yet
            return TrackingResult(state=state, needs_redetection=True, is_sharp=sharp, message=sm.reason)
        if anchored:
            h_track = (self._cur_H_w2o @ np.linalg.inv(prev_H)) if prev_H is not None else np.eye(3)
        else:
            h_track = pose.H_track if ok_pose else None
        return TrackingResult(
            state=state, corners_original=self._cur_corners.copy(), H_track=h_track,
            H_warped_to_original=self._cur_H_w2o.copy(), H_original_to_warped=self._cur_H_o2w.copy(),
            tracked_points=pose.tracked_points if ok_pose else 0,
            reprojection_error=pose.reprojection_error if ok_pose else 0.0,
            paper_motion_px=motion, needs_redetection=self.needs_detection(),
            is_stable=ok_pose and motion < cfg.stable_motion_px, is_sharp=sharp,
            letters=self.stab.stable_grid, grid_changed=grid_changed, message=sm.reason)

    # --------------------------------------------------------------- internals
    def _set_current(self, corners: np.ndarray, H_w2o: np.ndarray, H_o2w: Optional[np.ndarray] = None) -> None:
        self._cur_corners = np.asarray(corners, np.float32).reshape(4, 2).copy()
        self._cur_H_w2o = np.asarray(H_w2o, np.float64).copy()
        self._cur_H_o2w = (np.asarray(H_o2w, np.float64).copy() if H_o2w is not None
                           else np.linalg.inv(self._cur_H_w2o))

    def _handle_detection(self, packet: Any, grid: Any) -> Tuple[bool, bool]:
        """Returns (anchored, swap_suspect_hit)."""
        if not getattr(grid, "found", False):
            self._swap_suspect = 0                            # T2 saw nothing (e.g. a hand): transient
            return False, False
        if self.sm.state in (S.SEARCH, S.LOST, S.LOCK) or self._frame is None:
            return self._define_frame(packet, grid), False
        return self._reanchor(packet, grid)

    def _define_frame(self, packet: Any, grid: Any) -> bool:
        """SEARCH / LOCK: T2's grid defines the warped coordinate frame (no letters exist yet)."""
        if not self.paper.initialize(packet, grid):
            return False
        corners = np.asarray(grid.corners_original, np.float32).reshape(4, 2)
        A = np.asarray(grid.H_warped_to_original, np.float64)
        try:
            w = cv2.perspectiveTransform(corners.reshape(-1, 1, 2).astype(np.float64), np.linalg.inv(A))
        except np.linalg.LinAlgError:
            return False
        self._frame = _Frame(int(grid.rows), int(grid.cols), w.reshape(4, 2).astype(np.float32), grid)
        self._set_current(corners, A, getattr(grid, "H_original_to_warped", None))
        self._anchor_angle = _angle(corners)
        return True

    def _reanchor(self, packet: Any, grid: Any) -> Tuple[bool, bool]:
        """TRACK: cancel LK drift with a fresh T2 detection, keeping the original warped frame."""
        f, cur = self._frame, self._cur_corners
        t2 = np.asarray(grid.corners_original, np.float32).reshape(4, 2)
        costs = [float(np.linalg.norm(np.roll(t2, -s, axis=0) - cur, axis=1).mean()) for s in range(4)]
        shift = int(np.argmin(costs))                         # quarter-turns between T2's order and the tracked one
        aligned = np.roll(t2, -shift, axis=0)
        edge = float(np.linalg.norm(np.roll(cur, -1, axis=0) - cur, axis=1).mean())
        expect = (f.rows, f.cols) if shift % 2 == 0 else (f.cols, f.rows)
        dims_ok = not (grid.rows and grid.cols) or (int(grid.rows), int(grid.cols)) == expect
        if costs[shift] > max(_ANCHOR_MIN_DIST_PX, _ANCHOR_MAX_DIST_FRAC * edge) or not dims_ok:
            return False, True                                # disagrees with the tracked sheet
        H = cv2.getPerspectiveTransform(f.warped_corners, aligned).astype(np.float64)
        H /= H[2, 2]
        anchor = dataclasses.replace(grid, corners_original=aligned, H_warped_to_original=H,
                                     H_original_to_warped=np.linalg.inv(H), rows=f.rows, cols=f.cols)
        if not self.paper.initialize(packet, anchor):
            return False, False
        rot = _wrap(_angle(cur) - self._anchor_angle)
        self._set_current(aligned, H)
        self._anchor_angle = _angle(aligned)
        self.stats.reanchors += 1
        self.stats.drift_px.append(costs[shift])
        self.events.append(f"reanchor drift={costs[shift]:.1f}px shift={shift} rot={rot:.0f}deg")
        return True, False
