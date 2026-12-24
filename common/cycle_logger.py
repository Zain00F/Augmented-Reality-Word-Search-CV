from __future__ import annotations

from datetime import datetime
from collections import deque
from pathlib import Path
import statistics
from typing import Optional, Sequence

from common.config import BASE_DIR
from common.models import FramePacket, LetterGrid, RenderStats, StageTimings, TrackerState, TrackingResult, WordResult


class CycleLogger:
    """Buffered per-cycle file logger for T1-T5 timings, tracker telemetry, and T3 readings (zero terminal output)."""

    def __init__(self, log_path: Optional[str | Path] = None, enabled: bool = True, verbose: bool = False) -> None:
        self.enabled = enabled
        self.verbose = verbose
        if log_path is None:
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            self.path = BASE_DIR / "logs" / f"cycle_{stamp}.log"
        else:
            self.path = Path(log_path)

        self._fh = None
        self._frame_idx = 0
        self._last_state = ""
        self._t1_vals = deque(maxlen=10000)
        self._t2_vals = deque(maxlen=10000)
        self._t3_vals = deque(maxlen=10000)
        self._t4_vals = deque(maxlen=10000)
        self._t5_vals = deque(maxlen=10000)
        self._tot_vals = deque(maxlen=10000)
        self._fps_vals = deque(maxlen=10000)
        self._state_counts: dict[str, int] = {}
        self._t3_read_count = 0
        self._t2_count = 0
        self._worker_vals = deque(maxlen=10000)
        self._last_words_summary = ""
        self._t2_in_track = 0

    def __enter__(self) -> CycleLogger:
        if not self.enabled:
            return self
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._fh = self.path.open("w", encoding="utf-8", buffering=65536)
        self._fh.write(f"# AR Word Search Cycle Log | started={datetime.now().isoformat(timespec='seconds')}\n")
        self._fh.write(
            "frame | state  | fps_i | fps_m |  t1   |  t2   |  t3   |  t4   |  t5   | total | "
            "blur  | grid  | pts | err  | mot  | cache | occ% | found | msg | OCR status and worker duration\n"
        )
        self._fh.write("-" * 138 + "\n")
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def log_header_info(self, source: str, words: Sequence[str], mirror: bool, debug: bool) -> None:
        if not self._fh:
            return
        self._fh.write(
            f"# config | source={source} | words={len(words)} ({', '.join(words)}) | "
            f"mirror={mirror} | debug={debug}\n"
        )

    def log_cycle(
        self,
        *,
        state: TrackerState | str,
        timings: StageTimings,
        fps_inst: float,
        fps_med: float,
        packet: Optional[FramePacket],
        tracking: Optional[TrackingResult],
        stats: Optional[RenderStats],
        word_results: Sequence[WordResult],
        grid_shape: Optional[tuple[int, int]] = None,
        raw_t3_grid: Optional[LetterGrid] = None,
        grid_changed: bool = False,
        t2_ran: bool | None = None,
        worker_ms: float | None = None,
        worker_state: str = "",
    ) -> None:
        if not self._fh:
            return

        self._frame_idx += 1
        st = state.value if isinstance(state, TrackerState) else str(state)
        self._state_counts[st] = self._state_counts.get(st, 0) + 1

        self._t1_vals.append(timings.t1_ms)
        if (t2_ran if t2_ran is not None else timings.t2_ms > 0.5):
            self._t2_count += 1
            self._t2_vals.append(timings.t2_ms)
            if st in ("LOCK", "READ", "TRACK"):
                self._t2_in_track += 1
        if worker_ms is not None:
            self._worker_vals.append(worker_ms)
        if timings.t3_ms > 0.5 or grid_changed:
            self._t3_vals.append(timings.t3_ms)
        self._t4_vals.append(timings.t4_ms)
        self._t5_vals.append(timings.t5_ms)
        self._tot_vals.append(timings.total_ms)
        if fps_inst > 0.0:
            self._fps_vals.append(fps_inst)

        blur = packet.blur_score if packet is not None else 0.0
        g_str = f"{grid_shape[0]}x{grid_shape[1]}" if grid_shape is not None else "-"
        pts = tracking.tracked_points if tracking is not None else 0
        err = tracking.reprojection_error if tracking is not None else 0.0
        mot = tracking.paper_motion_px if tracking is not None else 0.0
        msg = (tracking.message or "").replace("\n", " ") if tracking is not None else ""
        cache = "HIT" if (stats is not None and stats.overlay_cache_hit) else "MISS"
        occ_pct = 100.0 * stats.occluded_ratio if stats is not None else 0.0

        found = [w for w in word_results if w.found]
        found_str = f"{len(found)}/{len(word_results)}"

        self._fh.write(
            f"{self._frame_idx:5d} | {st:6s} | {fps_inst:5.1f} | {fps_med:5.1f} | "
            f"{timings.t1_ms:5.1f} | {timings.t2_ms:5.1f} | {timings.t3_ms:5.1f} | "
            f"{timings.t4_ms:5.1f} | {timings.t5_ms:5.1f} | {timings.total_ms:5.1f} | "
            f"{blur:5.0f} | {g_str:5s} | {pts:3d} | {err:4.2f} | {mot:4.1f} | "
            f"{cache:5s} | {occ_pct:4.0f} | {found_str:5s} | {msg} | OCR={worker_state} worker_ms={worker_ms} frame_interval_ms={timings.frame_interval_ms:.2f}\n"
        )

        # Log T3 raw reading whenever T3 executed on this frame
        if raw_t3_grid is not None:
            self._t3_read_count += 1
            if self.verbose:
                self._write_letter_grid("T3_READ", raw_t3_grid)

        # Log stabilized grid + word search results when grid_changed or first single-image solve
        if grid_changed:
            stab = tracking.letters if tracking is not None else None
            if stab is not None:
                self._write_letter_grid("T4_STABILIZED", stab)
            self._write_word_results(word_results)

        # Periodic flush (every 60 frames, on state change, or on T3 read) to avoid per-frame disk stalls
        if self._frame_idx % 120 == 0:
            self._fh.flush()
            self._last_state = st

    def log_event(self, event: str) -> None:
        if not self._fh:
            return
        self._fh.write(f"  [EVENT frame={self._frame_idx}] {event}\n")
        self._fh.flush()

    def _write_letter_grid(self, tag: str, lg: LetterGrid) -> None:
        if not self._fh or not lg.letters:
            return
        rows = len(lg.letters)
        cols = len(lg.letters[0]) if rows else 0
        confs = [float(lg.confidence[r][c]) for r in range(rows) for c in range(cols)] if lg.confidence else []
        mean_c = (sum(confs) / len(confs)) if confs else 0.0
        weak = sum(
            1
            for r in range(rows)
            for c in range(cols)
            if lg.letters[r][c] == "?" or (lg.confidence and float(lg.confidence[r][c]) < 0.55)
        )
        self._fh.write(
            f"  [{tag}] {rows}x{cols} orient={int(lg.orientation) * 90}deg "
            f"mean_conf={mean_c:.3f} weak_cells={weak}\n"
        )
        for r, row in enumerate(lg.letters):
            self._fh.write(f"    r{r:02d}: {' '.join(row)}\n")

    def _write_word_results(self, word_results: Sequence[WordResult]) -> None:
        if not self._fh:
            return
        found_items = []
        missing_items = []
        for w in word_results:
            if w.found:
                end = w.path[-1] if w.path else w.start_cell
                flag = "?" if w.uncertain else ""
                found_items.append(
                    f"{w.word}{flag}({w.start_cell}->{end})"
                )
            else:
                missing_items.append(w.word)
        summary = (
            f"FOUND({len(found_items)}/{len(word_results)}): {', '.join(found_items) or '-'} | "
            f"MISSING({len(missing_items)}): {', '.join(missing_items) or '-'}"
        )
        self._last_words_summary = summary
        self._fh.write(f"  [WORDS] {summary}\n")

    @staticmethod
    def _stats_line(name: str, vals: list[float]) -> str:
        if not vals:
            return f"  {name:8s}: n=0"
        s = sorted(vals)
        p50 = statistics.median(s)
        p95 = s[min(len(s) - 1, int(0.95 * (len(s) - 1)))]
        return f"  {name:8s}: n={len(s):4d} | med={p50:6.2f} ms | p95={p95:6.2f} ms | max={s[-1]:6.2f} ms"

    def close(self) -> None:
        if not self._fh:
            return
        self._fh.write("\n" + "=" * 80 + "\n")
        self._fh.write(f"SUMMARY | frames={self._frame_idx} | t3_reads={self._t3_read_count}\n")
        if self._fps_vals:
            s_fps = sorted(self._fps_vals)
            p50_fps = statistics.median(s_fps)
            p05_fps = s_fps[max(0, int(0.05 * (len(s_fps) - 1)))]
            below_15 = sum(1 for v in s_fps if v < 15.0)
            self._fh.write(
                f"  FPS     : med={p50_fps:5.1f} | p05={p05_fps:5.1f} | min={s_fps[0]:5.1f} | "
                f"frames<15fps={below_15}/{len(s_fps)} ({100.0 * below_15 / len(s_fps):.1f}%)\n"
            )
        self._fh.write(self._stats_line("T1", self._t1_vals) + "\n")
        self._fh.write(self._stats_line("T2(runs)", self._t2_vals) + "\n")
        self._fh.write(self._stats_line("T3(main)", self._t3_vals) + "\n")
        self._fh.write(self._stats_line("T3(worker)", self._worker_vals) + "\n")
        self._fh.write(f"  T2 attempts={self._t2_count}; timing percentiles use latest 10000 samples per metric\n")
        active_frames = (
            self._state_counts.get("LOCK", 0)
            + self._state_counts.get("READ", 0)
            + self._state_counts.get("TRACK", 0)
        )
        overall_pct = 100.0 * self._t2_count / max(self._frame_idx, 1)
        active_pct = 100.0 * self._t2_in_track / max(active_frames, 1)
        self._fh.write(
            f"  T2 ratio: overall={self._t2_count}/{self._frame_idx} ({overall_pct:.1f}%) | "
            f"while tracking={self._t2_in_track}/{active_frames} ({active_pct:.1f}%)\n"
        )
        
        self._fh.write(self._stats_line("T4", self._t4_vals) + "\n")
        self._fh.write(self._stats_line("T5", self._t5_vals) + "\n")
        self._fh.write(self._stats_line("TOTAL", self._tot_vals) + "\n")
        if self._state_counts:
            st_str = ", ".join(f"{k}={v}" for k, v in sorted(self._state_counts.items()))
            self._fh.write(f"  STATES  : {st_str}\n")
        if self._last_words_summary:
            self._fh.write(f"  FINAL   : {self._last_words_summary}\n")
        self._fh.write("=" * 80 + "\n")
        self._fh.flush()
        self._fh.close()
        self._fh = None
