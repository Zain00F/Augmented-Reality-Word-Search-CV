"""Single-flight recognition; no unbounded queue or stale result publication."""
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter


class ReadScheduler:
    def __init__(self, analyze, *, asynchronous=True, interval=0.15, frame_interval=1, max_age=1.5):
        self.analyze = analyze
        self.interval = interval
        self.frame_interval = frame_interval
        self.max_age = max_age
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix='t3') if asynchronous else None
        self.future = None
        self.generation = 0
        self.last_started = float('-inf')
        self.last_frame = -10**9
        self.begin_frame()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.invalidate()
        if self.pool:
            self.pool.shutdown(wait=True, cancel_futures=True)

    def begin_frame(self):
        self.main_ms = 0.0
        self.completed_ms = None
        self.completed_grid = None
        self.status = 'busy' if self.future is not None else 'idle'

    def invalidate(self):
        # Running native calls cannot be interrupted. Discard results by generation.
        if self.future is not None:
            self.generation += 1
            if self.future.cancel() or self.future.done():
                self.future = None
        self.last_started = float('-inf')
        self.last_frame = -10**9

    def _run(self, grid):
        start = perf_counter()
        output = self.analyze(grid)
        return (output[0] if output is not None else None), (perf_counter() - start) * 1000

    def step(self, frame_id, grid_factory):
        start = perf_counter()
        try:
            return self._step(frame_id, grid_factory, start)
        finally:
            self.main_ms += (perf_counter() - start) * 1000

    def _step(self, frame_id, grid_factory, now):
        # Consume at most one finished reading; do not start another on the same frame.
        if self.future is not None:
            if not self.future.done():
                self.status = 'busy'
                return None
            future, self.future = self.future, None
            grid, ms = future.result()  # surface real errors, rather than silently hiding them
            self.completed_ms = ms
            if self.job_generation != self.generation or now - self.job_started > self.max_age:
                self.status = 'discarded'
                return None
            self.completed_grid = grid
            self.status = 'complete' if grid is not None else 'empty'
            return grid
        if now - self.last_started < self.interval or frame_id - self.last_frame < self.frame_interval:
            self.status = 'cooldown'
            return None
        grid = grid_factory()  # fresh, private warp; avoid building it on skipped frames
        if grid is None:
            self.status = 'no-grid'
            return None
        self.last_started, self.last_frame = now, frame_id
        if self.pool is None:
            self.completed_grid, self.completed_ms = self._run(grid)
            self.status = 'complete' if self.completed_grid is not None else 'empty'
            return self.completed_grid
        self.job_generation, self.job_started = self.generation, now
        self.future = self.pool.submit(self._run, grid)
        self.status = 'submitted'
        return None
