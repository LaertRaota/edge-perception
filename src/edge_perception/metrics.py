import csv
import time
from contextlib import contextmanager

import numpy as np


class StageTimer:
    """Per-frame latency of pipeline stages, in milliseconds."""

    def __init__(self, warmup: int = 10, clock=time.perf_counter):
        self.warmup = warmup
        self._clock = clock
        self.frames: list[dict[str, float]] = []
        self._current: dict[str, float] = {}
        self._frame_start: float | None = None

    def start_frame(self) -> None:
        self._frame_start = self._clock()
        self._current = {}

    @contextmanager
    def stage(self, name: str):
        start = self._clock()
        try:
            yield
        finally:
            self._current[name] = (self._clock() - start) * 1000

    def end_frame(self) -> None:
        if self._frame_start is None:
            raise RuntimeError("end_frame() called before start_frame()")
        total = (self._clock() - self._frame_start) * 1000
        self._current["total"] = total
        self.frames.append(self._current)
        self._current = {}
        self._frame_start = None

    def summary(self) -> dict[str, dict[str, float]]:
        kept = self.frames[self.warmup:]
        if not kept:
            raise ValueError("no frames left after warmup")
        keys = list(dict.fromkeys(k for frame in kept for k in frame))
        result = {}
        for key in keys:
            values = np.asarray([frame[key] for frame in kept if key in frame])
            result[key] = {
                "mean": float(values.mean()),
                "p95": float(np.percentile(values, 95)),
                "max": float(values.max()),
            }
        return result

    def to_csv(self, path: str) -> None:
        keys = list(dict.fromkeys(k for row in self.frames for k in row))
        with open(path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames = ["frame", *keys])
            writer.writeheader()
            for i, row in enumerate(self.frames):
                writer.writerow({"frame": i, **row})