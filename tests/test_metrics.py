import numpy as np
import pytest

from edge_perception.metrics import StageTimer


class FakeClock:
    """Returns preset times, one per call (in seconds)."""

    def __init__(self, ticks):
        self._ticks = iter(ticks)

    def __call__(self):
        return next(self._ticks)


def test_stage_and_total_in_ms():
    # clock calls: start_frame, stage start, stage end, end_frame
    clock = FakeClock([0.000, 0.001, 0.006, 0.010])
    timer = StageTimer(warmup=0, clock=clock)

    timer.start_frame()
    with timer.stage("track"):
        pass
    timer.end_frame()

    assert timer.frames[0]["track"] == pytest.approx(5.0)
    assert timer.frames[0]["total"] == pytest.approx(10.0)


def test_warmup_frames_are_excluded():
    timer = StageTimer(warmup=2)
    timer.frames = [{"total": 100.0}, {"total": 100.0}] + [{"total": 10.0}] * 10

    assert timer.summary()["total"]["mean"] == pytest.approx(10.0)


def test_p95_matches_numpy():
    timer = StageTimer(warmup=0)
    values = [float(v) for v in range(1, 101)]
    timer.frames = [{"total": v} for v in values]

    assert timer.summary()["total"]["p95"] == pytest.approx(np.percentile(values, 95))


def test_to_csv(tmp_path):
    timer = StageTimer(warmup=0)
    timer.frames = [{"read": 1.0, "total": 2.0}, {"read": 1.5, "total": 3.0}]
    path = tmp_path / "latency.csv"

    timer.to_csv(str(path))

    lines = path.read_text(encoding="utf-8").splitlines()
    assert lines[0] == "frame,read,total"
    assert len(lines) == 3


def test_end_frame_without_start_raises():
    timer = StageTimer(clock=FakeClock([0.0, 0.005]))
    timer.start_frame()
    timer.end_frame()
    with pytest.raises(RuntimeError, match="before start_frame"):
        timer.end_frame()
