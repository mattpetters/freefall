"""Synthetic Live events shared by every Live test. No real speech or screens.

    from live_fixtures import FakeClock, load
    events = load()          # contract objects, in delivery order
"""
import asyncio
import time
from pathlib import Path

from freefall.live.contracts import load_event

HERE = Path(__file__).parent
CORRECTION = HERE / "correction_v1.jsonl"
CORRECTION_TRACE = HERE / "correction_v1.trace.jsonl"


class FakeClock:
    """Session clock that moves only when told to, and never backwards."""

    def __init__(self, us=0):
        self.us = us

    def now_us(self):
        return self.us

    def advance(self, us):
        self.set(self.us + us)

    def set(self, us):
        if us < self.us:
            raise ValueError("a monotonic clock cannot go back")
        self.us = us


class IdleLoop(asyncio.SelectorEventLoop):
    """An event loop on a clock that stands still while code runs, and jumps to the next timer when
    nothing is left to do. So a test that sleeps has the same timing on a busy machine, and is fast.
    Not for real sockets or threads: the clock would not wait for them."""

    def __init__(self):
        super().__init__()
        self.now = time.monotonic()
        select = self._selector.select

        def jump(timeout=None):
            ready = select(0 if timeout else timeout)
            if timeout and not ready:
                self.now += timeout
            return ready
        self._selector.select = jump

    def time(self):
        return self.now

    def busy(self, seconds):
        """`time.sleep`: the code blocks the loop for this long."""
        self.now += seconds


def run_idle(monkeypatch, main, limit=40):
    """`asyncio.run`, with `time.monotonic` and `time.sleep` on the clock of an IdleLoop."""
    with asyncio.Runner(loop_factory=IdleLoop) as runner, monkeypatch.context() as patch:
        patch.setattr(time, "monotonic", runner.get_loop().time)
        patch.setattr(time, "sleep", runner.get_loop().busy)
        return runner.run(asyncio.wait_for(main, limit))


def load(path=CORRECTION):
    return [load_event(line) for line in Path(path).read_text().splitlines()]
