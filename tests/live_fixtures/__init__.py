"""Synthetic Live events shared by every Live test. No real speech or screens.

    from live_fixtures import FakeClock, load
    events = load()          # contract objects, in delivery order
"""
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


def load(path=CORRECTION):
    return [load_event(line) for line in Path(path).read_text().splitlines()]
