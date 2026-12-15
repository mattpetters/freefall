"""Energy VAD with adaptive noise floor and hangover. Pure Python."""
from __future__ import annotations

import array
import math
from dataclasses import dataclass, field


def rms_dbfs(pcm: bytes) -> float:
    s = array.array("h")
    s.frombytes(pcm[: len(pcm) // 2 * 2])
    if not s:
        return -120.0
    acc = sum(x * x for x in s) / len(s)
    if acc <= 0:
        return -120.0
    return 20 * math.log10(math.sqrt(acc) / 32768.0)


@dataclass
class VADEvent:
    kind: str  # start | speech | end
    pcm: bytes = b""  # pre-roll (start), whole utterance so far (speech) or final (end)
    t: float = 0.0  # seconds since stream start
    voiced: bool = False  # speech: this chunk was above the threshold
    silent_ms: float = 0.0  # start: quiet pre-roll. speech | end: quiet since the last voiced chunk
    reason: str = ""  # end: silence | limit (still talking at max_utterance_s) | flush


@dataclass
class EnergyVAD:
    rate: int = 16000
    margin_db: float = 12.0  # above the noise floor
    min_db: float = -45.0  # absolute floor for speech
    start_ms: int = 90  # speech needed to open
    hangover_ms: int = 500  # silence needed to close
    max_utterance_s: float = 20.0
    noise_db: float = -60.0
    _voiced_ms: float = 0
    _silent_ms: float = 0
    _active: bool = False
    _buf: bytearray = field(default_factory=bytearray)
    _pre: list[bytes] = field(default_factory=list)
    _t: float = 0.0

    def feed(self, pcm: bytes) -> list[VADEvent]:
        ms = len(pcm) // 2 * 1000 / self.rate
        self._t += ms / 1000
        db = rms_dbfs(pcm)
        voiced = db > max(self.min_db, self.noise_db + self.margin_db)
        if not voiced and not self._active:
            self.noise_db = 0.95 * self.noise_db + 0.05 * db
        out: list[VADEvent] = []
        if not self._active:
            self._pre = (self._pre + [pcm])[-10:]
            self._voiced_ms = self._voiced_ms + ms if voiced else 0
            if self._voiced_ms >= self.start_ms:
                self._active = True
                self._silent_ms = 0
                self._buf = bytearray(b"".join(self._pre))
                out.append(VADEvent("start", bytes(self._buf), self._t, True,
                                    max(0.0, len(self._buf) // 2 * 1000 / self.rate - self._voiced_ms)))
            return out
        self._buf.extend(pcm)
        self._silent_ms = 0 if voiced else self._silent_ms + ms
        out.append(VADEvent("speech", bytes(self._buf), self._t, voiced, self._silent_ms))
        quiet = self._silent_ms >= self.hangover_ms
        if quiet or len(self._buf) / 2 / self.rate >= self.max_utterance_s:
            out.append(VADEvent("end", bytes(self._buf), self._t, voiced, self._silent_ms,
                                "silence" if quiet else "limit"))
            self.reset()
        return out

    def reset(self) -> None:
        """Forget the open utterance. The learned noise floor stays."""
        self._active = False
        self._voiced_ms = self._silent_ms = 0
        self._buf = bytearray()
        self._pre = []

    def resume(self) -> None:
        """Start a new utterance now, without waiting for an onset: the speaker was cut midway."""
        self.reset()
        self._active = True

    def absorb(self, pcm: bytes) -> None:
        """The open utterance was noise: raise the floor to its level, so only
        something clearly louder opens the next one. Quiet lowers it again."""
        self.noise_db = max(self.noise_db, rms_dbfs(pcm[-self.rate * 2:]))
        self.reset()

    def flush(self) -> list[VADEvent]:
        if self._active and self._buf:
            pcm, silent = bytes(self._buf), self._silent_ms
            self.reset()
            return [VADEvent("end", pcm, self._t, silent_ms=silent, reason="flush")]
        return []
