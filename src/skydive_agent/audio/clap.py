"""Hears a clap: a sharp bang over the whole range of pitches that is gone again at once, out of quiet and back into quiet."""
from __future__ import annotations

import numpy as np

HOP = 160  # 10 ms at 16 kHz
RISE_DB, LOUD_DB, FALL_DB = 18.0, -36.0, 12.0
FALL_HOPS = 12  # by then it must be that much quieter
QUIET_HOPS = 10  # before it; speech is not quiet that long before a loud sound
PAIR_S = (0.12, 0.7)  # two claps this far apart are a double clap
HIGH_SHARE = 0.25  # of the energy above 2 kHz; a thump on the table has nearly none


class ClapDetector:
    """feed() takes 16 kHz mono PCM16 and returns "clap" and "double clap" as they are heard."""

    def __init__(self) -> None:
        self.rest = np.zeros(0, np.float32)
        self.db: list[float] = [-90.0] * (QUIET_HOPS + 2)
        self.n = 0
        self.bang: tuple[int, float, float] | None = None  # (hop, loudness, share of high pitches)
        self.last = -(10**6)

    def feed(self, pcm: bytes) -> list[str]:
        x = np.concatenate([self.rest, np.frombuffer(pcm, "<i2").astype(np.float32) / 32768])
        out: list[str] = []
        whole = len(x) // HOP * HOP
        self.rest = x[whole:]
        for hop in x[:whole].reshape(-1, HOP):
            self.n += 1
            db = 10 * float(np.log10(np.mean(hop * hop) + 1e-9))
            if self.bang is None:
                floor = max(self.db[-QUIET_HOPS - 1 : -1])
                if db > LOUD_DB and db - floor > RISE_DB:
                    self.bang = (self.n, db, self._high(hop))
            else:
                at, peak, high = self.bang
                if self.n - at <= 2 and db > peak:  # the bang itself may stretch over two pieces
                    self.bang = (at, db, max(high, self._high(hop)))
                elif self.n - at >= FALL_HOPS:
                    self.bang = None
                    if max(db, *self.db[-2:]) < peak - FALL_DB and high > HIGH_SHARE:
                        gap = (at - self.last) * HOP / 16000
                        double = PAIR_S[0] <= gap <= PAIR_S[1]
                        self.last = -(10**6) if double else at
                        out.append("double clap" if double else "clap")
                        # what is still ringing must not count as noise before the next clap
                        self.db = [min(d, peak - RISE_DB - 3) for d in self.db]
            self.db = [*self.db[-QUIET_HOPS - 1 :], db]
        return out

    @staticmethod
    def _high(hop: np.ndarray) -> float:
        p = np.abs(np.fft.rfft(hop * np.hanning(HOP))) ** 2
        return float(p[20:].sum() / (p.sum() + 1e-12))
