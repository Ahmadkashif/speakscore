"""Score a clip, and find the scored training clips that sound most like it.

What it is: the chosen model fitted without the clip's speaker, plus the
nearest training clips by timing and melody, not by voice.
Why it exists: a student can argue with a number. Hearing an answer that
experts gave the same score is easier to accept, or to reject.
Deck slides: "Watch it run", "Why that score".
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from p06_baselines import fluency, tables, zoo
from p06_baselines.features import CONFIGS, clip_vector


@dataclass
class Neighbour:
    row: int
    distance: float
    score: float


class Scorer:
    """Fitted on every speaker except the ones given."""

    def __init__(self, model: str, params: dict, leave_out: tuple[str, ...] = (), speakers: str = "adults") -> None:
        self.sound, self.timing = tables.load("fluency", speakers), tables.load("fluency", speakers, "timing")
        self.rows = np.flatnonzero(~np.isin(self.sound.group, leave_out))
        self.model = zoo.make(model, params, regress=True).fit(self.sound.x[self.rows], self.sound.y[self.rows])
        seen = self.timing.x[self.rows]
        self.mean, self.spread = seen.mean(axis=0), np.maximum(seen.std(axis=0), 1e-9)

    def score(self, sound: np.ndarray) -> float:
        return float(self.model.predict(sound[None])[0])

    # [S6] nearest by rate, pauses and melody
    def nearest(self, timing: np.ndarray, count: int = 3) -> list[Neighbour]:
        """At most one clip per speaker, so three neighbours are three people."""
        z = (self.timing.x[self.rows] - timing) / self.spread
        gaps, found, seen = np.sqrt(np.mean(z ** 2, axis=1)), [], set()
        for i in np.argsort(gaps, kind="stable"):
            row = int(self.rows[i])
            if self.sound.group[row] in seen:
                continue
            seen.add(self.sound.group[row])
            found.append(Neighbour(row, float(gaps[i]), float(self.sound.y[row])))
            if len(found) == count:
                break
        return found


def vectors_for(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(all sound features, timing features) of a 16 kHz waveform."""
    timing = np.array([*fluency.timing(x).values(), *fluency.melody(x).values()], dtype=np.float32).astype(np.float64)
    return np.concatenate([timing, clip_vector(x, CONFIGS["speech"])]), timing
