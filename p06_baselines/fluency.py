"""What fluent reading sounds like, as fourteen numbers: rate, pauses, pitch and level.

What it is: a loudness track splits the clip into speech and pauses. Peaks in
that track stand in for syllables. A pitch track gives the melody's spread.
Why it exists in a voice agent: the expert's guide scores pauses and
stammering, so these features can be shown to a student and explained.

The median pitch is left out on purpose: it says who is speaking, not how well.
Deck slide: "What fluency sounds like".
"""
from __future__ import annotations

import re
from functools import lru_cache

import numpy as np
from scipy.signal import find_peaks

from p01_phoneline.stft import frame
from p06_baselines import DATA_DIR

RATE_HZ = 16_000
WINDOW, HOP = 400, 160                      # 25 ms and 10 ms
FRAME_S = HOP / RATE_HZ
SPEECH_SHARE = 0.40                         # of the way from the quiet level to the loud level, in dB
MIN_PAUSE_S = 0.15
MIN_SPEECH_S = 0.05
SMOOTH_FRAMES = 7
SYLLABLE_GAP_S = 0.10
SYLLABLE_PROMINENCE_DB = 2.0
PITCH_RANGE_HZ = (65.0, 500.0)

TIMING = ("clip s", "speaking s", "syllables per s", "syllables per s of speech", "pause share", "pauses",
          "mean pause s", "longest pause s", "pauses per s", "mean run s")
MELODY = ("pitch spread semitones", "pitch range semitones", "voiced share", "level spread dB")
TEXT = ("words", "words per s", "expected syllables per s", "found per expected syllable")


def level_db(x: np.ndarray) -> np.ndarray:
    """Loudness every 10 ms, smoothed over 70 ms."""
    power = np.mean(frame(np.pad(x, WINDOW // 2), WINDOW, HOP) ** 2, axis=1)
    smooth = np.convolve(power, np.ones(SMOOTH_FRAMES) / SMOOTH_FRAMES, mode="same")
    return 10.0 * np.log10(np.maximum(smooth, 1e-10))


def runs(mask: np.ndarray) -> list[tuple[int, int, bool]]:
    """[(start, stop, value)] of equal neighbours."""
    edges = np.flatnonzero(np.diff(mask.astype(int))) + 1
    bounds = [0, *edges.tolist(), len(mask)]
    return [(a, b, bool(mask[a])) for a, b in zip(bounds[:-1], bounds[1:])]


# [S6] speech or pause, every 10 ms
def speech_mask(level: np.ndarray) -> np.ndarray:
    """True where somebody speaks. Gaps under 150 ms are closed, blips under 50 ms dropped."""
    quiet, loud = np.percentile(level, [5, 95])
    mask = level > quiet + SPEECH_SHARE * (loud - quiet)
    for value, shortest_s in ((False, MIN_PAUSE_S), (True, MIN_SPEECH_S)):
        for start, stop, now in runs(mask):
            inside = start > 0 and stop < len(mask)
            if now == value and inside and (stop - start) * FRAME_S < shortest_s:
                mask[start:stop] = not value
    return mask


def syllable_peaks(level: np.ndarray, mask: np.ndarray) -> np.ndarray:
    peaks, _ = find_peaks(level, distance=int(SYLLABLE_GAP_S / FRAME_S), prominence=SYLLABLE_PROMINENCE_DB)
    return peaks[mask[peaks]]


# [S6] ten timing numbers
def timing(x: np.ndarray) -> dict[str, float]:
    level = level_db(x)
    mask = speech_mask(level)
    spoken = np.flatnonzero(mask)
    first, last = (spoken[0], spoken[-1] + 1) if len(spoken) else (0, len(mask))
    inside = runs(mask[first:last])
    pauses = [(b - a) * FRAME_S for a, b, speech in inside if not speech]
    talk = [(b - a) * FRAME_S for a, b, speech in inside if speech]
    span, syllables = (last - first) * FRAME_S, len(syllable_peaks(level, mask))
    values = (len(x) / RATE_HZ, span, syllables / span, syllables / max(sum(talk), FRAME_S), sum(pauses) / span,
              len(pauses), np.mean(pauses) if pauses else 0.0, max(pauses, default=0.0), len(pauses) / span,
              np.mean(talk) if talk else 0.0)
    return dict(zip(TIMING, map(float, values)))


def melody(x: np.ndarray) -> dict[str, float]:
    """Spread of pitch in semitones, so high and low voices are compared fairly."""
    import librosa

    pitch, voiced, _ = librosa.pyin(x, fmin=PITCH_RANGE_HZ[0], fmax=PITCH_RANGE_HZ[1], sr=RATE_HZ,
                                    frame_length=1024, hop_length=HOP)
    level = level_db(x)
    speech_level = level[speech_mask(level)]
    semitones = 12.0 * np.log2(pitch[voiced]) if voiced.any() else np.zeros(1)
    low, high = np.percentile(semitones, [5, 95])
    return dict(zip(MELODY, map(float, (semitones.std(), high - low, voiced.mean(),
                                        speech_level.std() if len(speech_level) else 0.0))))


@lru_cache(maxsize=1)
def syllable_dictionary() -> dict[str, int]:
    """CMUdict word -> syllables: one per vowel sound, and vowel sounds end in a stress digit."""
    counts = {}
    for line in (DATA_DIR / "text" / "cmudict.dict").read_text().splitlines():
        word, *phones = line.split("#")[0].split()
        counts.setdefault(word, sum(p[-1].isdigit() for p in phones))
    return counts


def expected_syllables(text: str) -> int:
    known, total = syllable_dictionary(), 0
    for word in text.lower().split():
        total += known.get(word) or max(1, len(re.findall(r"[aeiouy]+", word)))
    return total


def with_text(timings: dict[str, float], text: str) -> dict[str, float]:
    """Rates that need the sentence. A read-aloud exercise knows it, free speech does not."""
    span, words, expected = timings["speaking s"], len(text.split()), expected_syllables(text)
    return dict(zip(TEXT, map(float, (words, words / span, expected / span,
                                      timings["syllables per s"] * span / expected))))
