"""An invented signal with known syllables, pauses and pitch gives them back."""
import numpy as np
import pytest

from p06_baselines import fluency

RATE = fluency.RATE_HZ


def syllable(pitch_hz: float = 150.0, seconds: float = 0.2) -> np.ndarray:
    t = np.arange(int(seconds * RATE)) / RATE
    tone = sum(np.sin(2 * np.pi * pitch_hz * k * t) / k for k in range(1, 6))
    return 0.2 * tone * np.hanning(len(t))


def quiet(seconds: float) -> np.ndarray:
    return 1e-4 * np.random.default_rng(0).normal(size=int(seconds * RATE))


def speech(phrases=(5, 5, 5), pause_s=0.6, pitch=lambda i: 150.0) -> np.ndarray:
    parts, i = [quiet(0.3)], 0
    for p, count in enumerate(phrases):
        parts += [quiet(pause_s)] if p else []
        for _ in range(count):
            parts.append(syllable(pitch(i)))
            i += 1
    x = np.concatenate([*parts, quiet(0.3)])
    return x + 1e-4 * np.random.default_rng(1).normal(size=len(x))


def test_counts_pauses_and_syllables():
    out = fluency.timing(speech())
    assert out["pauses"] == 2
    assert out["syllables per s"] * out["speaking s"] == pytest.approx(15, abs=1)
    assert out["mean pause s"] == pytest.approx(0.6, abs=0.15)
    assert out["speaking s"] == pytest.approx(15 * 0.2 + 2 * 0.6, abs=0.2)


def test_slower_and_longer_pauses_move_the_right_numbers():
    short, long = fluency.timing(speech(pause_s=0.4)), fluency.timing(speech(pause_s=1.2))
    assert long["pause share"] > short["pause share"] and long["syllables per s"] < short["syllables per s"]


def test_pitch_spread_ignores_how_high_the_voice_is():
    low = fluency.melody(speech(pitch=lambda i: 110 + 10 * (i % 3)))
    high = fluency.melody(speech(pitch=lambda i: 220 + 20 * (i % 3)))
    flat = fluency.melody(speech())
    assert low["pitch spread semitones"] == pytest.approx(high["pitch spread semitones"], abs=0.4)
    assert flat["pitch spread semitones"] < 0.3 < low["pitch spread semitones"]


def test_silence_gives_finite_numbers():
    out = {**fluency.timing(quiet(1.0)), **fluency.melody(np.zeros(RATE))}
    assert all(np.isfinite(v) for v in out.values())


def test_louder_recording_same_timing():
    a, b = fluency.timing(speech()), fluency.timing(2 * speech())
    assert a == pytest.approx(b, abs=1e-6)
