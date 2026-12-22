"""One clip in, one fixed-length vector out. The same function for every dataset.

What it is: P2's 78 MFCC and delta statistics, plus the mean and spread of
each log-mel band, the zero-crossing rate and the spectral centroid.
Why it exists in a voice agent: classical models need rows of equal length,
and speech clips never are. Averages over time fix the length and lose the order.
Deck slides: "One pipeline", "Your numbers".
"""
from __future__ import annotations

import numpy as np

from p01_phoneline.stft import frame
from p02_features.embed import FeatureConfig, clip_logmel, pool
from p02_features.mfcc import mfcc_from_logmel

CONFIGS = {
    "fsdd": FeatureConfig(),                                                          # 8 kHz, 40 bands
    "speech": FeatureConfig(sr=16_000, n_fft=400, hop=160, n_mels=40, fmax=8_000.0),
    "esc50": FeatureConfig(sr=44_100, n_fft=2048, hop=1024, n_mels=64, fmax=22_050.0),
}


def mean_and_spread(rows: np.ndarray) -> np.ndarray:
    return np.concatenate([rows.mean(axis=1), rows.std(axis=1)])


def zero_crossing_rate(x: np.ndarray, config: FeatureConfig) -> np.ndarray:
    """Share of neighbouring samples that change sign, per frame."""
    frames = frame(np.pad(x, config.n_fft // 2), config.n_fft, config.hop)
    return np.mean(np.signbit(frames[:, 1:]) != np.signbit(frames[:, :-1]), axis=1)


def centroid_band(logmel_db: np.ndarray) -> np.ndarray:
    """The average mel band of each frame, weighted by power. A cheap spectral centroid."""
    power = 10.0 ** (logmel_db / 10.0)
    return np.arange(len(logmel_db)) @ power / np.maximum(power.sum(axis=0), 1e-12)


# [S10] waveform to one row of the table
def clip_vector(x: np.ndarray, config: FeatureConfig) -> np.ndarray:
    logmel = clip_logmel(x, config)
    extra = np.stack([centroid_band(logmel), zero_crossing_rate(x, config)[:logmel.shape[1]]])
    return np.concatenate([pool(mfcc_from_logmel(logmel, config.n_mfcc)), mean_and_spread(logmel),
                           mean_and_spread(extra)]).astype(np.float32)


def feature_names(config: FeatureConfig) -> list[str]:
    rows = [f"{kind}{i}" for kind in ("mfcc", "delta", "delta2") for i in range(config.n_mfcc)]
    bands = [f"band{i}" for i in range(config.n_mels)]
    return [f"{r} {s}" for group in (rows, bands, ["centroid", "zero crossings"])
            for s in ("mean", "spread") for r in group]
