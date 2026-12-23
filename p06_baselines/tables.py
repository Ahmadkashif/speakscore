"""The cached feature tables: one row per clip, saved once, read by every model.

What it is: reads clips, computes features in several processes and stores them
in data/p06_baselines/. Speech Commands also keeps its log-mel pictures.
Why it exists: features take minutes and are used hundreds of times.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from p01_phoneline.io import load_audio
from p02_features.datasets import fsdd_clips
from p02_features.logmel import log_mel
from p02_features.embed import pool
from p02_features.mfcc import mfcc_from_logmel
from p06_baselines import fluency
from p06_baselines.data import commands, esc50, speechocean
from p06_baselines.features import CONFIGS, centroid_band, clip_vector, feature_names, mean_and_spread, zero_crossing_rate
from p06_baselines.pool import run_jobs, work_path

TASKS = ("fsdd", "esc50", "fluency", "commands")
CHUNK = 200
FEATURE_SETS = ("length", "timing", "mfcc", "sound", "sound+text")


@dataclass
class Table:
    x: np.ndarray                 # clips x features
    y: np.ndarray                 # class number, or fluency score
    group: np.ndarray             # speaker, or official fold
    names: list[str]              # one per column
    extra: dict


def _vectors(paths: list[Path], kind: str) -> np.ndarray:
    return np.stack([clip_vector(load_audio(p)[0].astype(np.float64), CONFIGS[kind]) for p in paths])


def _fluency_rows(paths: list[Path], texts: list[str]) -> np.ndarray:
    rows = []
    for path, text in zip(paths, texts):
        x = load_audio(path)[0].astype(np.float64)
        timing = fluency.timing(x)
        rows.append([*timing.values(), *fluency.melody(x).values(), *fluency.with_text(timing, text).values(),
                     *clip_vector(x, CONFIGS["speech"])])
    return np.array(rows, dtype=np.float32)


def _command_rows(files: list, split: str, first: int) -> tuple[np.ndarray, np.ndarray]:
    config, vectors, pictures = CONFIGS["speech"], [], []
    for key, file in enumerate(files, first):
        x = commands.one_second(file, split, key)
        picture = log_mel(x, config.sr, config.n_fft, config.hop, config.n_mels, "db", fmax=config.fmax, dtype="float32")
        extra = np.stack([centroid_band(picture), zero_crossing_rate(x, config)[:picture.shape[1]]])
        vectors.append(np.concatenate([pool(mfcc_from_logmel(picture)), mean_and_spread(picture), mean_and_spread(extra)]))
        pictures.append(picture.astype(np.float16))
    return np.stack(vectors).astype(np.float32), np.stack(pictures)


def _chunks(n: int) -> list[slice]:
    return [slice(i, min(i + CHUNK, n)) for i in range(0, n, CHUNK)]


def build(task: str, speakers: str = "adults", workers: int = 6) -> Path:
    if task == "commands":
        return build_commands(workers)
    if task == "fluency":
        clips = speechocean.load(speakers)
        parts = run_jobs(_fluency_rows, [(clips.paths[s], clips.texts[s]) for s in _chunks(len(clips))], workers)
        path = work_path(f"fluency_{speakers}.npy")
    else:
        paths = [c.path for c in fsdd_clips()] if task == "fsdd" else esc50.load()["paths"]
        parts = run_jobs(_vectors, [(paths[s], task) for s in _chunks(len(paths))], workers)
        path = work_path(f"{task}.npy")
    np.save(path, np.concatenate(parts))
    return path


def build_commands(workers: int) -> Path:
    words = commands.split_words()
    for split in ("train", "val", "official"):
        files, y = commands.official_test() if split == "official" else commands.items(split, words[split])
        parts = run_jobs(_command_rows, [(files[s], "test" if split == "official" else split, s.start)
                                         for s in _chunks(len(files))], workers)
        np.savez(work_path(f"commands_{split}.npz"), x=np.concatenate([p[0] for p in parts]), y=y)
        np.save(work_path(f"commands_{split}_pictures.npy"), np.concatenate([p[1] for p in parts]))
    return work_path("commands_train.npz")


def _need(path: Path, task: str) -> Path:
    if not path.exists():
        raise FileNotFoundError(f"features for {task} are missing; run: ./vl -m p06_baselines cache --task {task}")
    return path


def fluency_columns(which: str) -> tuple[list[str], np.ndarray]:
    """Names and positions of the columns in a feature set."""
    own = [*fluency.TIMING, *fluency.MELODY]
    names = [*own, *fluency.TEXT, *feature_names(CONFIGS["speech"])]
    a, b = len(own), len(own) + len(fluency.TEXT)
    keep = {"length": np.array([0]), "timing": np.arange(a), "mfcc": np.arange(b, len(names)), "sound": np.r_[0:a, b:len(names)],
            "sound+text": np.arange(len(names))}[which]
    return [names[i] for i in keep], keep


def load(task: str, speakers: str = "adults", features: str = "sound") -> Table:
    if task == "fluency":
        clips = speechocean.load(speakers)
        names, keep = fluency_columns(features)
        x = np.load(_need(work_path(f"fluency_{speakers}.npy"), task))[:, keep]
        return Table(x.astype(np.float64), clips.truth, clips.speaker, names,
                     {"age": clips.age, "official": clips.official, "experts": clips.experts, "clips": clips})
    if task == "commands":
        parts = {s: np.load(_need(work_path(f"commands_{s}.npz"), task)) for s in ("train", "val", "official")}
        return Table(np.concatenate([p["x"] for p in parts.values()]).astype(np.float64),
                     np.concatenate([p["y"] for p in parts.values()]),
                     np.concatenate([[s] * len(p["y"]) for s, p in parts.items()]), feature_names(CONFIGS["speech"]), {})
    x = np.load(_need(work_path(f"{task}.npy"), task)).astype(np.float64)
    if task == "fsdd":
        clips = fsdd_clips()
        return Table(x, np.array([c.digit for c in clips]), np.array([c.speaker for c in clips]),
                     feature_names(CONFIGS[task]), {"official": np.array([c.split for c in clips])})
    info = esc50.load()
    return Table(x, info["label"], info["fold"], feature_names(CONFIGS[task]), {"classes": info["names"], "source": info["source"]})
