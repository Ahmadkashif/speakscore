"""Speech Commands v0.02 as a 12-class task: ten words, "unknown" and "silence".

What it is: the official validation and test lists, plus the published
12-class test set of 4,890 clips. Warden 2018, CC BY 4.0.
Why it exists in a voice agent: P7 ships a wake word on this task. The MLP here
is the baseline it has to beat.

The published silence clips are cut from the same background files that
training silence comes from. That flatters the silence class a little.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from p01_phoneline.io import read_wav
from p06_baselines import COMMAND_LABELS, DATA_DIR, KEYWORDS, SEED

SPEECH_DIR = DATA_DIR / "speech_commands_v0.02"
OFFICIAL_TEST_DIR = DATA_DIR / "speech_commands_test_set_v0.02"
SPLITS = ("train", "val", "test")
CLIP_SAMPLES = 16_000
EXTRA_SHARE = 0.10                 # "unknown" and "silence" each get 10% of the keyword count
NOISE_TRAIN_SHARE = 0.80           # of each background file; validation silence uses the rest


def split_words() -> dict[str, dict[str, list[Path]]]:
    """{split: {word: files}} from the official lists."""
    if not SPEECH_DIR.exists():
        raise FileNotFoundError("Speech Commands v0.02 is not in data/speech_commands_v0.02")
    val, test = (set((SPEECH_DIR / f).read_text().split()) for f in ("validation_list.txt", "testing_list.txt"))
    out: dict = {split: {} for split in SPLITS}
    for file in sorted(SPEECH_DIR.glob("[a-z]*/*.wav")):
        name = f"{file.parent.name}/{file.name}"
        split = "val" if name in val else "test" if name in test else "train"
        out[split].setdefault(file.parent.name, []).append(file)
    return out


# [S17] twelve classes: "unknown" is a sample of 25 other words
def items(split: str, words: dict[str, list[Path]], seed: int = SEED) -> tuple[list[Path | None], np.ndarray]:
    """Files and class numbers. Silence has no file: it is cut from background noise."""
    rng = np.random.default_rng([seed, SPLITS.index(split)])
    files = [f for w in KEYWORDS for f in words[w]]
    labels = [COMMAND_LABELS.index(w) for w in KEYWORDS for _ in words[w]]
    extra = round(EXTRA_SHARE * len(files))
    others = [f for w, group in words.items() if w not in KEYWORDS for f in group]
    files += [others[i] for i in rng.choice(len(others), extra, replace=False)] + [None] * extra
    return files, np.array(labels + [COMMAND_LABELS.index("_unknown_")] * extra
                           + [COMMAND_LABELS.index("_silence_")] * extra)


def official_test() -> tuple[list[Path], np.ndarray]:
    pairs = [(f, i) for i, label in enumerate(COMMAND_LABELS) for f in sorted((OFFICIAL_TEST_DIR / label).glob("*.wav"))]
    return [f for f, _ in pairs], np.array([i for _, i in pairs])


def noise_clip(rng: np.random.Generator, split: str) -> np.ndarray:
    """One second of background at a random level."""
    files = sorted((SPEECH_DIR / "_background_noise_").glob("*.wav"))
    x = read_wav(files[rng.integers(len(files))])[0]
    cut = int(NOISE_TRAIN_SHARE * len(x))
    x = x[:cut] if split == "train" else x[cut:]
    start = rng.integers(len(x) - CLIP_SAMPLES + 1)
    return x[start:start + CLIP_SAMPLES] * rng.uniform(0.0, 1.0)


def one_second(file: Path | None, split: str, key: int) -> np.ndarray:
    """A clip as exactly 16,000 samples. `key` seeds the noise of a silence clip."""
    if file is None:
        return noise_clip(np.random.default_rng([SEED, SPLITS.index(split), key]), split)
    x = read_wav(file)[0][:CLIP_SAMPLES]
    return np.pad(x, (0, CLIP_SAMPLES - len(x)))
