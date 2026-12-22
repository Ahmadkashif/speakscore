"""speechocean762: read English sentences with fluency scores from five experts.

What it is: the download, the adult filter and the clip list. Zhang et al.,
Interspeech 2021, OpenSLR 101, CC BY 4.0. Speakers are native in Mandarin.

Why it exists: half of the speakers are children. The archive is read as a
stream and tar is given a list of adult files, so no child's recording is ever
written to disk, not even inside the archive.
Deck slides: "What five experts wrote", "Your numbers".
"""
from __future__ import annotations

import json
import subprocess
import tempfile
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from p06_baselines import ADULT_AGE_YEARS, DATA_DIR

ROOT = DATA_DIR / "speechocean762"
LABEL_FILES = {"adults": ROOT / "labels_adults.json", "all": ROOT / "labels_all.json"}
ARCHIVE_URL = "https://www.openslr.org/resources/101/speechocean762.tar.gz"
ARCHIVE_PREFIX = "speechocean762"
LABEL_URL = "https://raw.githubusercontent.com/jimbozhang/speechocean762/main"
SPEAKER_SETS = ("adults", "all")
CREDIT = "speechocean762, Zhang et al. 2021, CC BY 4.0"


@dataclass(frozen=True)
class FluencySet:
    """One row per clip. `truth` is the median of the five experts."""
    paths: list[Path]
    texts: list[str]
    truth: np.ndarray
    experts: np.ndarray          # clips x 5
    speaker: np.ndarray
    age: np.ndarray
    official: np.ndarray         # "train" or "test"

    def __len__(self) -> int:
        return len(self.paths)


def _fetch(name: str) -> str:
    with urllib.request.urlopen(f"{LABEL_URL}/{name}", timeout=60) as reply:
        return reply.read().decode()


def _table(text: str) -> dict[str, str]:
    return dict(line.split(None, 1) for line in text.splitlines() if line.strip())


def keep_speaker(age_years: int, speakers: str) -> bool:
    return speakers == "all" or age_years >= ADULT_AGE_YEARS


# [S4] labels for the allowed speakers only
def collect_labels(speakers: str, fetch=_fetch) -> list[dict]:
    """One dict per allowed clip. Rows of other speakers are dropped before anything is saved."""
    scores, detail, rows = json.loads(fetch("resource/scores.json")), json.loads(fetch("resource/scores-detail.json")), []
    for split in ("train", "test"):
        ages, files = _table(fetch(f"{split}/spk2age")), _table(fetch(f"{split}/wav.scp"))
        for clip, speaker in _table(fetch(f"{split}/utt2spk")).items():
            speaker, age = speaker.strip(), int(ages[speaker.strip()])
            if keep_speaker(age, speakers):
                rows.append({"clip": clip, "speaker": speaker, "age": age, "split": split,
                             "file": files[clip].strip(), "text": scores[clip]["text"],
                             "fluency": scores[clip]["fluency"], "experts": detail[clip]["fluency"]})
    return sorted(rows, key=lambda r: r["clip"])


def download(speakers: str = "adults") -> int:
    """Stream the archive through tar and write only the listed files. Returns the clip count."""
    ROOT.mkdir(parents=True, exist_ok=True)
    rows = collect_labels(speakers)
    with tempfile.NamedTemporaryFile("w", suffix=".txt") as wanted:
        wanted.write("".join(f"{ARCHIVE_PREFIX}/{r['file']}\n" for r in rows))
        wanted.flush()
        curl = subprocess.Popen(["curl", "-sfL", "--retry", "3", ARCHIVE_URL], stdout=subprocess.PIPE)
        subprocess.run(["tar", "-xzf", "-", "-C", str(ROOT), "--strip-components=1", "--no-same-owner",
                        "-T", wanted.name], stdin=curl.stdout, check=True)
        curl.stdout.close()
        if curl.wait() != 0:
            raise RuntimeError("the download stopped early; run it again")
    LABEL_FILES[speakers].write_text(json.dumps(rows))
    return len(rows)


def load(speakers: str = "adults") -> FluencySet:
    if speakers not in SPEAKER_SETS:
        raise ValueError(f"speakers must be one of {SPEAKER_SETS}, got {speakers!r}")
    if not LABEL_FILES[speakers].exists():
        raise FileNotFoundError(f"speechocean762 ({speakers}) is missing; run: "
                                f"./vl -m p06_baselines download --speakers {speakers}")
    rows = json.loads(LABEL_FILES[speakers].read_text())
    return FluencySet(paths=[ROOT / r["file"] for r in rows], texts=[r["text"] for r in rows],
                      truth=np.array([r["fluency"] for r in rows], dtype=np.float64),
                      experts=np.array([r["experts"] for r in rows], dtype=np.float64),
                      speaker=np.array([r["speaker"] for r in rows]), age=np.array([r["age"] for r in rows]),
                      official=np.array([r["split"] for r in rows]))
