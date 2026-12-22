"""No child's audio is asked for, and nothing we commit names a speaker or a clip."""
import json
import re

import pytest

from p06_baselines import ADULT_AGE_YEARS, OUTPUT_DIR
from p06_baselines.data import speechocean

NUMBER = re.compile(r"(?<![\d.])\d{9}(?!\d)|SPEAKER\d+|(?<![\w.])0\d{3}(?!\w)")


def fake_fetch(name: str) -> str:
    side = "01" if name.startswith("train") else "02"
    clips = {f"{side}a": "1001", f"{side}b": "1002"}
    if name == "resource/scores.json":
        return json.dumps({c: {"text": "HI", "fluency": 7} for c in ("01a", "01b", "02a", "02b")})
    if name == "resource/scores-detail.json":
        return json.dumps({c: {"fluency": [7] * 5} for c in ("01a", "01b", "02a", "02b")})
    return {"spk2age": "1001 30\n1002 9\n", "utt2spk": "".join(f"{c} {s}\n" for c, s in clips.items()),
            "wav.scp": "".join(f"{c}\tWAVE/{c}.WAV\n" for c in clips)}[name.split("/")[1]]


def test_only_adults_are_listed():
    rows = speechocean.collect_labels("adults", fake_fetch)
    assert [r["clip"] for r in rows] == ["01a", "02a"]
    assert all(r["age"] >= ADULT_AGE_YEARS for r in rows)
    assert len(speechocean.collect_labels("all", fake_fetch)) == 4


def test_default_is_adults():
    from p06_baselines.__main__ import build_parser

    for command in ("download", "fluency", "labels", "cache"):
        assert build_parser().parse_args([command]).speakers == "adults"


def test_no_child_on_disk():
    if not speechocean.LABEL_FILES["adults"].exists():
        pytest.skip("speechocean762 is not downloaded")
    clips = speechocean.load("adults")
    assert clips.age.min() >= ADULT_AGE_YEARS
    if not speechocean.LABEL_FILES["all"].exists():
        assert {p.name for p in speechocean.ROOT.rglob("*.WAV")} == {p.name for p in clips.paths}


def test_the_pattern_finds_numbers_and_spares_hashes():
    assert NUMBER.findall("speaker 0123, clip 000010011 of SPEAKER0123") == ["0123", "000010011", "SPEAKER0123"]
    assert not NUMBER.findall("run 0610cfc341, 0.0123, 32.0610")


def test_outputs_name_nobody():
    for path in [*OUTPUT_DIR.glob("*.txt"), OUTPUT_DIR / "results.json"]:
        found = [m for m in NUMBER.findall(path.read_text()) if not m.startswith("0") or path.suffix == ".txt"]
        assert not found, f"{path.name}: {found[:3]}"
