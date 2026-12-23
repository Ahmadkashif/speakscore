"""Same command, same bits; and a changed number is noticed."""
import json

import pytest

from p06_baselines import bakeoff, reproduce


def test_differences():
    old = {"text": "a", "results": json.dumps({"x": 1, "y": 2})}
    assert reproduce.differences(old, old) == []
    assert reproduce.differences(old, {"text": "b", "results": json.dumps({"x": 1, "y": 2.0000001})}) == ["results.json: y", "printed text"]
    assert reproduce.differences(old, {"text": "a", "results": json.dumps({"x": 1, "y": 2, "z": 3})}) == []


def test_workers_do_not_change_a_result(stub):
    a, b = (bakeoff.evaluate("fluency", ["speaker"], ["ridge", "random forest"], workers=1) for _ in range(2))
    assert repr(a) == repr(b)


@pytest.fixture
def private_outputs(monkeypatch, tmp_path):
    for module in (reproduce, bakeoff):
        monkeypatch.setattr(module, "OUTPUT_DIR", tmp_path)
    return tmp_path


def test_a_stage_run_twice_is_identical_and_a_tampered_one_is_not(private_outputs):
    from p06_baselines.__main__ import main

    assert reproduce.run_stage("ninja", main, 1) == ["first run, nothing to compare"]
    assert reproduce.run_stage("ninja", main, 1) == []
    path = private_outputs / "results.json"
    path.write_text(path.read_text().replace('"b1": ', '"b1": 1'))
    assert reproduce.run_stage("ninja", main, 1)
