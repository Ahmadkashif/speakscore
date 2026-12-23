"""The stored results against the spec's marks. They are what `reproduce` last wrote."""
import json

import pytest

from p06_baselines import OUTPUT_DIR, ablate, bakeoff, zoo


@pytest.fixture(scope="module")
def results():
    return bakeoff.read_results()


def best(scores, key="accuracy"):
    return max(r[key] for r in scores.values() if r[key] is not None)


def test_dummy_everywhere(results):
    for task in ("fsdd", "esc50", "commands"):
        assert set(results[task]) == set(bakeoff.PROTOCOLS[task])
        assert all("dummy" in scores for scores in results[task].values())
    assert all("always 8" in scores and zoo.CHEAT in scores for scores in results["fluency"].values())


def test_fsdd_official_at_least_95(results):
    assert best(results["fsdd"]["official"]) >= 0.95


def test_esc50_at_least_published_forest(results):
    assert best(results["esc50"]["official folds"]) >= 0.443


def test_random_split_flatters_every_real_model(results):
    assert all(g["r"]["gap"] > 0 for g in results["gap"].values())


def test_sanity(results):
    s = results["sanity"]
    assert s["base"] == pytest.approx(s["ln12"], rel=0.05) and s["overfit"][-1] < 0.01


def test_mlp_beats_zero_input(results):
    assert results["mlp_test"]["winner_scores"]["accuracy"] > results["mlp_test"]["zero_input"]["accuracy"] + 0.2


def test_mlp_beats_the_best_classical_model(results):
    assert results["mlp_test"]["winner_scores"]["accuracy"] > best(results["commands"]["official"])


def test_run_log_is_complete():
    log = ablate.read_log()
    assert len(log) >= 8 and {r["name"] for r in log} == set(ablate.RUNS)
    for row in log:
        assert row["id"] == ablate.RUNS[row["name"]].run_id and row["versions"]["torch"] and "seed" in row["config"]


def test_no_esc50_picture():
    assert not [p for p in OUTPUT_DIR.glob("*.png") if "esc" in p.name.lower()]
