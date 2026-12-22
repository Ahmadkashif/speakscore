"""Small invented tables, so the tests run without any download."""
import numpy as np
import pytest

from p06_baselines import bakeoff, tables
from p06_baselines.pool import one_thread

one_thread()                       # the same rule as the real runs: one thread per process


def fluency_stub(seed: int = 0) -> tables.Table:
    """20 invented speakers, 8 clips each. A voice column names the speaker, one column holds the score."""
    rng = np.random.default_rng(seed)
    speaker = np.repeat(np.arange(20), 8)
    level = rng.uniform(4, 9, 20)[speaker]
    y = np.clip(np.round(level + rng.normal(0, 0.5, len(speaker))), 0, 10)
    voice = rng.normal(size=(20, 12))[speaker] + 0.05 * rng.normal(size=(len(speaker), 12))
    x = np.column_stack([y + rng.normal(0, 1.5, len(y)), voice])
    group = np.array([f"p{s:02d}" for s in speaker])
    return tables.Table(x, y, group, [f"f{i}" for i in range(13)],
                        {"official": np.where(speaker < 10, "train", "test"), "experts": np.repeat(y[:, None], 5, axis=1)})


@pytest.fixture
def stub(monkeypatch, tmp_path):
    monkeypatch.setattr(tables, "load", lambda *a, **k: fluency_stub())
    monkeypatch.setattr(bakeoff, "work_path", lambda name: tmp_path / name.replace("/", "_"))
    return fluency_stub()
