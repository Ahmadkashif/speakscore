"""This folder's package is the one that runs, not an older one with the same name."""
from pathlib import Path

import p06_baselines


def test_package_is_this_folder():
    assert Path(p06_baselines.__file__).resolve().parent == Path(__file__).resolve().parents[1]
    assert "voicelab" not in str(Path(p06_baselines.__file__).resolve())
