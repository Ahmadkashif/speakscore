"""Gradients by hand equal autograd's."""
import pytest

from p06_baselines import ninja


@pytest.mark.parametrize("dtype,limit", [("float64", 1e-12), ("float32", 1e-6)])
def test_by_hand_equals_autograd(dtype, limit):
    assert max(ninja.compare(dtype=dtype).values()) < limit


def test_other_batch_and_seed():
    assert max(ninja.compare(batch=7, seed=1).values()) < 1e-12
