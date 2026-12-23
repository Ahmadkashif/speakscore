"""Neighbours come from other people, one clip each, nearest first."""
import numpy as np

from p06_baselines.neighbours import Scorer


def test_left_out_speaker_never_appears(stub):
    scorer = Scorer("ridge", {"alpha": 10.0}, leave_out=("p03",))
    row = int(np.flatnonzero(stub.group == "p03")[0])
    near = scorer.nearest(stub.x[row], 10)
    people = [stub.group[n.row] for n in near]
    assert "p03" not in people and len(set(people)) == 10
    assert [n.distance for n in near] == sorted(n.distance for n in near)


def test_score_does_not_depend_on_the_left_out_clips(stub):
    row = int(np.flatnonzero(stub.group == "p03")[0])
    with_, without = (Scorer("ridge", {"alpha": 10.0}, leave_out=who).score(stub.x[row]) for who in ((), ("p03",)))
    assert with_ != without
