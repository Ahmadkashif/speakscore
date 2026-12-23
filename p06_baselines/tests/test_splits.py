"""No speaker on both sides, and the two protocols differ in nothing but that."""
import numpy as np

from p06_baselines import splits

GROUP = np.repeat([f"s{i:02d}" for i in range(23)], 7)


def covers_once(folds, n):
    return np.array_equal(np.sort(np.concatenate([test for _, test in folds])), np.arange(n))


def test_by_group_shares_nobody_and_covers_all():
    folds = splits.by_group(GROUP, 5, 6)
    assert covers_once(folds, len(GROUP))
    assert splits.shared_groups(folds, GROUP) == 0


def test_random_split_shares_speakers_and_copies_the_sizes():
    held = splits.by_group(GROUP, 5, 6)
    folds = splits.at_random(len(GROUP), 5, 6, [len(t) for _, t in held])
    assert covers_once(folds, len(GROUP))
    assert [len(t) for _, t in folds] == [len(t) for _, t in held]
    assert all(splits.shared_groups([f], GROUP) for f in folds)


def test_train_and_test_rows_never_overlap():
    for folds in (splits.by_group(GROUP, 5, 6), splits.at_random(len(GROUP), 5, 6), splits.leave_one_out(GROUP)):
        assert all(not set(a) & set(b) and len(a) + len(b) == len(GROUP) for a, b in folds)


def test_leave_one_out_has_one_fold_per_speaker():
    assert len(splits.leave_one_out(GROUP)) == 23


def test_official():
    side = np.array(["train", "test", "train", "test"])
    (train, test), = splits.official(side)
    assert train.tolist() == [0, 2] and test.tolist() == [1, 3]


def test_same_seed_same_folds():
    a, b = splits.by_group(GROUP, 5, 6), splits.by_group(GROUP, 5, 6)
    assert all(np.array_equal(x[1], y[1]) for x, y in zip(a, b))
