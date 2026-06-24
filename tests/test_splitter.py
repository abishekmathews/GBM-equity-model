"""Tests for the purged + embargoed walk-forward splitter.

The mandatory property: after purge + embargo, no training label window overlaps
the test window, and a real embargo gap exists. Also: folds are forward-only and
test windows don't overlap.
"""
from __future__ import annotations

from src.validation.splitter import (
    embargo_months_from_days,
    labels_overlap,
    oos_positions,
    walk_forward_splits,
)


def test_embargo_days_round_up_to_months():
    assert embargo_months_from_days(5) == 1
    assert embargo_months_from_days(0) == 0
    assert embargo_months_from_days(21) == 1
    assert embargo_months_from_days(22) == 2


def test_zero_label_overlap_after_purge():
    splits = walk_forward_splits(
        n=200, initial_train=60, test_size=12, embargo=1, label_span=1
    )
    assert splits  # non-empty
    for train, test in splits:
        assert not labels_overlap(train, test, label_span=1)


def test_train_is_strictly_before_test_with_gap():
    embargo, label_span = 1, 1
    splits = walk_forward_splits(
        n=200, initial_train=60, test_size=12, embargo=embargo, label_span=label_span
    )
    for train, test in splits:
        gap = min(test) - max(train)
        # gap must exceed label_span + embargo (clean air between train and test)
        assert gap > label_span + embargo
        assert max(train) < min(test)


def test_test_windows_are_disjoint_and_forward():
    splits = walk_forward_splits(
        n=200, initial_train=60, test_size=12, embargo=1, label_span=1
    )
    test_blocks = [test for _, test in splits]
    # disjoint
    flat = [i for block in test_blocks for i in block]
    assert len(flat) == len(set(flat))
    # each subsequent test starts after the previous one ends
    for a, b in zip(test_blocks, test_blocks[1:]):
        assert min(b) >= max(a)


def test_expanding_training_grows():
    splits = walk_forward_splits(
        n=200, initial_train=60, test_size=12, embargo=1, label_span=1, expanding=True
    )
    sizes = [len(train) for train, _ in splits]
    assert sizes == sorted(sizes)        # non-decreasing
    assert sizes[-1] > sizes[0]          # actually grew


def test_rolling_training_is_bounded():
    splits = walk_forward_splits(
        n=200, initial_train=60, test_size=12, embargo=1, label_span=1, expanding=False
    )
    sizes = [len(train) for train, _ in splits]
    assert max(sizes) <= 60              # never exceeds the rolling window


def test_oos_positions_are_union_of_tests():
    splits = walk_forward_splits(
        n=100, initial_train=60, test_size=12, embargo=1, label_span=1
    )
    oos = oos_positions(splits)
    assert oos == sorted(set(oos))
    assert all(p >= 60 for p in oos)     # nothing from the initial training block
