"""Purged, embargoed walk-forward splitter for time-series data.

Plain k-fold / random splits leak the future into the past and are forbidden
here. This produces forward-only (train-before-test) folds and, crucially:

* **Purge** -- training observations whose forward-return label window overlaps
  the test window are dropped (a label realised inside the test period must not
  appear in training).
* **Embargo** -- an extra gap is left between the end of training and the start
  of testing, killing residual serial-correlation leakage at the boundary.

For the fixed, pre-registered momentum signal there is no parameter fitting, so
out-of-sample performance over the test windows essentially equals in-sample
(walk-forward "bites" only when something is estimated on the training data).
The splitter is nonetheless required, tested for zero leakage, and becomes
load-bearing for the ML extension, where labels overlap and naive CV is
actively misleading.

All indices returned are integer positions into the ordered observation axis.
"""
from __future__ import annotations

import math

import pandas as pd

Split = tuple[list[int], list[int]]


def embargo_months_from_days(days: int, trading_days_per_month: int = 21) -> int:
    """Convert an embargo in trading days to whole months (rounded up).

    At monthly frequency a sub-month embargo still warrants a full month gap, so
    we round up; ``embargo_days=5`` -> 1 month.
    """
    return max(0, math.ceil(days / trading_days_per_month))


def walk_forward_splits(
    n: int,
    initial_train: int,
    test_size: int,
    embargo: int,
    label_span: int,
    expanding: bool = True,
) -> list[Split]:
    """Generate purged + embargoed forward splits over ``n`` observations.

    Parameters
    ----------
    n: number of ordered observations.
    initial_train: size of the first training block (before the first test).
    test_size: length of each test block.
    embargo: gap (in observations) left before each test block.
    label_span: how many observations forward each label spans (purge depth).
    expanding: expanding training window if True, else rolling of size
        ``initial_train``.
    """
    splits: list[Split] = []
    test_start = initial_train
    while test_start < n:
        test_end = min(test_start + test_size, n)
        test = list(range(test_start, test_end))

        # Training ends ``label_span + embargo`` observations before the test
        # block: label_span removes labels that would realise inside the test,
        # embargo adds a further clean-air gap.
        train_cutoff = test_start - label_span - embargo
        train_lo = 0 if expanding else max(0, test_start - initial_train)
        train = [t for t in range(train_lo, train_cutoff) if t >= 0]

        if train:  # skip degenerate folds with no usable training data
            splits.append((train, test))
        test_start = test_end
    return splits


def oos_positions(splits: list[Split]) -> list[int]:
    """Sorted union of all test positions across folds (the OOS sample)."""
    seen: set[int] = set()
    for _, test in splits:
        seen.update(test)
    return sorted(seen)


def labels_overlap(train: list[int], test: list[int], label_span: int) -> bool:
    """True if any training label window [t, t+label_span] hits the test block.

    Used by tests to assert the purge worked.
    """
    test_set = set(test)
    for t in train:
        if test_set & set(range(t, t + label_span + 1)):
            return True
    return False
