import pytest

from curate.calibration import pick_threshold


def test_separable():
    cers, good = [0.0, 0.05, 0.1, 0.2, 0.3], [True, True, True, False, False]
    assert pick_threshold(cers, good, 0.95) == (0.1, 1.0, 1.0)


def test_takes_highest_threshold_meeting_precision():
    cers = [0.01 * i for i in range(20)] + [0.5]
    t, p, r = pick_threshold(cers, [True] * 19 + [False, True], 0.95)
    assert t == 0.5 and p == pytest.approx(20 / 21) and r == 1


def test_ties_are_kept_together():
    t, p, _ = pick_threshold([0.0, 0.1, 0.1], [True, True, False], 0.95)
    assert (t, p) == (0.0, 1.0)


def test_weights_change_precision():
    cers, good = [0.0, 0.2], [True, False]
    assert pick_threshold(cers, good, 0.9, [99, 1])[0] == 0.2
    assert pick_threshold(cers, good, 0.9, [1, 99])[0] == 0.0


def test_impossible_raises():
    with pytest.raises(ValueError):
        pick_threshold([0.0, 0.1], [False, False], 0.95)
    with pytest.raises(ValueError):
        pick_threshold([], [], 0.95)
