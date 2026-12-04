import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / 'src'))
from paired_uncertainty import paired_interval


def test_identical_predictions_have_zero_interval():
    y = np.linspace(.01, .04, 50)
    prediction = y * .9
    output = paired_interval(y, prediction, prediction, 20, repetitions=50)
    assert output['point'] == 0
    assert output['interval_95'] == [0, 0]


def test_block_resampling_is_reproducible_and_paired():
    y = np.arange(30, dtype=float)
    a = y + 1
    b = y + 2
    one = paired_interval(y, a, b, 10, repetitions=100, seed=3)
    two = paired_interval(y, a, b, 10, repetitions=100, seed=3)
    assert one == two
    assert one['interval_95'] == [-1, -1]
    with pytest.raises(ValueError, match='Invalid'):
        paired_interval(y, a[:-1], b, 10)
