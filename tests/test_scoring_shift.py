import numpy as np
import pandas as pd

from nba_predictor.evaluate import scoring_shift


def test_uses_only_earlier_days():
    dates = pd.to_datetime(["2026-10-20", "2026-10-20", "2026-10-21", "2026-10-22"])
    a = scoring_shift(dates, [6.0, 0.0, 3.0, np.nan])
    b = scoring_shift(dates, [6.0, 0.0, 99.0, np.nan])
    assert a[0] == a[1] == 0
    assert a[2] == b[2] == 6 / 62
    assert b[3] > a[3] > 0


def test_settles_on_a_lasting_shift():
    dates = np.repeat(pd.date_range("2026-10-20", periods=100), 8)
    shift = scoring_shift(dates, np.full(800, 5.0))
    assert 2.5 < shift[-1] < 5
    assert (np.diff(shift) >= -1e-9).all()
