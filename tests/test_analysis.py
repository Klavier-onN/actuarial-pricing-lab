from pathlib import Path

import duckdb
import numpy as np
import pytest

from analysis import bootstrap, gini, tail_cost


def test_reconciliation():
    frame = duckdb.sql(Path("sql/portfolio.sql").read_text()).df()
    assert len(frame) == frame.IDpol.nunique() == 678013
    assert frame.paid.sum() == 26444
    assert frame.amount.sum() == pytest.approx(59909216.50, abs=0.01)
    assert frame.Exposure.sum() == pytest.approx(358499.44546, abs=0.001)
    assert (frame.ClaimNb != frame.paid).sum() == 9117


def test_exposure_weighted_gini():
    assert gini([0, 9], [1, 1], [3, 1]) == 0
    assert gini([0, 9], [1, 2], [3, 1]) == pytest.approx(0.75)
    assert gini([0, 9], [2, 1], [3, 1]) == pytest.approx(-0.75)


def test_bootstrap_keeps_policy_pairs():
    years = np.array([0.1, 0.5, 1.0, 2.0])
    np.testing.assert_allclose(bootstrap(7 * years, years, 50), [7, 7])


def test_tail_cap():
    a = tail_cost(np.arange(1.0, 10001.0), 100)
    assert a["exceedances"] == 100
    assert a["capped"] < a["raw"]


def test_claim_level_log_fit_does_not_use_held_out_losses():
    from analysis import lognormal_mean

    x = np.array([[0.0], [1.0], [0.0]])
    owners = np.array([0, 0, 1, 2])
    amounts = np.array([1.0, 4.0, 2.0, 20.0])
    train, test = np.array([0, 1]), np.array([2])
    expected = 2 * np.exp(np.log(2) ** 2 / 3)
    for held_out in (20.0, 1e9):
        amounts[-1] = held_out
        actual = lognormal_mean(x, train, test, owners, amounts)
        np.testing.assert_allclose(actual, [expected])
