from pathlib import Path

import numpy as np
import pandas as pd


def test_out_of_fold_totals():
    root = Path("reports")
    a = pd.read_csv(root / "audit.csv").iloc[0]
    models = pd.read_csv(root / "models.csv").set_index("model")
    calibration = pd.read_csv(root / "calibration.csv").groupby("model").sum()
    assert len(models) == 6
    assert models.loc["Portfolio", "gini"] == 0
    assert set(calibration.index) == set(models.index)
    np.testing.assert_allclose(calibration.years, a.years)
    np.testing.assert_allclose(calibration.observed, a.raw * a.years)
    np.testing.assert_allclose(
        calibration.expected / calibration.years,
        models.loc[calibration.index, "predicted"],
    )


def test_fold_and_calibration_integrity():
    root = Path("reports")
    folds = pd.read_csv(root / "folds.csv")
    summary = pd.read_csv(root / "models.csv").set_index("model").sort_index()
    assert not folds.duplicated(["fold", "model"]).any()
    assert (folds.groupby("model").size() == 3).all()
    np.testing.assert_allclose(folds.groupby("model").gini.mean(), summary.gini)
    cal = pd.read_csv(root / "calibration.csv")
    for model, rows in cal.groupby("model"):
        assert len(rows) == (1 if model == "Portfolio" else 10)
        assert (rows.expected / rows.years).is_monotonic_increasing
        np.testing.assert_allclose(
            rows.observed.sum() / rows.expected.sum(),
            summary.loc[model, "actual_expected"],
        )
