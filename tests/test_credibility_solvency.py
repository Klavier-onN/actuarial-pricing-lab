"""Unit tests for Bühlmann credibility, Solvency II aggregate loss, and Duan smearing."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.credibility_solvency import (
    build_credibility_cells,
    duan_smearing_factor,
    estimate_buhlmann_k,
    simulate_aggregate_loss,
)


def test_buhlmann_credibility_shrinkage_properties():
    # Two clear risk tiers with different exposures: small cell shrinks more toward portfolio mean
    df = pd.DataFrame(
        {
            "IDpol": np.arange(1, 7),
            "Exposure": [10.0, 10.0, 500.0, 500.0, 100.0, 100.0],
            "paid": [2.0, 3.0, 20.0, 25.0, 15.0, 15.0],
            "amount": [2000.0, 3000.0, 20000.0, 25000.0, 15000.0, 15000.0],
            "Area": ["A", "A", "E", "E", "C", "C"],
            "DrivAge": [20, 21, 40, 42, 60, 62],
            "BonusMalus": [120, 125, 50, 50, 75, 78],
        }
    )
    cells, summary = build_credibility_cells(df)
    assert summary["K"] > 0
    assert (cells["credibility_z"] > 0).all() and (cells["credibility_z"] < 1).all()
    # Larger exposure cell strictly receives higher credibility weight Z
    ordered = cells.sort_values("exposure")
    assert ordered["credibility_z"].is_monotonic_increasing
    # Credible frequency always lies between raw frequency and portfolio rate
    p_rate = summary["portfolio_rate"]
    for _, row in cells.iterrows():
        lo = min(row["raw_frequency"], p_rate)
        hi = max(row["raw_frequency"], p_rate)
        assert lo - 1e-12 <= row["credible_frequency"] <= hi + 1e-12


def test_buhlmann_k_matches_formula():
    df = pd.DataFrame(
        {
            "IDpol": [1, 2, 3, 4],
            "Exposure": [100.0, 100.0, 100.0, 100.0],
            "paid": [5.0, 5.0, 25.0, 25.0],
            "grp": ["low", "low", "high", "high"],
        }
    )
    res = estimate_buhlmann_k(df, "grp")
    # Rates are 0.05 and 0.25, overall = 0.15, EPV = 0.15, observed_var = 0.01,
    # sampling = 0.15 * (1/200) = 0.00075, VHM = 0.00925
    assert res["portfolio_rate"] == pytest.approx(0.15)
    assert res["EPV"] == pytest.approx(0.15)
    assert res["VHM"] == pytest.approx(0.01 - 0.15 / 200.0)
    assert res["K"] == pytest.approx(0.15 / (0.01 - 0.15 / 200.0))


def test_collective_risk_simulation_moments_and_ordering():
    # Compound Poisson with fixed severity c=100, lambda=200 => E[S]=20,000, SD[S]=sqrt(200)*100≈1414.2
    claims = np.full(200, 100.0)
    summary, curve = simulate_aggregate_loss(claims, total_exposure=1000.0, n_simulations=1500, seed=42)
    assert summary["mean_aggregate_loss"] == pytest.approx(20_000.0, rel=0.03)
    assert summary["sd_aggregate_loss"] == pytest.approx(np.sqrt(200) * 100.0, rel=0.08)
    assert summary["tvar_995"] >= summary["var_995"] > summary["mean_aggregate_loss"]
    assert curve["var_eur"].is_monotonic_increasing


def test_duan_smearing_exceeds_normal_correction_on_right_skew():
    rng = np.random.default_rng(7)
    # Right-skewed residuals (exponential centered at 0)
    resid = rng.exponential(scale=1.0, size=5000) - 1.0
    duan = duan_smearing_factor(resid)
    parametric = float(np.exp(np.mean(resid**2) / 2.0))
    assert duan > 1.0
    assert duan != pytest.approx(parametric, rel=0.05)


def test_credibility_and_solvency_outputs_exist():
    root = Path("reports")
    assert (root / "credibility_cells.csv").exists()
    assert (root / "risk_margin_curve.csv").exists()
    assert (root / "credibility_solvency.json").exists()
