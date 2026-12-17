"""Bühlmann credibility, Solvency II aggregate loss risk margin, and Duan smearing.

Integrated from the companion freMTPL2 actuarial pricing study so that
``actuarial-pricing-lab`` covers the complete actuarial pricing & capital chain:
SQL reconciliation -> frequency/severity CV -> GPD tail -> Bühlmann credibility
-> Solvency II aggregate loss VaR/TVaR risk margin.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd


def estimate_buhlmann_k(df: pd.DataFrame, group_col: str) -> dict[str, float | int]:
    """Estimate Bühlmann credibility constant K = EPV / VHM on claim counts.

    For Poisson claim counts with exposure E_g and observed rate r_g = C_g / E_g:
      * EPV = exposure-weighted mean of r_g (expected process variance);
      * VHM = exposure-weighted variance of r_g around portfolio rate minus
              sampling variance EPV * weighted_mean(1 / E_g).
    """
    grouped = (
        df.groupby(group_col, observed=True)
        .agg(n=("IDpol", "size"), exposure=("Exposure", "sum"), claims=("paid", "sum"))
        .reset_index()
    )
    grouped = grouped[grouped["exposure"] > 0].copy()
    grouped["rate"] = grouped["claims"] / grouped["exposure"]
    overall = float(df["paid"].sum() / df["Exposure"].sum())

    epv = float(np.average(grouped["rate"], weights=grouped["exposure"]))
    observed_var = float(np.average((grouped["rate"] - overall) ** 2, weights=grouped["exposure"]))
    sampling_part = epv * float(np.average(1.0 / grouped["exposure"], weights=grouped["exposure"]))
    vhm = max(observed_var - sampling_part, 1e-9)

    return {
        "K": float(epv / vhm),
        "EPV": epv,
        "VHM": vhm,
        "portfolio_rate": overall,
        "n_cells": int(len(grouped)),
    }


def build_credibility_cells(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, float | int]]:
    """Construct underwriting rating cells and apply Bühlmann credibility shrinkage.

    Rating cells cross Area band (rural A-C vs urban D-F), Driver Age band, and
    Bonus-Malus band so cell exposures span from small to large policy-years,
    where shrinkage Z = E / (E + K) materially stabilizes thin cells.
    """
    work = df[["IDpol", "Exposure", "paid", "amount", "Area", "DrivAge", "BonusMalus"]].copy()
    work["area_band"] = np.where(work["Area"].astype(str).isin(["A", "B", "C"]), "rural", "urban")
    work["age_band"] = pd.cut(
        work["DrivAge"],
        [0, 22, 29, 49, 69, np.inf],
        labels=["<=22", "23-29", "30-49", "50-69", "70+"],
    ).astype(str)
    work["bm_band"] = pd.cut(
        work["BonusMalus"],
        [0, 50, 60, 80, 110, np.inf],
        labels=["<=50", "51-60", "61-80", "81-110", "111+"],
    ).astype(str)
    work["cell"] = work["area_band"] + "|" + work["age_band"] + "|" + work["bm_band"]

    k_info = estimate_buhlmann_k(work, "cell")
    k_val = float(k_info["K"])
    overall = float(k_info["portfolio_rate"])

    cells = (
        work.groupby("cell", observed=True)
        .agg(
            policies=("IDpol", "size"),
            exposure=("Exposure", "sum"),
            claims=("paid", "sum"),
            observed_loss=("amount", "sum"),
        )
        .reset_index()
    )
    cells["raw_frequency"] = cells["claims"] / cells["exposure"]
    cells["credibility_z"] = cells["exposure"] / (cells["exposure"] + k_val)
    cells["credible_frequency"] = (
        cells["credibility_z"] * cells["raw_frequency"] + (1.0 - cells["credibility_z"]) * overall
    )
    cells["relativity_raw"] = cells["raw_frequency"] / overall
    cells["relativity_credible"] = cells["credible_frequency"] / overall
    cells["observed_annual_cost"] = cells["observed_loss"] / cells["exposure"]
    cells = cells.sort_values("exposure", ascending=False).reset_index(drop=True)

    summary = {
        **k_info,
        "z_median": float(cells["credibility_z"].median()),
        "z_min": float(cells["credibility_z"].min()),
        "z_max": float(cells["credibility_z"].max()),
        "cells_below_0_8": int((cells["credibility_z"] < 0.8).sum()),
    }
    return cells, summary


def simulate_aggregate_loss(
    claim_amounts: np.ndarray,
    total_exposure: float,
    *,
    n_simulations: int = 2_000,
    solvency_quantile: float = 0.995,
    seed: int = 2026,
) -> tuple[dict[str, float | int], pd.DataFrame]:
    """Collective risk model bootstrap for 1-year portfolio aggregate loss.

    Simulates N_s ~ Poisson(lambda * E) and resamples N_s claim amounts with
    replacement from the empirical severity distribution, avoiding parametric
    distortion of the heavy tail.
    """
    amounts = np.asarray(claim_amounts, dtype=float)
    if amounts.size == 0 or total_exposure <= 0:
        raise ValueError("claim_amounts must be non-empty and total_exposure must be positive")

    rng = np.random.default_rng(seed)
    expected_claims = float(amounts.size)
    n_sev = amounts.size
    yearly_loss = np.empty(n_simulations, dtype=float)

    for i in range(n_simulations):
        n_claims = int(rng.poisson(expected_claims))
        yearly_loss[i] = float(amounts[rng.integers(0, n_sev, size=n_claims)].sum()) if n_claims else 0.0

    mean_loss = float(yearly_loss.mean())
    sd_loss = float(yearly_loss.std(ddof=1))
    var_val = float(np.quantile(yearly_loss, solvency_quantile))
    tail = yearly_loss[yearly_loss >= var_val]
    tvar_val = float(tail.mean())

    summary = {
        "n_simulations": int(n_simulations),
        "solvency_quantile": float(solvency_quantile),
        "expected_claims": expected_claims,
        "exposure_years": float(total_exposure),
        "mean_aggregate_loss": mean_loss,
        "sd_aggregate_loss": sd_loss,
        "cv": float(sd_loss / mean_loss),
        "var_995": var_val,
        "tvar_995": tvar_val,
        "var_risk_margin_pct": float((var_val - mean_loss) / mean_loss * 100.0),
        "tvar_risk_margin_pct": float((tvar_val - mean_loss) / mean_loss * 100.0),
    }

    quantiles = [0.90, 0.95, 0.975, 0.99, 0.995, 0.999]
    curve = pd.DataFrame(
        [
            {
                "quantile": q,
                "var_eur": float(np.quantile(yearly_loss, q)),
                "risk_margin_pct": float((np.quantile(yearly_loss, q) - mean_loss) / mean_loss * 100.0),
            }
            for q in quantiles
        ]
    )
    return summary, curve


def duan_smearing_factor(log_residuals: np.ndarray) -> float:
    """Duan (1983) nonparametric smearing factor mean(exp(e)) for log-scale regressions."""
    resid = np.asarray(log_residuals, dtype=float)
    return float(np.mean(np.exp(resid)))


def run_actuarial_extensions(
    df: pd.DataFrame,
    matched_losses: np.ndarray,
    out_dir: Path,
    *,
    seed: int = 2026,
) -> dict[str, object]:
    """Run Bühlmann credibility and Solvency II risk margin and export CSV/JSON artifacts."""
    out_dir.mkdir(parents=True, exist_ok=True)
    cells, cred_summary = build_credibility_cells(df)
    cells.to_csv(out_dir / "credibility_cells.csv", index=False)

    solv_summary, margin_curve = simulate_aggregate_loss(
        matched_losses, float(df["Exposure"].sum()), seed=seed
    )
    margin_curve.to_csv(out_dir / "risk_margin_curve.csv", index=False)

    payload = {
        "credibility": cred_summary,
        "solvency": solv_summary,
    }
    (out_dir / "credibility_solvency.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return payload
