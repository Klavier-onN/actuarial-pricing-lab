"""Run from repository root. All predictions are out of fold."""

from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import statsmodels.api as sm
from catboost import CatBoostRegressor, Pool
from scipy.stats import genpareto
from sklearn.linear_model import GammaRegressor, PoissonRegressor, TweedieRegressor
from sklearn.metrics import mean_tweedie_deviance
from sklearn.model_selection import KFold
from threadpoolctl import threadpool_limits

from download import prepare
from src.credibility_solvency import run_actuarial_extensions

OUT = Path("reports")
SEED = 2026
N_FOLDS = 3
TAIL_Q = 0.99


def design(df):
    # Fixed actuarial bands; no target, policy ID or follow-up duration.
    bounds = {
        "DrivAge": [23, 30, 50, 70],
        "VehAge": [1, 5, 10, 20],
        "VehPower": [6, 9, 12],
        "BonusMalus": [51, 65, 85, 101],
        "Density": [100, 500, 2000, 7000],
    }
    return pd.DataFrame(
        {name: np.digitize(df[name], cuts) for name, cuts in bounds.items()}
    )


def gini(y, pred, exposure):
    # Equal predicted rates form one Lorenz segment.
    grouped = (
        pd.DataFrame({"p": pred, "y": y, "e": exposure}).groupby("p")[["y", "e"]].sum()
    )
    x = np.r_[0, grouped.e.cumsum() / grouped.e.sum()]
    z = np.r_[0, grouped.y.cumsum() / grouped.y.sum()]
    return 1 - np.sum(np.diff(x) * (z[:-1] + z[1:]))


def tail_cost(loss, years):
    threshold = np.quantile(loss, TAIL_Q)
    excess = loss[loss > threshold] - threshold
    shape, _, scale = genpareto.fit(excess, floc=0)
    capped = np.minimum(loss, threshold).sum() / years
    return {
        "threshold": threshold,
        "shape": shape,
        "exceedances": len(excess),
        "raw": loss.sum() / years,
        "capped": capped,
        "gpd": capped + len(excess) * scale / (1 - shape) / years
        if shape < 1
        else np.nan,
    }


def bootstrap(y, e, reps=500):
    rng = np.random.default_rng(SEED)
    estimates = []
    for _ in range(reps):
        i = rng.integers(len(y), size=len(y))
        estimates.append(y[i].sum() / e[i].sum())
    return np.quantile(estimates, [0.025, 0.975])


def lognormal_mean(x, tr, te, owners, amounts):
    """Fit on individual claims belonging to training policies only."""
    keep = np.isin(owners, tr)
    features = sm.add_constant(x[owners[keep]], has_constant="add")
    fit = sm.OLS(np.log(amounts[keep]), features).fit()
    return np.exp(
        sm.add_constant(x[te], has_constant="add") @ fit.params
        + np.mean(fit.resid**2) / 2
    )


def fit_fold(x, tr, te, n, e, y, owners, loss):
    a, b = x[tr], x[te]
    rate = n[tr] / e[tr]
    pos = tr[n[tr] > 0]
    avg = y[pos] / n[pos]
    weights = n[pos]
    poisson = PoissonRegressor(alpha=0, max_iter=300, tol=1e-8).fit(
        a, rate, sample_weight=e[tr]
    )
    freq = poisson.predict(b)
    gamma = GammaRegressor(alpha=0, max_iter=300, tol=1e-8).fit(
        x[pos], avg, sample_weight=weights
    )
    sev = gamma.predict(b)
    logsev = lognormal_mean(x, tr, te, owners, loss)
    mu = poisson.predict(a) * e[tr]
    dispersion = max(1e-6, (((n[tr] - mu) ** 2 - mu).sum() / (mu**2).sum()))
    nb = sm.GLM(
        n[tr],
        sm.add_constant(a),
        family=sm.families.NegativeBinomial(alpha=dispersion),
        exposure=e[tr],
    ).fit(
        method="lbfgs",
        start_params=np.r_[poisson.intercept_, poisson.coef_],
        maxiter=150,
        disp=False,
    )
    if not nb.mle_retvals["converged"]:
        raise RuntimeError("Negative binomial fit failed")
    nb_freq = nb.predict(
        sm.add_constant(b, has_constant="add"), exposure=np.ones(len(te))
    )
    tweedie = TweedieRegressor(
        power=1.5, link="log", alpha=0, max_iter=300, tol=1e-8
    ).fit(a, y[tr] / e[tr], sample_weight=e[tr])
    tree = CatBoostRegressor(
        loss_function="Poisson",
        iterations=100,
        depth=5,
        learning_rate=0.08,
        random_seed=SEED,
        thread_count=3,
        verbose=False,
        allow_writing_files=False,
    )
    tree.fit(a, rate, sample_weight=e[tr])
    shap = tree.get_feature_importance(
        Pool(b[np.random.default_rng(SEED).choice(len(b), 2000, replace=False)]),
        type="ShapValues",
        thread_count=3,
    )
    return {
        "Portfolio": np.full(len(te), y[tr].sum() / e[tr].sum()),
        "Poisson-Gamma": freq * sev,
        "NB-Gamma": nb_freq * sev,
        "Poisson-Lognormal": freq * logsev,
        "Tweedie": tweedie.predict(b),
        "CatBoost-Gamma": tree.predict(b, prediction_type="Exponent") * sev,
    }, np.abs(shap[:, :-1]).mean(axis=0)


def main():
    prepare()
    OUT.mkdir(exist_ok=True)
    df = duckdb.sql(Path("sql/portfolio.sql").read_text()).df()
    claims = duckdb.sql("select * from read_parquet('data/sev.pq')").df()
    matched = claims.IDpol.isin(df.IDpol)
    loss = claims.loc[matched, "ClaimAmount"].to_numpy()
    n, e, y = [df[c].to_numpy(float) for c in ["paid", "Exposure", "amount"]]
    if not (
        df.IDpol.is_unique
        and (e > 0).all()
        and len(loss) == n.sum()
        and np.isclose(loss.sum(), y.sum(), rtol=1e-10)
    ):
        raise ValueError("Portfolio reconciliation failed")
    owners = pd.Index(df.IDpol).get_indexer(claims.loc[matched, "IDpol"])
    if (owners < 0).any() or not np.isfinite(loss).all() or (loss <= 0).any():
        raise ValueError("Invalid matched claims")
    np.testing.assert_array_equal(np.bincount(owners, minlength=len(df)), n)
    np.testing.assert_allclose(
        np.bincount(owners, weights=loss, minlength=len(df)), y, rtol=0, atol=1e-6
    )
    print("Matched", len(loss), flush=True)
    bands = design(df)
    encoded = pd.get_dummies(bands, columns=list(bands), drop_first=True, dtype=float)
    x = encoded.to_numpy()
    oof = pd.DataFrame(index=df.index)
    importance = []
    scores = []
    for fold, (tr, te) in enumerate(
        KFold(N_FOLDS, shuffle=True, random_state=SEED).split(df)
    ):
        predictions, imp = fit_fold(x, tr, te, n, e, y, owners, loss)
        importance.append(imp)
        for model, v in predictions.items():
            oof.loc[te, model] = v
            scores.append(
                {
                    "model": model,
                    "fold": fold,
                    "gini": gini(y[te], v, e[te]),
                    "deviance": mean_tweedie_deviance(
                        y[te] / e[te], v, power=1.5, sample_weight=e[te]
                    ),
                }
            )
        print("Fold", fold + 1, flush=True)
    if not np.isfinite(oof).all().all() or (oof <= 0).any().any():
        raise ValueError("Invalid predictions")
    pd.DataFrame(scores).to_csv(OUT / "folds.csv", index=False)
    pd.DataFrame(
        {"feature": encoded.columns, "mean_abs_shap": np.mean(importance, axis=0)}
    ).sort_values("mean_abs_shap", ascending=False).to_csv(
        OUT / "shap.csv", index=False
    )
    metrics = []
    calibration = []
    for model, p in oof.items():
        expected = p * e
        metrics.append(
            {
                "model": model,
                "deviance": mean_tweedie_deviance(y / e, p, power=1.5, sample_weight=e),
                "gini": np.mean([s["gini"] for s in scores if s["model"] == model]),
                "predicted": expected.sum() / e.sum(),
                "actual_expected": y.sum() / expected.sum(),
            }
        )
        group = pd.qcut(p, 10, labels=False, duplicates="drop")
        if model == "Portfolio":
            group = np.zeros(len(p))
        table = (
            pd.DataFrame(
                {"band": group, "years": e, "observed": y, "expected": expected}
            )
            .groupby("band")
            .sum()
            .reset_index()
        )
        table["model"] = model
        calibration.append(table)
    pd.concat(calibration).to_csv(OUT / "calibration.csv", index=False)
    print(pd.DataFrame(metrics).round(4))
    pd.DataFrame(metrics).to_csv(OUT / "models.csv", index=False)
    low, high = bootstrap(y, e)
    audit = dict(
        policies=len(df),
        years=e.sum(),
        reported=df.ClaimNb.sum(),
        matched=len(loss),
        unmatched=int((~matched).sum()),
        unmatched_amount=claims.loc[~matched, "ClaimAmount"].sum(),
        mismatch=(df.ClaimNb != n).sum(),
        over_year=(e > 1).sum(),
        lower=low,
        upper=high,
        **tail_cost(loss, e.sum()),
    )
    print(audit)
    pd.DataFrame([audit]).to_csv(OUT / "audit.csv", index=False)
    df["age"] = pd.cut(
        df.DrivAge,
        [0, 22, 29, 49, 69, np.inf],
        labels=["≤22", "23–29", "30–49", "50–69", "70+"],
    )
    profile = df.groupby("age", observed=True).agg(
        policies=("IDpol", "size"),
        years=("Exposure", "sum"),
        paid=("paid", "sum"),
        amount=("amount", "sum"),
    )
    profile["frequency"] = profile.paid / profile.years
    profile["severity"] = profile.amount / profile.paid
    profile["annual_cost"] = profile.amount / profile.years
    profile.to_csv(OUT / "profile.csv")
    ext = run_actuarial_extensions(df, loss, OUT, seed=SEED)
    print("Credibility:", ext["credibility"])
    print("Solvency:", ext["solvency"])


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
