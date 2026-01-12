from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from sklearn.decomposition import FactorAnalysis


def standardize(series: pd.Series) -> pd.Series:
    values = series.astype(float)
    return (values - values.mean()) / values.std(ddof=0)


def pearson_corr(df: pd.DataFrame, x: str, y: str) -> dict:
    sub = df[[x, y]].dropna()
    if sub.empty:
        return {"r": np.nan, "p": np.nan, "n": 0}
    r, p = stats.pearsonr(sub[x], sub[y])
    return {"r": r, "p": p, "n": len(sub)}


def ols_standardized(df: pd.DataFrame, y: str, x_cols: list[str]) -> dict:
    sub = df[[y] + x_cols].dropna()
    if sub.empty:
        return {"params": {}, "pvalues": {}, "r2": np.nan, "n": 0}
    y_std = standardize(sub[y])
    x_std = sub[x_cols].apply(standardize)
    x_std = sm.add_constant(x_std, has_constant="add")
    model = sm.OLS(y_std, x_std).fit()
    return {
        "params": model.params.to_dict(),
        "pvalues": model.pvalues.to_dict(),
        "r2": model.rsquared,
        "n": int(model.nobs),
    }


def directional_strength(
    df: pd.DataFrame,
    x: str,
    y: str,
    controls: list[str] | None = None,
) -> dict:
    controls = controls or []
    model_xy = ols_standardized(df, y, [x] + controls)
    model_yx = ols_standardized(df, x, [y] + controls)
    beta_xy = model_xy["params"].get(x, np.nan)
    beta_yx = model_yx["params"].get(y, np.nan)
    p_xy = model_xy["pvalues"].get(x, np.nan)
    p_yx = model_yx["pvalues"].get(y, np.nan)
    return {
        "beta_xy": beta_xy,
        "beta_yx": beta_yx,
        "p_xy": p_xy,
        "p_yx": p_yx,
        "r2_xy": model_xy["r2"],
        "r2_yx": model_yx["r2"],
        "n_xy": model_xy["n"],
        "n_yx": model_yx["n"],
    }


def interaction_ols(
    df: pd.DataFrame,
    y: str,
    x: str,
    moderator: str,
    controls: list[str] | None = None,
) -> dict:
    controls = controls or []
    sub = df[[y, x, moderator] + controls].dropna()
    if sub.empty:
        return {"params": {}, "pvalues": {}, "r2": np.nan, "n": 0}
    sub = sub.copy()
    sub[f"{x}_z"] = standardize(sub[x])
    sub[f"{moderator}_z"] = standardize(sub[moderator])
    for control in controls:
        sub[f"{control}_z"] = standardize(sub[control])
    sub["interaction"] = sub[f"{x}_z"] * sub[f"{moderator}_z"]
    x_cols = [f"{x}_z", f"{moderator}_z", "interaction"] + [f"{c}_z" for c in controls]
    x_std = sm.add_constant(sub[x_cols], has_constant="add")
    model = sm.OLS(standardize(sub[y]), x_std).fit()
    return {
        "params": model.params.to_dict(),
        "pvalues": model.pvalues.to_dict(),
        "r2": model.rsquared,
        "n": int(model.nobs),
    }


def bootstrap_mediation(
    df: pd.DataFrame,
    x: str,
    mediator: str,
    y: str,
    controls: list[str] | None = None,
    n_boot: int = 500,
    seed: int = 42,
) -> dict:
    controls = controls or []
    sub = df[[x, mediator, y] + controls].dropna()
    if sub.empty:
        return {"a": np.nan, "b": np.nan, "indirect": np.nan, "ci": (np.nan, np.nan), "n": 0}
    rng = np.random.default_rng(seed)

    def fit_paths(sample: pd.DataFrame) -> tuple[float, float]:
        a_model = ols_standardized(sample, mediator, [x] + controls)
        b_model = ols_standardized(sample, y, [x, mediator] + controls)
        return a_model["params"].get(x, np.nan), b_model["params"].get(mediator, np.nan)

    a_hat, b_hat = fit_paths(sub)
    boot_indirect = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(sub), len(sub))
        sample = sub.iloc[idx]
        a_b, b_b = fit_paths(sample)
        boot_indirect.append(a_b * b_b)
    lower, upper = np.percentile(boot_indirect, [2.5, 97.5])
    return {
        "a": a_hat,
        "b": b_hat,
        "indirect": a_hat * b_hat,
        "ci": (lower, upper),
        "n": len(sub),
    }


def factor_loadings(
    df: pd.DataFrame,
    columns: list[str],
    n_factors: int = 3,
) -> pd.DataFrame:
    sub = df[columns].dropna()
    if sub.empty:
        return pd.DataFrame()
    scaled = sub.apply(standardize)
    model = FactorAnalysis(n_components=n_factors, random_state=42)
    model.fit(scaled)
    loadings = pd.DataFrame(
        model.components_.T,
        index=columns,
        columns=[f"factor_{i+1}" for i in range(n_factors)],
    )
    return loadings
