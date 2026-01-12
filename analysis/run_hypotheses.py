from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from statsmodels.stats.anova import anova_lm

from data import EMOTION_COLS, load_data
from stats_utils import (
    bootstrap_mediation,
    directional_strength,
    factor_loadings,
    interaction_ols,
    ols_standardized,
    pearson_corr,
)


def _status_from_test(supported: bool | None) -> str:
    if supported is None:
        return "skipped"
    return "supported" if supported else "not_supported"


def _fmt(value, digits=3):
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return "NA"
    return f"{value:.{digits}f}"


def _add_result(results: list[dict], hypothesis: str, test_type: str, supported: bool | None, n: int, p_value, notes: str):
    results.append(
        {
            "hypothesis": hypothesis,
            "test_type": test_type,
            "status": _status_from_test(supported),
            "n": n,
            "p_value": p_value,
            "notes": notes,
        }
    )


def _corr_test(results, df, h, x, y, direction="positive"):
    corr = pearson_corr(df, x, y)
    if direction == "positive":
        supported = corr["r"] > 0 and corr["p"] < 0.05
    else:
        supported = corr["r"] < 0 and corr["p"] < 0.05
    notes = f"r={_fmt(corr['r'])}, p={_fmt(corr['p'])}"
    _add_result(results, h, "correlation", supported, corr["n"], corr["p"], notes)


def _directional_test(results, df, h, x, y, controls):
    res = directional_strength(df, x, y, controls=controls)
    supported = res["beta_xy"] > res["beta_yx"] and res["p_xy"] < 0.05
    notes = (
        f"beta_xy={_fmt(res['beta_xy'])}, beta_yx={_fmt(res['beta_yx'])}, "
        f"r2_xy={_fmt(res['r2_xy'])}, r2_yx={_fmt(res['r2_yx'])}"
    )
    _add_result(results, h, "directional_regression", supported, res["n_xy"], res["p_xy"], notes)


def _interaction_test(results, df, h, y, x, moderator, expect_positive=True, controls=None):
    res = interaction_ols(df, y, x, moderator, controls=controls)
    pval = res["pvalues"].get("interaction", np.nan)
    beta = res["params"].get("interaction", np.nan)
    supported = (beta > 0) == expect_positive and pval < 0.05
    notes = f"interaction_beta={_fmt(beta)}, p={_fmt(pval)}, r2={_fmt(res['r2'])}"
    _add_result(results, h, "interaction", supported, res["n"], pval, notes)


def _mediation_test(results, df, h, x, mediator, y, controls=None):
    res = bootstrap_mediation(df, x, mediator, y, controls=controls)
    lower, upper = res["ci"]
    supported = lower > 0 or upper < 0
    notes = (
        f"a={_fmt(res['a'])}, b={_fmt(res['b'])}, "
        f"indirect={_fmt(res['indirect'])}, ci=[{_fmt(lower)}, {_fmt(upper)}]"
    )
    _add_result(results, h, "mediation_bootstrap", supported, res["n"], np.nan, notes)


def _factor_tests(df, hypotheses_results, columns):
    loadings = factor_loadings(df, columns, n_factors=3)
    if loadings.empty:
        for h in ["H22", "H23", "H24", "H25"]:
            _add_result(hypotheses_results, h, "factor_analysis", None, 0, np.nan, "no data")
        return loadings

    def max_factor(items):
        subset = loadings.loc[items]
        max_cols = subset.abs().idxmax(axis=1)
        same = len(set(max_cols)) == 1
        strong = (subset.abs().max(axis=1) >= 0.4).all()
        return same and strong, max_cols.iloc[0]

    low_pos = ["calmness", "tenderness", "nostalgia"]
    high_pos = ["power", "joyful_activation", "amazement"]
    neg_aff = ["tension", "sadness"]

    low_ok, low_factor = max_factor(low_pos)
    high_ok, high_factor = max_factor(high_pos)
    neg_ok, neg_factor = max_factor(neg_aff)

    _add_result(
        hypotheses_results,
        "H22",
        "factor_analysis",
        low_ok,
        len(df),
        np.nan,
        f"low_pos_factor={low_factor}",
    )
    _add_result(
        hypotheses_results,
        "H23",
        "factor_analysis",
        high_ok,
        len(df),
        np.nan,
        f"high_pos_factor={high_factor}",
    )
    _add_result(
        hypotheses_results,
        "H24",
        "factor_analysis",
        neg_ok,
        len(df),
        np.nan,
        f"negative_factor={neg_factor}",
    )

    solemnity_max = loadings.loc["solemnity"].abs().max()
    solemnity_ok = solemnity_max < 0.4
    _add_result(
        hypotheses_results,
        "H25",
        "factor_analysis",
        solemnity_ok,
        len(df),
        np.nan,
        f"solemnity_max_loading={_fmt(float(solemnity_max))}",
    )
    return loadings


def run_hypotheses(df: pd.DataFrame, outdir: Path, make_figures: bool = False):
    results: list[dict] = []

    controls = ["age", "gender"]

    # A. Co-activation hypotheses
    _corr_test(results, df, "H1", "calmness", "tenderness", "positive")
    _corr_test(results, df, "H2", "calmness", "nostalgia", "positive")
    _corr_test(results, df, "H3", "tenderness", "nostalgia", "positive")
    _corr_test(results, df, "H4", "power", "joyful_activation", "positive")
    _corr_test(results, df, "H5", "power", "amazement", "positive")
    _corr_test(results, df, "H6", "joyful_activation", "amazement", "positive")
    _corr_test(results, df, "H7", "nostalgia", "sadness", "positive")

    # B. Directional (causal) hypotheses
    _directional_test(results, df, "H8", "calmness", "tenderness", controls)
    _directional_test(results, df, "H9", "tenderness", "nostalgia", controls)
    _directional_test(results, df, "H10", "nostalgia", "sadness", controls)

    if "resolution" in df.columns:
        _interaction_test(results, df, "H11", "power", "tension", "resolution", expect_positive=True, controls=controls)
    else:
        _add_result(results, "H11", "interaction", None, 0, np.nan, "missing column: resolution")

    _directional_test(results, df, "H12", "power", "joyful_activation", controls)

    high_energy = {"rock", "electronic", "pop"}
    if "genre" in df.columns:
        df_high = df[df["genre"].str.lower().isin(high_energy)]
        _directional_test(results, df_high, "H13", "joyful_activation", "amazement", controls)
    else:
        _add_result(results, "H13", "directional_regression", None, 0, np.nan, "missing column: genre")

    # C. Inhibitory (negative association) hypotheses
    _corr_test(results, df, "H14", "calmness", "tension", "negative")
    _corr_test(results, df, "H15", "joyful_activation", "sadness", "negative")
    _corr_test(results, df, "H16", "solemnity", "joyful_activation", "negative")

    # D. Conditional / moderation hypotheses
    _interaction_test(results, df, "H17", "sadness", "nostalgia", "age", expect_positive=True, controls=["gender"])
    _interaction_test(results, df, "H18", "joyful_activation", "power", "age", expect_positive=False, controls=["gender"])

    if "genre" in df.columns:
        sub = df[["power", "tension", "genre"] + controls].dropna()
        if not sub.empty:
            model = smf.ols("power ~ tension * C(genre) + age + gender", data=sub).fit()
            anova = anova_lm(model, typ=2)
            pval = anova.loc["tension:C(genre)", "PR(>F)"]
            supported = pval < 0.05
            notes = f"anova_p={_fmt(float(pval))}"
            _add_result(results, "H19", "anova_interaction", supported, len(sub), pval, notes)
        else:
            _add_result(results, "H19", "anova_interaction", None, 0, np.nan, "insufficient data")
    else:
        _add_result(results, "H19", "anova_interaction", None, 0, np.nan, "missing column: genre")

    _mediation_test(results, df, "H20", "power", "liked", "joyful_activation", controls=controls)
    _interaction_test(results, df, "H21", "liked", "solemnity", "amazement", expect_positive=True, controls=controls)

    # E. Latent-factor hypotheses
    factor_cols = ["calmness", "tenderness", "nostalgia", "power", "joyful_activation", "amazement", "tension", "sadness", "solemnity"]
    loadings = _factor_tests(df, results, factor_cols)

    # F. Behavioral preference hypotheses
    res = ols_standardized(df, "liked", ["joyful_activation", "tenderness"] + controls)
    supported = (
        res["params"].get("joyful_activation", 0) > 0
        and res["params"].get("tenderness", 0) > 0
        and res["pvalues"].get("joyful_activation", 1) < 0.05
        and res["pvalues"].get("tenderness", 1) < 0.05
    )
    notes = (
        f"beta_ja={_fmt(res['params'].get('joyful_activation'))}, "
        f"beta_tender={_fmt(res['params'].get('tenderness'))}, r2={_fmt(res['r2'])}"
    )
    _add_result(results, "H26", "regression", supported, res["n"], np.nan, notes)

    _interaction_test(results, df, "H27", "disliked", "tension", "calmness", expect_positive=False, controls=controls)

    pos_cols = ["calmness", "tenderness", "nostalgia", "power", "joyful_activation", "amazement", "solemnity"]
    res = ols_standardized(df, "liked", pos_cols + controls)
    betas = {k: abs(v) for k, v in res["params"].items() if k in pos_cols}
    solemnity_beta = betas.get("solemnity", np.nan)
    other_betas = [v for k, v in betas.items() if k != "solemnity"]
    weaker = bool(other_betas) and solemnity_beta < np.mean(other_betas)
    notes = f"solemnity_beta={_fmt(solemnity_beta)}, mean_other_beta={_fmt(float(np.mean(other_betas)))}"
    _add_result(results, "H28", "beta_comparison", weaker, res["n"], np.nan, notes)

    results_df = pd.DataFrame(results)
    outdir.mkdir(parents=True, exist_ok=True)
    results_df.to_csv(outdir / "hypothesis_results.csv", index=False)
    results_df.to_markdown(outdir / "hypothesis_results.md", index=False)

    if not loadings.empty:
        loadings.to_csv(outdir / "factor_loadings.csv")

    if make_figures:
        from visualize import make_plots

        make_plots(df, outdir / "figures")

    return results_df


def main():
    parser = argparse.ArgumentParser(description="Run hypothesis checks on music emotion dataset.")
    parser.add_argument("--data", default="data.csv", help="Path to data CSV")
    parser.add_argument("--outdir", default="analysis/output", help="Output directory")
    parser.add_argument("--plots", action="store_true", help="Generate plots to outdir/figures")
    args = parser.parse_args()

    df = load_data(args.data)
    run_hypotheses(df, Path(args.outdir), make_figures=args.plots)


if __name__ == "__main__":
    main()
