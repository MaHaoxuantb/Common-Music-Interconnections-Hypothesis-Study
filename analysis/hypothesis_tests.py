import numpy as np
import pandas as pd
from sklearn.decomposition import FactorAnalysis

try:
    from .stats_utils import (
        pearson_test,
        standardized_ols,
        ols_regression,
        encode_genre,
        bootstrap_indirect,
    )
except ImportError:  # pragma: no cover
    from stats_utils import (
        pearson_test,
        standardized_ols,
        ols_regression,
        encode_genre,
        bootstrap_indirect,
    )


def _result(hypothesis, test, effect, p_value, n, support, notes=""):
    return {
        "hypothesis": hypothesis,
        "test": test,
        "effect": effect,
        "p_value": p_value,
        "n": n,
        "support": support,
        "notes": notes,
    }


def _directional_compare(df, x, y, controls=None):
    controls = controls or []
    cols = [x, y] + controls
    data = df[cols].dropna()
    if data.shape[0] < 10:
        return None

    X_xy = data[[x] + controls]
    model_y = standardized_ols(data[y], X_xy)
    beta_xy = model_y.params.get(x, np.nan)
    p_xy = model_y.pvalues.get(x, np.nan)

    X_yx = data[[y] + controls]
    model_x = standardized_ols(data[x], X_yx)
    beta_yx = model_x.params.get(y, np.nan)
    p_yx = model_x.pvalues.get(y, np.nan)

    return {
        "n": data.shape[0],
        "beta_xy": beta_xy,
        "p_xy": p_xy,
        "beta_yx": beta_yx,
        "p_yx": p_yx,
    }


def test_correlations(df):
    results = []
    pairs = [
        ("H1", "calmness", "tenderness", "positive"),
        ("H2", "calmness", "nostalgia", "positive"),
        ("H3", "tenderness", "nostalgia", "positive"),
        ("H4", "power", "joyful_activation", "positive"),
        ("H5", "power", "amazement", "positive"),
        ("H6", "joyful_activation", "amazement", "positive"),
        ("H7", "nostalgia", "sadness", "positive"),
        ("H14", "calmness", "tension", "negative"),
        ("H15", "joyful_activation", "sadness", "negative"),
        ("H16", "solemnity", "joyful_activation", "negative"),
    ]
    for code, x, y, direction in pairs:
        res = pearson_test(df[x], df[y])
        supported = False
        if not np.isnan(res["r"]):
            if direction == "positive":
                supported = res["r"] > 0 and res["p"] < 0.05
            else:
                supported = res["r"] < 0 and res["p"] < 0.05
        results.append(
            _result(
                code,
                f"pearson {x}~{y} ({direction})",
                res["r"],
                res["p"],
                res["n"],
                supported,
            )
        )
    return results


def test_directional(df):
    results = []
    controls = ["age", "gender"]
    if "genre" in df.columns:
        genre_dummies = encode_genre(df)
        df = pd.concat([df, genre_dummies], axis=1)
        controls = controls + list(genre_dummies.columns)

    directional = [
        ("H8", "calmness", "tenderness"),
        ("H9", "tenderness", "nostalgia"),
        ("H10", "nostalgia", "sadness"),
        ("H12", "power", "joyful_activation"),
    ]
    for code, x, y in directional:
        res = _directional_compare(df, x, y, controls)
        if res is None:
            results.append(
                _result(code, "directional regression", np.nan, np.nan, 0, False, "insufficient data")
            )
            continue
        supported = (res["beta_xy"] > res["beta_yx"]) and (res["p_xy"] < 0.05)
        effect = res["beta_xy"] - res["beta_yx"]
        results.append(
            _result(
                code,
                f"std beta({x}->{y}) - beta({y}->{x})",
                effect,
                res["p_xy"],
                res["n"],
                supported,
            )
        )

    # H11: conditional on musical resolution (not present in dataset)
    results.append(
        _result(
            "H11",
            "tension -> power (requires resolution variable)",
            np.nan,
            np.nan,
            0,
            False,
            "missing variable: resolution",
        )
    )
    return results


def test_moderation(df):
    results = []

    # H17: nostalgia*s age -> sadness
    data = df[["sadness", "nostalgia", "age"]].dropna()
    if data.shape[0] >= 10:
        data = data.assign(interaction=data["nostalgia"] * data["age"])
        model = standardized_ols(data["sadness"], data[["nostalgia", "age", "interaction"]])
        beta = model.params.get("interaction", np.nan)
        pval = model.pvalues.get("interaction", np.nan)
        supported = beta > 0 and pval < 0.05
        results.append(_result("H17", "nostalgia*age -> sadness", beta, pval, data.shape[0], supported))
    else:
        results.append(_result("H17", "nostalgia*age -> sadness", np.nan, np.nan, 0, False, "insufficient data"))

    # H18: power*age -> joyful_activation (stronger in younger => negative interaction)
    data = df[["joyful_activation", "power", "age"]].dropna()
    if data.shape[0] >= 10:
        data = data.assign(interaction=data["power"] * data["age"])
        model = standardized_ols(data["joyful_activation"], data[["power", "age", "interaction"]])
        beta = model.params.get("interaction", np.nan)
        pval = model.pvalues.get("interaction", np.nan)
        supported = beta < 0 and pval < 0.05
        results.append(_result("H18", "power*age -> joyful_activation", beta, pval, data.shape[0], supported))
    else:
        results.append(_result("H18", "power*age -> joyful_activation", np.nan, np.nan, 0, False, "insufficient data"))

    # H19: genre moderates tension -> power
    if "genre" in df.columns:
        genre_dummies = encode_genre(df)
        data = pd.concat([df[["power", "tension"]], genre_dummies], axis=1).dropna()
        if data.shape[0] >= 10 and not genre_dummies.empty:
            interaction_cols = {}
            for col in genre_dummies.columns:
                interaction_cols[f"{col}_x_tension"] = data[col] * data["tension"]
            data = pd.concat([data, pd.DataFrame(interaction_cols)], axis=1)
            predictors = ["tension"] + list(genre_dummies.columns) + list(interaction_cols.keys())
            model = standardized_ols(data["power"], data[predictors])
            pvals = model.pvalues
            betas = model.params
            interaction_pvals = [pvals[c] for c in interaction_cols.keys() if c in pvals]
            interaction_betas = [betas[c] for c in interaction_cols.keys() if c in betas]
            supported = any(p < 0.05 for p in interaction_pvals)
            effect = float(np.nanmax(np.abs(interaction_betas))) if interaction_betas else np.nan
            results.append(
                _result(
                    "H19",
                    "genre x tension -> power",
                    effect,
                    float(np.nanmin(interaction_pvals)) if interaction_pvals else np.nan,
                    data.shape[0],
                    supported,
                )
            )
        else:
            results.append(_result("H19", "genre x tension -> power", np.nan, np.nan, 0, False, "insufficient data"))
    else:
        results.append(_result("H19", "genre x tension -> power", np.nan, np.nan, 0, False, "missing genre"))

    # H21: solemnity predicts liking only when amazement high
    data = df[["liked", "solemnity", "amazement"]].dropna()
    if data.shape[0] >= 10:
        data = data.assign(interaction=data["solemnity"] * data["amazement"])
        model = standardized_ols(data["liked"], data[["solemnity", "amazement", "interaction"]])
        beta = model.params.get("interaction", np.nan)
        pval = model.pvalues.get("interaction", np.nan)
        supported = beta > 0 and pval < 0.05
        results.append(_result("H21", "solemnity*amazement -> liked", beta, pval, data.shape[0], supported))
    else:
        results.append(_result("H21", "solemnity*amazement -> liked", np.nan, np.nan, 0, False, "insufficient data"))

    return results


def test_mediation(df):
    results = []
    # H20: Power -> Liked -> Joyful Activation
    data = df[["power", "liked", "joyful_activation"]].dropna()
    if data.shape[0] >= 20:
        model_a = ols_regression(data["liked"], data[["power"]])
        model_b = ols_regression(data["joyful_activation"], data[["liked", "power"]])
        indirect = bootstrap_indirect(data["power"], data["liked"], data["joyful_activation"])
        supported = indirect["ci_low"] > 0
        effect = indirect["indirect"]
        notes = f"a={model_a.params.get('power', np.nan):.3f}, b={model_b.params.get('liked', np.nan):.3f}"
        results.append(
            _result("H20", "mediation power->liked->joyful_activation", effect, np.nan, data.shape[0], supported, notes)
        )
    else:
        results.append(_result("H20", "mediation power->liked->joyful_activation", np.nan, np.nan, 0, False, "insufficient data"))

    return results


def test_latent_factors(df):
    results = []
    variables = [
        "calmness",
        "tenderness",
        "nostalgia",
        "power",
        "joyful_activation",
        "amazement",
        "tension",
        "sadness",
        "solemnity",
    ]
    data = df[variables].dropna()
    if data.shape[0] < 30:
        results.append(_result("H22", "factor analysis", np.nan, np.nan, data.shape[0], False, "insufficient data"))
        results.append(_result("H23", "factor analysis", np.nan, np.nan, data.shape[0], False, "insufficient data"))
        results.append(_result("H24", "factor analysis", np.nan, np.nan, data.shape[0], False, "insufficient data"))
        results.append(_result("H25", "factor analysis", np.nan, np.nan, data.shape[0], False, "insufficient data"))
        return results

    fa = FactorAnalysis(n_components=2, random_state=42)
    fa.fit(data)
    loadings = pd.DataFrame(fa.components_.T, index=variables, columns=["factor1", "factor2"])

    def max_factor(vals):
        return vals.abs().idxmax(), vals.abs().max()

    low_arousal = ["calmness", "tenderness", "nostalgia"]
    high_arousal = ["power", "joyful_activation", "amazement"]
    neg_affect = ["tension", "sadness"]

    low_factor = loadings.loc[low_arousal].apply(max_factor, axis=1)
    common_factor = low_factor.apply(lambda x: x[0]).nunique() == 1
    strong_load = all(val[1] >= 0.4 for val in low_factor)
    results.append(
        _result(
            "H22",
            "factor loadings (low arousal positive)",
            float(loadings.loc[low_arousal].abs().max().max()),
            np.nan,
            data.shape[0],
            bool(common_factor and strong_load),
            loadings.loc[low_arousal].round(3).to_json(),
        )
    )

    high_factor = loadings.loc[high_arousal].apply(max_factor, axis=1)
    common_factor = high_factor.apply(lambda x: x[0]).nunique() == 1
    strong_load = all(val[1] >= 0.4 for val in high_factor)
    results.append(
        _result(
            "H23",
            "factor loadings (high arousal positive)",
            float(loadings.loc[high_arousal].abs().max().max()),
            np.nan,
            data.shape[0],
            bool(common_factor and strong_load),
            loadings.loc[high_arousal].round(3).to_json(),
        )
    )

    neg_factor = loadings.loc[neg_affect].apply(max_factor, axis=1)
    same_factor = neg_factor.apply(lambda x: x[0]).nunique() == 1
    results.append(
        _result(
            "H24",
            "factor loadings (negative affect)",
            float(loadings.loc[neg_affect].abs().max().max()),
            np.nan,
            data.shape[0],
            bool(same_factor),
            loadings.loc[neg_affect].round(3).to_json(),
        )
    )

    solemnity_load = loadings.loc["solemnity"].abs().max()
    results.append(
        _result(
            "H25",
            "factor loadings (solemnity weak)",
            float(solemnity_load),
            np.nan,
            data.shape[0],
            bool(solemnity_load < 0.3),
            loadings.loc[["solemnity"]].round(3).to_json(),
        )
    )

    return results


def test_behavioral(df):
    results = []
    # H26: liking predicted by joyful_activation and tenderness
    data = df[["liked", "joyful_activation", "tenderness"]].dropna()
    if data.shape[0] >= 10:
        model = standardized_ols(data["liked"], data[["joyful_activation", "tenderness"]])
        b1 = model.params.get("joyful_activation", np.nan)
        b2 = model.params.get("tenderness", np.nan)
        p1 = model.pvalues.get("joyful_activation", np.nan)
        p2 = model.pvalues.get("tenderness", np.nan)
        supported = b1 > 0 and b2 > 0 and p1 < 0.05 and p2 < 0.05
        effect = float(np.nanmean([b1, b2]))
        results.append(_result("H26", "liked ~ joyful_activation + tenderness", effect, max(p1, p2), data.shape[0], supported))
    else:
        results.append(_result("H26", "liked ~ joyful_activation + tenderness", np.nan, np.nan, 0, False, "insufficient data"))

    # H27: tension predicts dislike when calmness low (interaction negative)
    data = df[["disliked", "tension", "calmness"]].dropna()
    if data.shape[0] >= 10:
        data = data.assign(interaction=data["tension"] * data["calmness"])
        model = standardized_ols(data["disliked"], data[["tension", "calmness", "interaction"]])
        beta = model.params.get("interaction", np.nan)
        pval = model.pvalues.get("interaction", np.nan)
        supported = beta < 0 and pval < 0.05
        results.append(_result("H27", "tension*calmness -> disliked", beta, pval, data.shape[0], supported))
    else:
        results.append(_result("H27", "tension*calmness -> disliked", np.nan, np.nan, 0, False, "insufficient data"))

    # H28: solemnity weaker association with liking than other positive emotions
    positive = ["calmness", "tenderness", "nostalgia", "power", "joyful_activation", "amazement", "solemnity"]
    correlations = {}
    for col in positive:
        res = pearson_test(df["liked"], df[col])
        correlations[col] = res["r"]
    if correlations:
        abs_sorted = sorted(correlations.items(), key=lambda x: abs(x[1]) if not np.isnan(x[1]) else np.inf)
        weakest = abs_sorted[0][0]
        supported = weakest == "solemnity"
        results.append(
            _result(
                "H28",
                "weakest liking correlation",
                correlations.get("solemnity", np.nan),
                np.nan,
                len(df),
                supported,
                f"weakest={weakest}",
            )
        )
    else:
        results.append(_result("H28", "weakest liking correlation", np.nan, np.nan, 0, False, "insufficient data"))

    return results


def test_high_energy_genre(df):
    if "genre" not in df.columns:
        return df, []
    means = df.groupby("genre")["joyful_activation"].mean().sort_values(ascending=False)
    if means.empty:
        return df, []
    cutoff = means.quantile(0.67)
    high_energy = means[means >= cutoff].index.tolist()
    return df[df["genre"].isin(high_energy)], high_energy


def run_all(df):
    results = []
    results.extend(test_correlations(df))

    # H13 variant in high-energy genres
    high_df, high_genres = test_high_energy_genre(df)
    if high_genres:
        res = pearson_test(high_df["joyful_activation"], high_df["amazement"])
        supported = res["r"] > 0 and res["p"] < 0.05
        results.append(
            _result(
                "H13",
                f"pearson joyful_activation~amazement in high-energy genres ({', '.join(high_genres)})",
                res["r"],
                res["p"],
                res["n"],
                supported,
            )
        )

    results.extend(test_directional(df))
    results.extend(test_moderation(df))
    results.extend(test_mediation(df))
    results.extend(test_latent_factors(df))
    results.extend(test_behavioral(df))

    return pd.DataFrame(results)
