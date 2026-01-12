from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from data import EMOTION_COLS


def _scatter_with_fit(df: pd.DataFrame, x: str, y: str, title: str, outpath: Path):
    sub = df[[x, y]].dropna()
    if sub.empty:
        return
    plt.figure(figsize=(5, 4))
    plt.scatter(sub[x], sub[y], s=10, alpha=0.25)
    coeff = np.polyfit(sub[x], sub[y], 1)
    x_vals = np.linspace(sub[x].min(), sub[x].max(), 100)
    plt.plot(x_vals, coeff[0] * x_vals + coeff[1], color="black", linewidth=1)
    plt.title(title)
    plt.xlabel(x)
    plt.ylabel(y)
    plt.tight_layout()
    plt.savefig(outpath)
    plt.close()


def _interaction_plot(df: pd.DataFrame, x: str, y: str, moderator: str, title: str, outpath: Path):
    sub = df[[x, y, moderator]].dropna()
    if sub.empty:
        return
    median = sub[moderator].median()
    low = sub[sub[moderator] <= median]
    high = sub[sub[moderator] > median]

    plt.figure(figsize=(5, 4))
    for label, group, color in [("low", low, "#1f77b4"), ("high", high, "#ff7f0e")]:
        if group.empty:
            continue
        plt.scatter(group[x], group[y], s=10, alpha=0.2, label=label, color=color)
        coeff = np.polyfit(group[x], group[y], 1)
        x_vals = np.linspace(group[x].min(), group[x].max(), 100)
        plt.plot(x_vals, coeff[0] * x_vals + coeff[1], color=color, linewidth=1)
    plt.title(title)
    plt.xlabel(x)
    plt.ylabel(y)
    plt.legend()
    plt.tight_layout()
    plt.savefig(outpath)
    plt.close()


def correlation_heatmap(df: pd.DataFrame, outpath: Path):
    sub = df[EMOTION_COLS].dropna()
    if sub.empty:
        return
    corr = sub.corr()
    plt.figure(figsize=(7, 6))
    plt.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
    plt.colorbar()
    plt.xticks(range(len(EMOTION_COLS)), EMOTION_COLS, rotation=45, ha="right")
    plt.yticks(range(len(EMOTION_COLS)), EMOTION_COLS)
    plt.title("Emotion Correlation Heatmap")
    plt.tight_layout()
    plt.savefig(outpath)
    plt.close()


def make_plots(df: pd.DataFrame, outdir: Path):
    outdir.mkdir(parents=True, exist_ok=True)
    correlation_heatmap(df, outdir / "correlation_heatmap.png")

    corr_pairs = [
        ("calmness", "tenderness", "H1 Calmness vs Tenderness"),
        ("calmness", "nostalgia", "H2 Calmness vs Nostalgia"),
        ("tenderness", "nostalgia", "H3 Tenderness vs Nostalgia"),
        ("power", "joyful_activation", "H4 Power vs Joyful Activation"),
        ("power", "amazement", "H5 Power vs Amazement"),
        ("joyful_activation", "amazement", "H6 Joyful Activation vs Amazement"),
        ("nostalgia", "sadness", "H7 Nostalgia vs Sadness"),
        ("calmness", "tension", "H14 Calmness vs Tension"),
        ("joyful_activation", "sadness", "H15 Joyful Activation vs Sadness"),
        ("solemnity", "joyful_activation", "H16 Solemnity vs Joyful Activation"),
    ]
    for x, y, title in corr_pairs:
        _scatter_with_fit(df, x, y, title, outdir / f"{x}_vs_{y}.png")

    interaction_pairs = [
        ("nostalgia", "sadness", "age", "H17 Nostalgia x Age -> Sadness"),
        ("power", "joyful_activation", "age", "H18 Power x Age -> Joyful Activation"),
        ("solemnity", "liked", "amazement", "H21 Solemnity x Amazement -> Liking"),
        ("tension", "disliked", "calmness", "H27 Tension x Calmness -> Disliked"),
    ]
    for x, y, moderator, title in interaction_pairs:
        _interaction_plot(df, x, y, moderator, title, outdir / f"{x}_x_{moderator}_to_{y}.png")
