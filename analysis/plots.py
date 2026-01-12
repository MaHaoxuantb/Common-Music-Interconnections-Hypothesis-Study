import matplotlib.pyplot as plt
import numpy as np


def scatter_with_fit(df, x, y, title=None):
    data = df[[x, y]].dropna()
    if data.empty:
        return
    plt.figure(figsize=(6, 4))
    plt.scatter(data[x], data[y], alpha=0.5)
    m, b = np.polyfit(data[x], data[y], 1)
    x_line = np.linspace(data[x].min(), data[x].max(), 100)
    plt.plot(x_line, m * x_line + b, color="red", linewidth=1)
    plt.xlabel(x)
    plt.ylabel(y)
    plt.title(title or f"{x} vs {y}")
    plt.tight_layout()
    plt.show()


def correlation_heatmap(df, columns, title="Correlation heatmap"):
    data = df[columns].dropna()
    if data.empty:
        return
    corr = data.corr()
    plt.figure(figsize=(8, 6))
    plt.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
    plt.colorbar()
    plt.xticks(range(len(columns)), columns, rotation=45, ha="right")
    plt.yticks(range(len(columns)), columns)
    plt.title(title)
    plt.tight_layout()
    plt.show()
