import csv
import matplotlib.pyplot as plt
import numpy as np
from collections import defaultdict

def read_csv(file_path):
    """Reads a CSV file and returns its content as a list of dictionaries."""
    with open(file_path, mode='r', newline='', encoding='utf-8') as csvfile:
        reader = csv.DictReader(csvfile)
        data = []
        for row in reader:
            # Normalize keys and values by stripping surrounding whitespace
            cleaned = {
                (k.strip() if isinstance(k, str) else k): (v.strip() if isinstance(v, str) else v)
                for k, v in row.items()
            }
            data.append(cleaned)
    return data

def plot_data(x, y, title='Data Plot', xlabel='X-axis', ylabel='Y-axis'):
    """Plots the given x and y data."""
    plt.figure(figsize=(10, 6))
    plt.plot(x, y, marker='o')
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.grid(True)
    plt.show()

def plot_boxplot(categories, group_moods, title='Mood distribution by Mother Tongue', xlabel='Mother Tongue', ylabel='Mood', counts=None, global_percentiles=None):
    """Plots a box-and-whisker chart per category, styled faint ('whisper')."""
    plt.figure(figsize=(10, 6))
    data = [group_moods.get(mt, []) for mt in categories]

    bplot = plt.boxplot(
        data,
        labels=categories,
        patch_artist=True,     # enable filled boxes
        showfliers=False,      # hide outliers to keep whisper style clean
        showmeans=True,        # show mean markers
        meanprops=dict(marker='o', markersize=4, markerfacecolor='#1f77b4', markeredgecolor='none', alpha=0.5)
    )

    # global whisker/box styles (whisper)
    for box in bplot['boxes']:
        box.set_edgecolor('gray')
        box.set_linewidth(1.2)
        box.set_alpha(0.20)  # soft fill
        box.set_facecolor('#1f77b4')  # base color (alpha controls whisper)
    for whisker in bplot['whiskers']:
        whisker.set_color('gray')
        whisker.set_linestyle('--')
        whisker.set_linewidth(1.0)
        whisker.set_alpha(0.4)
    for cap in bplot['caps']:
        cap.set_color('gray')
        cap.set_linestyle('--')
        cap.set_linewidth(1.0)
        cap.set_alpha(0.4)
    for median in bplot['medians']:
        median.set_color('#555555')
        median.set_linewidth(1.3)
        median.set_alpha(0.8)

    # tint boxes for small groups (≤10)
    if counts:
        for box, n in zip(bplot['boxes'], counts):
            if n <= 10:
                box.set_alpha(0.12)   # lighter for small-sample groups

    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.xticks(rotation=45, ha='right')
    plt.grid(axis='y', linestyle='--', alpha=0.5)

    # optional faint 25/75 guides
    if global_percentiles:
        p25, p75 = global_percentiles
        ax = plt.gca()
        if p25 is not None:
            ax.axhline(p25, color='gray', linestyle='--', linewidth=1.0, alpha=0.25, zorder=3)
        if p75 is not None:
            ax.axhline(p75, color='gray', linestyle='--', linewidth=1.0, alpha=0.25, zorder=3)

    plt.tight_layout()
    plt.show()

def moods_by_mother_tongue(data):
    """Calculates average mood by mother tongue."""
    mood_totals = {}  # { mother_tongue: (sum, count) }
    # collect all moods to compute overall 25% and 75%
    all_moods = []
    group_moods = defaultdict(list)
    for row in data:
        mt = (row.get('mother tongue') or '').strip()
        raw_mood = row.get('mood', '')
        try:
            mood_val = float(raw_mood)
        except (ValueError, TypeError):
            continue
        total, count = mood_totals.get(mt, (0.0, 0))
        mood_totals[mt] = (total + mood_val, count + 1)
        all_moods.append(mood_val)
        group_moods[mt].append(mood_val)

    avg_by_mt = {mt: (total / count) for mt, (total, count) in mood_totals.items() if count > 0}

    # Sort by average mood (descending)
    sorted_pairs = sorted(avg_by_mt.items(), key=lambda item: item[1], reverse=True)
    categories = [mt for mt, avg in sorted_pairs]
    # values = [avg for mt, avg in sorted_pairs]  # values not used in boxplot

    # counts per category, aligned to categories
    counts = [mood_totals.get(mt, (0, 0))[1] for mt in categories]

    # compute overall percentiles (optional global guides)
    p25 = np.percentile(all_moods, 25) if all_moods else None
    p75 = np.percentile(all_moods, 75) if all_moods else None

    # replace bar chart with box-and-whisker
    plot_boxplot(
        categories,
        group_moods,
        title='Mood distribution by Mother Tongue',
        xlabel='Mother Tongue',
        ylabel='Mood',
        counts=counts,
        global_percentiles=(p25, p75)
    )

if __name__ == "__main__":
    data = read_csv('data.csv')
    moods_by_mother_tongue(data)