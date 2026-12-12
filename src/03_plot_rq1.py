import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

RESULTS = "results"
FIG_DIR = os.path.join(RESULTS, "figures")
MARKERS = {"PrefixSpan": "o", "SPADE": "s", "GSP": "^"}


def style_support_axis(ax, levels):
    ax.set_xscale("log")
    ax.set_xticks(levels)
    ax.set_xticklabels([f"{x:g}" for x in levels])
    ax.minorticks_off()
    ax.set_xlabel("Minimum support (%)")
    ax.grid(alpha=0.3)


def main():
    os.makedirs(FIG_DIR, exist_ok=True)
    df = pd.read_csv(os.path.join(RESULTS, "rq1_benchmarks.csv"))
    lens = pd.read_csv(os.path.join(RESULTS, "rq1_pattern_lengths.csv"))
    levels = sorted(df["min_sup_pct"].unique() * 100)

    # Figure 1: runtime, memory, pattern count vs minimum support
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.3))
    for algo, g in df.groupby("algorithm"):
        g = g.sort_values("min_sup_pct")
        x = g["min_sup_pct"] * 100
        med, std = g["runtime_sec"].values, g["runtime_std"].values
        lower = np.minimum(std, med * 0.9)  # keep error bars valid on a log axis
        axes[0].errorbar(x, med, yerr=[lower, std], marker=MARKERS.get(algo, "o"),
                                          capsize=3, label=algo)
        axes[1].plot(x, g["peak_mem_mb"], marker=MARKERS.get(algo, "o"), label=algo)

    axes[0].set_yscale("log")
    axes[0].set_ylabel("Runtime (s, median +/- std)")
    axes[0].set_title("Runtime")
    axes[1].set_ylabel("Peak memory (MB, tracemalloc)")
    axes[1].set_title("Peak memory")

    counts = df[df["algorithm"] == "PrefixSpan"].sort_values("min_sup_pct")
    axes[2].plot(counts["min_sup_pct"] * 100, counts["pattern_count"],
                              marker="o", color="black")
    axes[2].set_yscale("log")
    axes[2].set_ylabel("Patterns found")
    axes[2].set_title("Pattern count (identical for all three)")

    for ax in axes:
        style_support_axis(ax, levels)
    axes[0].legend()
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "rq1_runtime_memory_patterns.png"), dpi=200)

    # Figure 2: pattern counts by length
    pivot = (lens.pivot(index="min_sup_pct", columns="length", values="count")
                      .fillna(0).sort_index())
    pivot.index = [f"{p * 100:g}%" for p in pivot.index]
    ax = pivot.plot(kind="bar", stacked=True, figsize=(6.5, 4.3), rot=0)
    ax.set_xlabel("Minimum support")
    ax.set_ylabel("Number of patterns")
    ax.set_title("Patterns by length")
    ax.legend(title="Length")
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "rq1_pattern_lengths.png"), dpi=200)
    print(f"Saved figures to {FIG_DIR}/")


if __name__ == "__main__":
    main()