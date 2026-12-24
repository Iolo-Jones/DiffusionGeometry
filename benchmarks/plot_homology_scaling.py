"""Draw homology_scaling.png from its csv file: `python -m benchmarks.plot_homology_scaling`."""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

HERE = Path(__file__).parent
RED, GOLD = "#e32636", "#d99a00"
BLUES = {1: "#8db9f3", 2: "#689fec", 4: "#418ae6", 8: "#166dde", 16: "#0f51a8", 32: "#083572"}


def main():
    times = pd.read_csv(HERE / "homology_scaling.csv").query("dimension == 3")
    # Other work on a shared machine only adds time, so take the fastest run.
    times = times.groupby(["method", "degree", "n", "cores"]).seconds.min()
    plt.rcParams.update({"font.family": "serif", "mathtext.fontset": "cm", "font.size": 11})
    # GUDHI finds all degrees of an alpha complex at once.
    alpha = times["alpha", 2]
    fig, axes = plt.subplots(2, 3, figsize=(12, 8), sharey="row", layout="constrained")
    for degree, (top, bottom) in enumerate(axes.T):
        ripser, torch = times["ripser", degree], times["torch", degree]
        for cores, colour in BLUES.items():
            label = f"DG, {cores} core{'s' * (cores > 1)}"
            torch.xs(cores, level="cores").plot(ax=top, color=colour, lw=2, label=label)
        ripser.xs(1, level="cores").plot(ax=top, color=RED, lw=2, label="ripser, 1 core")
        alpha.xs(1, level="cores").plot(ax=top, color=GOLD, lw=2, ls="-.", label="alpha, 1 core")
        top.set(title=f"up to $H_{degree}$", xlabel="number of points $n$", xscale="log", yscale="log")

        cores = list(BLUES)
        bottom.plot(cores, cores, color="#8a8a8a", lw=1, ls=":")
        for n, style in ((10000, "--"), (100000, "-")):
            speedup = torch[n][1] / torch[n]
            bottom.plot(speedup, color=BLUES[8], lw=2, ls=style, marker="o", label=f"DG, $n$ = {n:,}")
        n = ripser.xs(32, level="cores").index[0]
        bottom.plot(ripser[n][1] / ripser[n], color=RED, lw=2, marker="s", label=f"ripser, $n$ = {n:,}")
        speedup = alpha[10000][1] / alpha[10000]
        bottom.plot(speedup, color=GOLD, lw=2, ls="-.", marker="^", label="alpha, $n$ = 10,000")
        bottom.set(xlabel="cores", xscale="log", yscale="log")
        bottom.set_xticks(cores, cores)
        bottom.set_yticks(cores, cores)
        bottom.minorticks_off()
        bottom.legend(frameon=False, loc="upper left")
    axes[0, 0].set_ylabel("compute time (s)")
    axes[1, 0].set_ylabel("speed-up over 1 core")
    for ax in axes.flat:
        ax.grid(alpha=0.25)
        ax.spines[["top", "right"]].set_visible(False)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside upper center", ncols=4, frameon=False)
    fig.savefig(HERE / "homology_scaling.png", dpi=130)


if __name__ == "__main__":
    main()
