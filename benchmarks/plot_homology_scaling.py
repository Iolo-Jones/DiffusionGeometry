"""Draw homology_*.png from homology_scaling.csv: `python -m benchmarks.plot_homology_scaling`."""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

HERE = Path(__file__).parent
BLUES = {1: "#8db9f3", 2: "#689fec", 4: "#418ae6", 8: "#166dde", 16: "#0f51a8", 32: "#083572"}
RIPSER = {"color": "#e32636", "lw": 2}
ALPHA = {"color": "#d99a00", "lw": 2, "ls": "-."}
GPU = {"color": "#00856f", "lw": 2, "ls": "--"}


def read():
    """Fastest time by method, dimension, degree, number of points and of workers."""
    # Other work on a shared machine only adds time, so take the fastest run.
    times = pd.read_csv(HERE / "homology_scaling.csv")
    return times.groupby(["method", "dimension", "degree", "n", "workers"]).seconds.min()


def one(times):
    """The times on one core or GPU."""
    return times.xs(1, level="workers")


def plot_scaling(times):
    """Time against points, and speed-up against cores or GPUs, for a torus in R³."""
    # GUDHI finds all degrees of an alpha complex at once.
    alpha = times["alpha", 3, 2]
    fig, axes = plt.subplots(2, 3, figsize=(12, 8), sharey="row", layout="constrained")
    for degree, (top, bottom) in enumerate(axes.T):
        ripser, torch = times["ripser", 3, degree], times["torch", 3, degree]
        for cores, colour in BLUES.items():
            label = f"DG, {cores} core{'s' * (cores > 1)}"
            torch.xs(cores, level="workers").plot(ax=top, color=colour, lw=2, label=label)
        gpu = times["A10", 3, degree]
        one(gpu).plot(ax=top, label="DG, 1 A10 GPU", **GPU)
        gpu.xs(4, level="workers").plot(ax=top, label="DG, 4 A10 GPUs", **GPU | {"ls": "-"})
        one(alpha).plot(ax=top, label="alpha complex, 1 core", **ALPHA)
        one(ripser).plot(ax=top, label="ripser, 1 core", **RIPSER)
        top.set(title=f"up to $H_{degree}$", xlabel="number of points $n$")
        top.loglog()

        cores = list(BLUES)
        bottom.plot(cores, cores, color="#8a8a8a", lw=1, ls=":")
        for power, style in ((4, ":"), (5, "--"), (6, "-")):
            style = {"color": BLUES[8], "lw": 2, "ls": style, "marker": "o"}
            n = 10**power
            bottom.plot(torch[n][1] / torch[n], label=f"DG, $n = 10^{power}$", **style)
        speedup = gpu[10**6][1] / gpu[10**6]
        bottom.plot(speedup, marker="D", label="DG on GPUs, $n = 10^6$", **GPU)
        n = ripser.xs(32, level="workers").index[0]
        bottom.plot(ripser[n][1] / ripser[n], marker="s", label=f"ripser, $n = {n}$", **RIPSER)
        speedup = alpha[10000][1] / alpha[10000]
        bottom.plot(speedup, marker="^", label="alpha, $n = 10^4$", **ALPHA)
        bottom.set(xlabel="cores or GPUs", xscale="log", yscale="log")
        bottom.set_xticks(cores, cores)
        bottom.set_yticks(cores, cores)
        bottom.minorticks_off()
        bottom.legend(frameon=False, loc="upper left")
    axes[0, 0].set_ylabel("compute time (s)")
    axes[1, 0].set_ylabel("speed-up over 1 core or GPU")
    lines = axes[0, 0].get_legend_handles_labels()
    fig.legend(*lines, loc="outside upper center", ncols=5, frameon=False)
    return fig


def plot_dimension(times):
    """Time up to H₂ against the dimension of the space, and the number of points in R⁵."""
    styles = {
        "torch": ("DG, 1 core", {"color": BLUES[8], "lw": 2}),
        "A10": ("DG, A10 GPU", GPU),
        "alpha": ("alpha complex, 1 core", ALPHA),
        "ripser": ("ripser, 1 core", RIPSER),
    }
    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True, layout="constrained")
    for method, (label, style) in styles.items():
        curves = one(times[method].xs(2, level="degree"))
        left.plot(curves.xs(1000, level="n"), marker="o", label=label, **style)
        right.plot(curves[5], marker="o", **style)
    left.set(xlabel="dimension of the space", title="1,000 points", yscale="log")
    left.set_ylabel("compute time up to $H_2$ (s)")
    right.set(xlabel="number of points $n$", title="5 dimensions", xscale="log")
    fig.legend(loc="outside upper center", ncols=4, frameon=False)
    return fig


def main():
    plt.rcParams.update({"font.family": "serif", "mathtext.fontset": "cm", "font.size": 11})
    for name, plot in {"scaling": plot_scaling, "dimension": plot_dimension}.items():
        fig = plot(read())
        for ax in fig.axes:
            ax.grid(alpha=0.25)
            ax.spines[["top", "right"]].set_visible(False)
        fig.savefig(HERE / f"homology_{name}.png", dpi=130)


if __name__ == "__main__":
    main()
