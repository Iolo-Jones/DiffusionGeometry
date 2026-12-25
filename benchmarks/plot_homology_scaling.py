"""Draw homology_*.png from homology_scaling.csv: `python -m benchmarks.plot_homology_scaling`."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).parent
BLUES = {1: "#8db9f3", 2: "#689fec", 4: "#418ae6", 8: "#166dde", 16: "#0f51a8", 32: "#083572"}
GREENS = {1: "#5cc2a8", 2: "#00856f", 4: "#00463a"}
RIPSER = {"color": "#e32636", "lw": 2}
ALPHA = {"color": "#d99a00", "lw": 2, "ls": "-."}
GPU = {"color": GREENS[2], "lw": 2, "ls": "--"}
POLYNOMIALS = " polynomials"


def read():
    """Fastest time by method, dimension, degree, number of points and of workers."""
    # Other work on a shared machine only adds time, so take the fastest run.
    times = pd.read_csv(HERE / "homology_scaling.csv")
    return times.groupby(["method", "dimension", "degree", "n", "workers"]).seconds.min()


def on(times, workers):
    """The times on this number of cores or GPUs."""
    return times.xs(workers, level="workers")


def plot_scaling(times, basis=""):
    """Time against points, and speed-up against cores, for a torus in R³."""
    # GUDHI finds all degrees of an alpha complex at once.
    alpha = times["alpha", 3, 2]
    fig, axes = plt.subplots(2, 3, figsize=(12, 8), sharey="row", layout="constrained")
    for degree, (top, bottom) in enumerate(axes.T):
        ripser, torch = times["ripser", 3, degree], times["torch" + basis, 3, degree]
        for cores, colour in BLUES.items():
            label = f"DG, {cores} core{'s' * (cores > 1)}"
            on(torch, cores).plot(ax=top, color=colour, lw=2, label=label)
        on(times["A10" + basis, 3, degree], 1).plot(ax=top, label="DG, A10 GPU", **GPU)
        on(alpha, 1).plot(ax=top, label="alpha complex, 1 core", **ALPHA)
        on(ripser, 1).plot(ax=top, label="ripser, 1 core", **RIPSER)
        top.set(title=f"up to $H_{degree}$", xlabel="number of points $n$")
        top.loglog()

        cores = list(BLUES)
        bottom.plot(cores, cores, color="#8a8a8a", lw=1, ls=":")
        for power, style in ((4, ":"), (5, "--"), (6, "-")):
            style = {"color": BLUES[8], "lw": 2, "ls": style, "marker": "o"}
            n = 10**power
            bottom.plot(torch[n][1] / torch[n], label=f"DG, $n = 10^{power}$", **style)
        n = on(ripser, 32).index[0]
        bottom.plot(ripser[n][1] / ripser[n], marker="s", label=f"ripser, $n = {n}$", **RIPSER)
        speedup = alpha[10000][1] / alpha[10000]
        bottom.plot(speedup, marker="^", label="alpha, $n = 10^4$", **ALPHA)
        bottom.set(xlabel="cores", xscale="log", yscale="log")
        bottom.set_xticks(cores, cores)
        bottom.set_yticks(cores, cores)
        bottom.minorticks_off()
        bottom.legend(frameon=False, loc="upper left")
    axes[0, 0].set_ylabel("compute time (s)")
    axes[1, 0].set_ylabel("speed-up over 1 core")
    lines = axes[0, 0].get_legend_handles_labels()
    fig.legend(*lines, loc="outside upper center", ncols=5, frameon=False)
    return fig


def plot_gpus(times):
    """Time and speed-up up to H₂ on several GPUs, against the number of points in R³."""
    fig, axes = plt.subplots(2, 2, figsize=(9, 7.5), sharex=True, sharey="row",
                             layout="constrained")
    for basis, power, (top, bottom) in (("", 1.5, axes[:, 0]), (POLYNOMIALS, 1, axes[:, 1])):
        curves = times["A10" + basis, 3, 2]
        for gpus, colour in GREENS.items():
            style = {"color": colour, "lw": 2, "marker": "o", "ms": 4}
            top.plot(on(curves, gpus), label=f"{gpus} A10 GPU{'s' * (gpus > 1)}", **style)
            bottom.plot(on(curves, 1) / on(curves, gpus), **style)
        last = on(curves, 1).index[-1]
        n = np.array([last / 100, last])
        guide = f"$n^{{{power}}}$" if power != 1 else "$n$"
        top.plot(n, 1.6 * curves[last][1] * (n / last) ** power, color="#8a8a8a", lw=1, ls=":")
        top.annotate(guide, (last / 10, 1.9 * curves[last][1] / 10**power), ha="right")
        top.set(title=f"{basis or ' eigenfunctions'}".strip(), xscale="log", yscale="log")
        bottom.set(xlabel="number of points $n$", ylim=(0, 4.2))
    axes[0, 0].set_ylabel("compute time up to $H_2$ (s)")
    axes[1, 0].set_ylabel("speed-up over 1 GPU")
    axes[0, 0].legend(frameon=False)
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
        curves = on(times[method].xs(2, level="degree"), 1)
        left.plot(curves.xs(1000, level="n"), marker="o", label=label, **style)
        right.plot(curves[5], marker="o", **style)
    left.set(xlabel="dimension of the space", title="1,000 points", yscale="log")
    left.set_ylabel("compute time up to $H_2$ (s)")
    right.set(xlabel="number of points $n$", title="5 dimensions", xscale="log")
    fig.legend(loc="outside upper center", ncols=4, frameon=False)
    return fig


def main():
    plt.rcParams.update({"font.family": "serif", "mathtext.fontset": "cm", "font.size": 11})
    times = read()
    figures = {
        "scaling": plot_scaling(times),
        "polynomials": plot_scaling(times, POLYNOMIALS),
        "gpus": plot_gpus(times),
        "dimension": plot_dimension(times),
    }
    for name, fig in figures.items():
        for ax in fig.axes:
            ax.grid(alpha=0.25)
            ax.spines[["top", "right"]].set_visible(False)
        fig.savefig(HERE / f"homology_{name}.png", dpi=130)


if __name__ == "__main__":
    main()
