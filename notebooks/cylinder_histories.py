"""From the repository root with the course Python environment active:
python notebooks/cylinder_histories.py notebooks/media
The bundled CSV contains the last five seconds of the three 25 s runs.
The script cylinder_reference.py reproduces the raw traces.
"""
from pathlib import Path
import numpy as np
from matplotlib.ticker import MaxNLocator
from bayesian_figures import panels, out
from figure_utils import save_theme_variants

history = np.loadtxt(Path(__file__).with_name("cylinder_histories.csv"), delimiter=",")
settings = np.loadtxt(Path(__file__).with_name("cylinder_settings.csv"), delimiter=",")



def traces():
    fig, original = panels(3, 4.35)
    for a in original:
        a.remove()
    axes = fig.subplots(2, 3, sharex=True, sharey="row")
    time = history[:, 0]
    for j, (amp, st) in enumerate(settings):
        title = "Stationary" if j == 0 else f"Sample {j}\n" + fr"$A={amp:.3f},\ \mathrm{{St}}={st:.4f}$"
        axes[0, j].set_title(title, fontsize=11)
        for k, symbol in enumerate(["L", "D"]):
            a = axes[k, j]
            values = history[:, 2*j+2-k]
            a.plot(time, values, color=f"C{k}", lw=1.1)
            a.axhline(values.mean(), color=axes[0, 0].xaxis.label.get_color(),
                      ls="--", lw=.85)
            a.set_xlim(20, 25)
            a.set_xticks([20, 22, 24, 25])
            a.grid(axis="y", alpha=.18, lw=.6)
            a.set_axisbelow(True)
            if j == 0:
                a.set_ylabel(fr"$C_{symbol}$")
        axes[1, j].set_xlabel(r"$t\;[\mathrm{s}]$")
    for row, limits, ticks in [(0, (-1, 1), np.arange(-1, 1.01, .5)),
                               (1, (2.8, 3.35), np.arange(2.8, 3.31, .1))]:
        values = history[:, 2-row::2]
        assert limits[0] <= values.min() and values.max() <= limits[1]
        axes[row, 0].set(yticks=ticks, ylim=limits)
    return fig


save_theme_variants(traces, out/"bo-histories.svg")


def comparison():
    """The final second resolves the oscillations. Five seconds define the means."""
    data = np.loadtxt(Path(__file__).with_name("cylinder_comparison.csv"), delimiter=",")
    fig, original = panels(2, 4.1)
    for a in original:
        a.remove()
    axes = fig.subplots(2, 1, sharex=True)
    visible = data[:, 0] >= 24
    for ax, symbol, column in zip(axes, ("L", "D"), (2, 1)):
        for i, label in enumerate(("Stationary cylinder", "Best BoTorch setting")):
            values = data[:, column+2*i]
            ax.plot(data[visible, 0], values[visible], color=f"C{i}", lw=1.35,
                    label=label, marker="o" if i == 0 else None, markevery=32, ms=3)
            if symbol == "D":
                ax.axhline(values.mean(), color=f"C{i}", ls="--", lw=1.15)
        ax.set_ylabel(fr"$C_{symbol}$")
        ax.set_xlim(24, 25)
        ax.margins(y=.10)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
    axes[0].legend(loc="lower center", bbox_to_anchor=(.5, 1), ncol=2, frameon=False)
    axes[1].set_xlabel(r"$t\;[\mathrm{s}]$")
    return fig


save_theme_variants(comparison, out/"bo-comparison.svg")
