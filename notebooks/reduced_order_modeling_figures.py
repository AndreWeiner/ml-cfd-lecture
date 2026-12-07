"""Reproduce the conceptual sketches: python notebooks/reduced_order_modeling_figures.py notebooks/media"""
import argparse
from io import BytesIO
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

from figure_style import WIDTH_MM, figure_style
from figure_utils import save_theme_variants


def canvas(height):
    mpl.rcParams.update(figure_style())
    mpl.rcParams["axes.prop_cycle"] = mpl.rcParamsDefault["axes.prop_cycle"]
    fig = plt.figure(figsize=(WIDTH_MM["double"] / 25.4, height))
    ax = fig.add_axes((0, 0, 1, 1), xlim=(0, 1), ylim=(0, 1))
    ax.axis("off")
    return fig, ax


def workflow():
    fig, ax = canvas(2.5)
    rows = [
        (.64, ["Snapshot", "Training coordinates", r"Fit predictor $g$"],
         [r"$\mathbf{x}_i$", r"$\mathbf{z}_i=E(\mathbf{x}_i)$", r"$(\mathbf{q}_i,\mathbf{z}_i)$"],
         ["Encode", "Pair with query"]),
        (.19, ["New query", "Predicted coordinates", "Reconstructed field"],
         [r"$\mathbf{q}$", r"$\hat\mathbf{z}=g(\mathbf{q})$", r"$\hat\mathbf{x}=D(\hat\mathbf{z})$"],
         ["Predict", "Decode"]),
    ]
    centers = [.14, .50, .86]
    for (y, labels, symbols, actions), heading in zip(rows, ["Training", "Prediction"]):
        ax.text(.025, y+.28, heading, weight="bold", va="center")
        for x, label, symbol in zip(centers, labels, symbols):
            ax.text(x, y+.05, symbol, ha="center", va="center", fontsize=13)
            ax.text(x, y-.08, label, ha="center", va="center")
        for i, action in enumerate(actions):
            left, right = centers[i]+.095, centers[i+1]-.10
            ax.annotate("", (right, y+.05), (left, y+.05),
                        arrowprops=dict(arrowstyle="->", color="C0", lw=1.6))
            ax.text((left+right)/2, y+.13, action, ha="center", fontsize=10)
    return fig


def families():
    fig, ax = canvas(2.8)
    # A branch denotes the kind of output; the leaves name the five model families.
    ax.text(.025, .90, "Prediction target", weight="bold")
    ax.text(.51, .90, "Model family", weight="bold")
    for y, name in [(.74, "One steady field"), (.37, "A sequence of fields")]:
        ax.text(.025, y, name, va="center")
    leaves = [
        (.74, "Steady parametric"),
        (.58, "Time-dependent"),
        (.44, "Time-dependent with forcing"),
        (.30, "Time-dependent with parameters"),
        (.16, "Time-dependent with parameters and forcing"),
    ]
    ax.plot([.30, .48], [.74, .74], color="C0")
    ax.plot([.30, .36], [.37, .37], color="C1")
    ax.plot([.36, .36], [.16, .58], color="C1")
    for i, (y, name) in enumerate(leaves):
        if i:
            ax.plot([.36, .48], [y, y], color="C1")
        ax.text(.51, y, name, va="center")
    return fig


def dmd_spectrum(frequency=False):
    mpl.rcParams.update(figure_style())
    mpl.rcParams["axes.prop_cycle"] = mpl.rcParamsDefault["axes.prop_cycle"]
    fig, (plane, trace) = plt.subplots(
        1, 2, figsize=(WIDTH_MM["double"] / 25.4, 2.85),
        gridspec_kw={"width_ratios": [1, 1.4]}, layout="constrained")
    neutral = mpl.rcParams["text.color"]
    angle = np.linspace(0, 2 * np.pi, 240)
    plane.plot(np.cos(angle), np.sin(angle), color=neutral, lw=0.9)
    if frequency:
        examples = [(1., np.pi / d, rf"$\pi/{d}$") for d in (8, 4, 2)]
    else:
        examples = [(r, np.pi / 4, f"{r:g}") for r in (.85, 1., 1.1)]
        theta = np.pi / 4
        plane.plot([0, 1.25*np.cos(theta)], [0, 1.25*np.sin(theta)],
                   color=neutral, lw=0.8, ls=":")
        plane.plot(.34*np.cos(angle[angle <= theta]), .34*np.sin(angle[angle <= theta]),
                   color=neutral, lw=0.9)
        plane.text(.38, .08, r"$\theta$")
    steps = np.arange(17)
    for i, ((radius, theta, label), marker) in enumerate(zip(examples, ["o", "s", "^"])):
        value = radius * np.exp(1j * theta)
        if frequency:
            plane.plot([0, value.real], [0, value.imag], color=f"C{i}", lw=.8, ls=":")
        color = f"C{i}"
        plane.plot([value.real], [value.imag], marker=marker, color=color, ms=5)
        trace.plot(steps, (value**steps).real, marker=marker, color=color,
                   ms=3, label=label)
    plane.axhline(0, color=neutral, lw=.5)
    plane.axvline(0, color=neutral, lw=.5)
    plane.set(aspect="equal", xlim=(-1.2, 1.2), ylim=(-1.2, 1.2),
              xlabel=r"$\mathrm{Re}(\lambda)$", ylabel=r"$\mathrm{Im}(\lambda)$")
    trace.set(xlabel=r"Time step $n$", ylabel=r"$\mathrm{Re}(\lambda^n)$",
              xticks=[0, 4, 8, 12, 16])
    if frequency:
        trace.legend(title=r"$\theta$", ncol=3, loc="lower center",
                     bbox_to_anchor=(.5, 1), frameon=False, handlelength=1, columnspacing=.8)
    else:
        trace.legend(title=r"$|\lambda|$", frameon=False, loc="upper left")
    return fig


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    folder = parser.parse_args().output
    with mpl.rc_context(figure_style()):
        probe = plt.figure()
        probe.text(.2, .5, r"Coordinates $\hat\mathbf{z}_{k+1}$")
        probe.savefig(BytesIO(), format="svg")
        plt.close(probe)
    for name, draw in [("workflow", workflow), ("families", families), ("dmd-spectrum", dmd_spectrum),
                       ("dmd-frequency", lambda: dmd_spectrum(frequency=True))]:
        save_theme_variants(draw, folder / f"rom-{name}.svg")
