"""Reproduce the conceptual sketches: python notebooks/reduced_order_modeling_figures.py notebooks/media"""
import argparse
from io import BytesIO
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt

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


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    folder = parser.parse_args().output
    with mpl.rc_context(figure_style()):
        probe = plt.figure()
        probe.text(.2, .5, r"Coordinates $\hat\mathbf{z}_{k+1}$")
        probe.savefig(BytesIO(), format="svg")
        plt.close(probe)
    for name, draw in [("workflow", workflow), ("families", families)]:
        save_theme_variants(draw, folder / f"rom-{name}.svg")
