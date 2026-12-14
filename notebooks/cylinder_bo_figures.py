"""OPENBLAS_NUM_THREADS=1 ml-cfd/bin/python notebooks/cylinder_bo_figures.py notebooks/media"""
from pathlib import Path
import subprocess
import tempfile
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patheffects as effects
from scipy.signal import find_peaks
from matplotlib.colors import BoundaryNorm, Normalize
from bayesian_figures import panels, out
from figure_utils import save_theme_variants
from bayesian_optimization_code import predict, A_MAX, ST_MAX, PRIOR_SD, XI
from scipy.stats import norm

rows = np.loadtxt(Path(__file__).with_name("cylinder_sequential.csv"), delimiter=",")
GRID = np.stack(np.meshgrid(np.linspace(0, A_MAX, 51), np.linspace(0, ST_MAX, 51)),
                axis=-1).reshape(-1, 2)


def scores(mean, sd, best):
    """Analytic one-point policies on the display grid."""
    delta = best - XI - mean
    z = delta / sd
    pi = norm.cdf(z)
    return pi, delta*pi + sd*norm.pdf(z), mean - 2*sd



X, y = rows[:, :2], rows[:, 4]
states = {n: predict(X[:n], y[:n], GRID) for n in [0, *range(8, 21)]}


# Equal widths on the colorbar represent unequal intervals in J. The central
# 20 bands resolve differences of 0.025 near the measured minimum.
def minimum_scale(low):
    edges = np.r_[np.linspace(low, 3., 15), np.linspace(3., 3.5, 21)[1:],
                  np.linspace(3.5, 4., 10)[1:], np.linspace(4., 16., 10)[1:]]
    return BoundaryNorm(edges, ncolors=256)


cost = minimum_scale(2.3)
lcb = minimum_scale(1.9)
for values in [y, *(m for m, _ in states.values())]:
    assert cost.vmin <= values.min() and values.max() < cost.vmax
ei_max = max(scores(*states[n], y[:n].min())[1].max() for n in range(8, 21))
ei_norm = Normalize(0, np.ceil(ei_max*100)/100)


def shedding_reference():
    t, lift = np.loadtxt(Path(__file__).with_name("stationary_lift.csv"), delimiter=",").T
    peaks = find_peaks(lift, distance=110)[0]
    return 1/np.diff(t[peaks]).mean()


F_SHED = shedding_reference()


def mark_shedding(a):
    line = a.axhline(F_SHED*.1/1.0, color="white", lw=1.0, ls=(0, (5, 4)), zorder=1.5)
    line.set_path_effects([effects.Stroke(linewidth=2.2, foreground="black"), effects.Normal()])


def colorbar(a, field):
    scale = field.norm
    ticks = ([scale.vmin, 3., 3.5, 4., scale.vmax] if isinstance(scale, BoundaryNorm)
             else np.linspace(scale.vmin, scale.vmax, 3))
    bar = a.inset_axes([0, -.355, 1, .055])
    cb = a.figure.colorbar(field, cax=bar, orientation="horizontal", spacing="uniform",
                           ticks=ticks, format="%.3g")
    cb.minorticks_off()


def mark_minimum(a, point):
    # A two-tone ring keeps the value at the center visible in either theme.
    for color, width in [("black", 3.4), ("white", 1.6)]:
        a.scatter(*point, s=208, facecolors="none", edgecolors=color, lw=width,
                  clip_on=False, zorder=7)


def plane(a, values, norm, title, observed, proposed=()):
    minimizing = isinstance(norm, BoundaryNorm)
    levels = norm.boundaries if minimizing else np.linspace(norm.vmin, norm.vmax, 21)
    assert norm.vmin <= values.min() and values.max() <= norm.vmax + 1e-10
    field = a.contourf(*GRID.T.reshape(2, 51, 51), values.reshape(51, 51),
                       levels=levels, norm=norm, cmap="magma_r" if minimizing else "magma")
    a.set(aspect=A_MAX/ST_MAX, xlim=(-.035*A_MAX, 1.035*A_MAX), ylim=(-.035*ST_MAX, 1.035*ST_MAX),
          xlabel=r"$A$", title=title, xticks=[0, 1, 2, 3], yticks=[0, .4, .8, 1.2])
    mark_shedding(a)
    a.scatter(*observed.T, s=22, facecolor="white", edgecolor="black", lw=.85)
    if len(proposed):
        assert len(proposed) == 1
        a.scatter(*proposed.T, marker="*", s=145,
                  clip_on=False, zorder=5, c="C9", edgecolor="black")
    colorbar(a, field)
    return field


def policies():
    fig, axes = panels(3, 3.2)
    fig.set_layout_engine(None)
    fig.subplots_adjust(left=.085, right=.96, bottom=.31, top=.88, wspace=.32)
    arrays = scores(*states[8], y[:8].min())
    for i, (a, v, title) in enumerate(zip(axes, arrays, ["Highest PI", "Highest EI", "Lowest LCB"])):
        valid = (GRID > 0).all(axis=1)
        for point in X[:8]:
            valid &= np.linalg.norm(GRID-point, axis=1) > 1e-8
        j = np.argmax(np.where(valid, -v if i == 2 else v, -np.inf))
        scale = lcb if i == 2 else Normalize(v.min(), v.max())
        plane(a, v, scale, title, X[:8], GRID[[j]])
    axes[0].set_ylabel(r"$\mathrm{St}$")
    return fig


def landscape():
    fig, (a, b) = panels(2, 3.65)
    fig.set_layout_engine(None)
    fig.subplots_adjust(left=.09, right=.97, bottom=.32, top=.90, wspace=.24)
    a.set(aspect=A_MAX/ST_MAX, xlim=(-.035*A_MAX, 1.035*A_MAX), ylim=(-.035*ST_MAX, 1.035*ST_MAX),
          xticks=[0, 1, 2, 3], yticks=[0, .4, .8, 1.2],
          xlabel=r"$A$", ylabel=r"$\mathrm{St}$", title="Simulated cost")
    mark_shedding(a)
    dots = a.scatter(*X.T, c=y, norm=cost, cmap="magma_r", s=78,
                     edgecolor=plt.rcParams["text.color"], lw=.7)
    colorbar(a, dots)
    mark_minimum(a, X[y.argmin()])
    mean = states[20][0]
    plane(b, mean, cost, "Posterior mean", X)
    mark_minimum(b, GRID[mean.argmin()])
    b.set_ylabel(r"$\mathrm{St}$")
    return fig


def snapshot(n, phase):
    fig, axes = panels(3, 3.55)
    # Fixed axes keep the parameter domain stationary between decisions.
    fig.set_layout_engine(None)
    fig.subplots_adjust(left=.085, right=.96, bottom=.30, top=.80, wspace=.32)
    mean, sd = states[n]
    m = 8 if phase == "Initial design" else n
    proposals = X[n:n+1] if phase == "Next trial" else []
    plane(axes[0], mean, cost, "Mean cost", X[:m], proposals)
    axes[0].set_ylabel(r"$\mathrm{St}$")
    plane(axes[1], sd, Normalize(0, PRIOR_SD), "Std. deviation", X[:m], proposals)
    if n:
        ei = scores(mean, sd, y[:n].min())[1]
        plane(axes[2], ei, ei_norm, "Single-point EI", X[:m], proposals)
    else:
        axes[2].axis("off")
        axes[2].text(.5, .5, "EI needs a best\nobserved cost.", ha="center",
                     va="center", transform=axes[2].transAxes)
    heading = f"Trial {n+1} proposed" if len(proposals) else phase
    fig.suptitle(fr"{heading} $\quad$ {m} of 20 completed", fontsize=13, y=.98)
    return fig


def summary():
    return snapshot(8, "Next trial")


def update():
    return snapshot(9, "Next trial")


for draw in [policies, landscape, summary, update]:
    save_theme_variants(draw, out/f"bo-{draw.__name__}.svg")

frames = [(0, "Prior"), (0, "Initial design")]
for n in range(8, 20):
    frames += [(n, "Posterior"), (n, "Next trial")]
frames.append((20, "Budget exhausted"))
with tempfile.TemporaryDirectory() as tmp:
    for i, (n, phase) in enumerate(frames):
        save_theme_variants(lambda: snapshot(n, phase), Path(tmp)/f"{i:02}.png", dpi=210)
    for mode in ["light", "dark"]:
        subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-framerate", "2/3",
                        "-i", f"{tmp}/%02d-{mode}.png", "-vf",
                        "pad=ceil(iw/2)*2:ceil(ih/2)*2,fps=24", "-pix_fmt", "yuv420p",
                        "-c:v", "libx264", "-threads", "3", "-crf", "16",
                        "-movflags", "+faststart", str(out/f"bo-search-{mode}.mp4")],
                       check=True)
