"""From course root: ml-cfd/bin/python notebooks/bayesian_figures.py notebooks/media"""
import sys
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import norm
from figure_style import WIDTH_MM, figure_style
from figure_utils import save_theme_variants
from bayesian_optimization_code import kernel, condition

out = Path(sys.argv[1])
out.mkdir(exist_ok=True, parents=True)
rng = np.random.default_rng(42)
samples = rng.multivariate_normal([1, 1], [[.01, .0054], [.0054, .0036]], 700)
# Preserve the 50 posterior draws used in the original bell curve.
draws = rng.normal(size=66)[-50:]
x = np.linspace(-4, 4, 201)
u, v = np.meshgrid(x, x)


def panels(n, height=2.65):
    plt.rcParams.update(figure_style(use_tex=True))
    plt.rcParams["text.latex.preamble"] = r"\usepackage{amsmath}"
    plt.rcParams["axes.prop_cycle"] = plt.rcParamsDefault["axes.prop_cycle"]
    return plt.subplots(1, n, figsize=(WIDTH_MM["double"]/25.4, height),
                        layout="constrained")


def credible():
    fig, ax = panels(1, 3.05)
    z = norm.ppf(.975)
    central = np.linspace(-z, z, 401)
    ax.fill_between(central, norm.pdf(central), color="C0", alpha=.30)
    ax.plot(x, norm.pdf(x), color="C0")
    ax.vlines([-z, z], 0, norm.pdf(z), color="C3", ls="--")
    ax.scatter(draws, np.full_like(draws, .01), color="C1", alpha=.65, s=16)
    ax.text(0, .18, r"$95\%$", ha="center", va="center", fontsize=14)
    for sign in (-1, 1):
        ax.annotate(r"$2.5\%$", xy=(sign*2.15, .017), xytext=(sign*2.65, .103),
                    ha="center", arrowprops=dict(arrowstyle="->", lw=.9,
                                                color=plt.rcParams["text.color"]))
    ax.set(xticks=[-z, 0, z], xticklabels=[r"$\mu-1.96\sigma$", r"$\mu$", r"$\mu+1.96\sigma$"],
           xlabel=r"$x$", ylabel=r"$p_X(x\mid\mathcal D)$", yticks=[],
           xlim=(-3.8, 3.8), ylim=(0, .43))
    return fig


def population():
    fig, axes = panels(2, 3.55)
    grid = np.linspace(.65, 1.35, 241)
    h, w = np.meshgrid(grid, grid)
    points = np.stack([w-1, h-1], axis=-1)
    cov = np.array([[.01, .0054], [.0054, .0036]])
    for a, metric, limit, title in zip(axes, [np.eye(2), np.linalg.inv(cov)],
                                        [.35, 7], ["Euclidean", "Mahalanobis"]):
        distance = np.sqrt(((points @ metric)*points).sum(axis=-1))
        field = a.contourf(w, h, distance, np.linspace(0, limit, 15),
                           cmap="magma", extend="max")
        fig.colorbar(field, ax=a, orientation="horizontal", pad=.04,
                     ticks=np.linspace(0, limit, 6), aspect=30)
        a.scatter(*samples.T, s=6, c="C1", alpha=.55)
        for point, label, marker, color in [([1.2, 1.12], "A", "+", "C2"),
                                            ([.86, 1.03], "B", "*", "C0"),
                                            ([1, 1], "", "x", "C3")]:
            a.plot(*point, marker, color=color, ms=12, mew=2)
            a.annotate(label, point, xytext=(6, 6), textcoords="offset points",
                       color="white", bbox=dict(fc="black", alpha=.75, pad=1))
        a.set(aspect="equal", xlabel=r"Weight $W/\mu_W$", ylabel=r"Height $H/\mu_H$",
              xlim=(.65, 1.35), ylim=(.65, 1.35), title=title+" distance")
    return fig


def density(a, mean, cov):
    delta = np.stack([u-mean[0], v-mean[1]], axis=-1)
    d2 = ((delta @ np.linalg.inv(cov))*delta).sum(axis=-1)
    pdf = np.exp(-d2/2)/(2*np.pi*np.sqrt(np.linalg.det(cov)))
    field = a.contourf(u, v, pdf, np.linspace(0, .20, 21), cmap="magma")
    a.set(aspect="equal", xticks=[-3, 0, 3], yticks=[-3, 0, 3])
    return field


def shapes():
    fig, axes = panels(4, 4.1)
    fig.set_layout_engine(None)
    fig.subplots_adjust(left=.085, right=.985, bottom=.31, top=.72, wspace=.12)
    for a, mean, cov in zip(axes, [[0, 0], [0, 0], [1, 1.5], [0, -1]],
                            [[[1, 0], [0, 1]], [[2, 0], [0, .5]],
                             [[1, -.4], [-.4, 1]], [[.8, .2], [.2, 1]]]):
        field = density(a, mean, cov)
        center = a.get_position().x0 + a.get_position().width/2
        fig.text(center, .925, fr"$\boldsymbol{{\mu}}=\begin{{pmatrix}}{mean[0]}\\{mean[1]}\end{{pmatrix}}$",
                 ha="center", va="center", fontsize=10)
        fig.text(center, .79,
                 fr"$\boldsymbol{{\Sigma}}=\begin{{pmatrix}}{cov[0][0]}&\hspace{{0.45em}}{cov[0][1]}\\{cov[1][0]}&\hspace{{0.45em}}{cov[1][1]}\end{{pmatrix}}$",
                 ha="center", va="center", fontsize=10)
        a.set_xlabel(r"$x_1$")
        if a is axes[0]:
            a.set_ylabel(r"$x_2$")
        else:
            a.tick_params(labelleft=False)
    fig.colorbar(field, cax=fig.add_axes([.16, .155, .74, .038]), orientation="horizontal",
                 label=r"$p(x_1,x_2)$", ticks=np.arange(0, .201, .05))
    return fig


joint = np.array([[1.5, .5], [.5, 1.]])
cuts = [(1, .5, "C0", "--"), (0, -1.5, "C1", "-.")]


def sliced_density(a):
    density(a, [0, 0], joint)
    a.set(xlabel=r"$x_1$", ylabel=r"$x_2$", title="Joint density")
    for i, t, c, ls in cuts:
        (a.axhline if i else a.axvline)(t, color=c, ls=ls)


def slices():
    fig, (a, b) = panels(2, 3.15)
    sliced_density(a)
    for i, t, c, ls in cuts:
        m, k = condition(np.zeros(2), joint, [i], [t])
        b.plot(x, norm.pdf(x, m[1-i], np.sqrt(k[1-i, 1-i])), color=c, ls=ls,
               label=fr"$p(x_{2-i}\mid X_{i+1}={t})$")
    b.set(xlabel=r"$x_i$", ylabel="Density", title="Conditional densities", ylim=(0, .65))
    b.legend(frameon=False, loc="upper right", fontsize=10)
    return fig


def bars2():
    fig, axes = panels(3, 2.9)
    axes[0].get_subplotspec().get_gridspec().set_width_ratios([2, 1, 1])
    sliced_density(axes[0])
    for a, (i, t, c, ls) in zip(axes[1:], cuts):
        m, k = condition(np.zeros(2), joint, [i], [t])
        a.errorbar(2-i, m[1-i], 1.96*np.sqrt(k[1-i, 1-i]), fmt="o", color=c, capsize=6)
        a.plot(i+1, t, "o", color="C3")
        a.set(xticks=[1, 2], xticklabels=["$X_1$", "$X_2$"], ylim=(-4, 4),
              xlim=(.5, 2.5), title=fr"$X_{i+1}={t}$", yticks=[-3, 0, 3])
    return fig


def bars5():
    fig, axes = panels(3, 3)
    for a, title, prior in zip(axes, ["Prior", "Independent", "Correlated"],
                                [np.eye(5), np.eye(5), kernel(np.arange(5), 1.2)]):
        m, k = np.zeros(5), prior
        if a is not axes[0]:
            m, k = condition(m, k, [1], [1])
            a.plot(2, 1, "o", color="C3", zorder=5)
        ticks = np.arange(1, 6)
        a.errorbar(ticks, m, 1.96*np.sqrt(k.diagonal()), fmt="o", capsize=5)
        a.set(xticks=ticks, xlabel=r"Index $i$", ylim=(-2.5, 4.5),
              yticks=[-2, -1, 0, 1, 2], xlim=(.4, 5.6), title=title)
        inset = a.inset_axes([.35, .74, .30, .24])
        inset.imshow(k, cmap="magma", vmin=-.3, vmax=1, interpolation="nearest")
        inset.set(xticks=[], yticks=[])
    axes[0].set_ylabel(r"$X_i$")
    return fig


def process():
    fig, axes = panels(2, 2.85)
    for a, n in zip(axes, [5, 200]):
        grid = np.r_[np.linspace(1, 2, (n-1)//4, endpoint=False), np.linspace(2, 5, n-(n-1)//4)]
        m, k = condition(np.zeros(n), kernel(grid, 1.2), [(n-1)//4], [1])
        half = 1.96*np.sqrt(k.diagonal())
        if n == 5:
            a.errorbar(grid, m, half, fmt="o", capsize=5)
        else:
            a.fill_between(grid, m-half, m+half, alpha=.3)
            a.plot(grid, m)
        a.plot(2, 1, "o", color="C3", zorder=5)
        a.set(xticks=range(1, 6), xlabel=r"$x$", ylabel=r"$f(x)$",
              ylim=(-2.3, 2.6), xlim=(.8, 5.2), title=f"{n} prediction locations")
    return fig


def kernels():
    fig, axes = panels(3, 2.85)
    for a, length, scale in zip(axes, [1, 2, 1], [1, 1, .5]):
        field = a.contourf(u, v, scale**2*kernel(x, length),
                           np.linspace(0, 1, 21), cmap="magma")
        a.set(aspect="equal", xlabel=r"$x$", ylabel=r"$x'$",
              title=fr"$\ell={length},\ s_f={scale}$")
    fig.colorbar(field, ax=axes, orientation="horizontal", label=r"$k(x,x')$",
                 fraction=.075, aspect=40)
    return fig


def sensitivity():
    fig, axes = panels(3, 2.5)
    grid = np.linspace(1, 5, 200)
    for a, length, scale in zip(axes, [1, 2, 1], [1, 1, .5]):
        corr = np.exp(-.5*((grid-2)/length)**2)
        half = 1.96*scale*np.sqrt(1-corr**2)
        a.fill_between(grid, corr-half, corr+half, alpha=.3)
        a.plot(grid, corr)
        a.plot(2, 1, "o", color="C3")
        a.set(xticks=range(1, 6), xlabel=r"$x$", ylim=(-2.2, 2.5),
              title=fr"$\ell={length},\ s_f={scale}$")
    axes[0].set_ylabel(r"$f(x)$")
    return fig


def acquisition():
    fig, axes = panels(3, 2.6)
    y = np.linspace(.6, 2.4, 400)
    pdf = norm.pdf(y, 1.5, .25)
    for a, title in zip(axes, ["Probability", "Expected gain", "Lower bound"]):
        a.set(xlabel=r"Possible cost $y$", title=title, ylim=(0, 1.95), yticks=[])
        a.plot(y, pdf, color="C0")
        if a is axes[2]:
            for pos, lab, c in [(1.5, "$m$", "C7"), (1., "$m-2s$", "C3")]:
                a.axvline(pos, ymax=.82, color=c, ls="--")
                a.text(pos, 1.7, lab, ha="center")
        else:
            a.axvline(1.35, ymax=.82, color="C3", ls="--")
            a.text(1.35, 1.7, r"$b-\xi$", ha="center")
            if a is axes[0]:
                a.fill_between(y, pdf, where=y<1.35, color="C4", alpha=.55)
            else:
                gain = np.maximum(1.35-y, 0)*pdf
                a.fill_between(y, gain*8, color="C4", alpha=.55)
                a.plot(y, gain*8, color="C4")
    axes[0].set_ylabel("Density")
    return fig


if __name__ == "__main__":
    for draw in [credible, population, shapes, slices, bars2, bars5, kernels,
                 process, sensitivity, acquisition]:
        save_theme_variants(draw, out / f"bo-{draw.__name__}.svg")
