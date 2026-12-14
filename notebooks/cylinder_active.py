"""Helpers for the cylinder exercise. All public settings use physical ratios A, St."""
from pathlib import Path

import numpy as np
import torch
from gpytorch.settings import fast_pred_var
from botorch.optim import optimize_acqf

from bayesian_optimization_code import LIMITS, model_for, cost
from cylinder_trial import run_trial

HERE = Path(__file__).resolve().parent
LIMIT = LIMITS.numpy()
axis = torch.linspace(0, 1, 41, dtype=torch.double)
grid = torch.cartesian_prod(axis, axis)
reference = np.loadtxt(HERE / "cylinder_sequential.csv", delimiter=",")
initial = reference[:8].copy()


def posterior(rows):
    model = model_for(rows[:, :2], rows[:, 4], fit=False)
    with torch.no_grad():
        post = model.posterior(grid)
        return model, -post.mean[:, 0], post.variance[:, 0]


def propose(acquisition):
    """The optimization domain excludes stationary settings on both axes."""
    # Exact variances keep acquisition gradients consistent with finite differences.
    with fast_pred_var(False), torch.random.fork_rng(devices=[]):
        torch.manual_seed(42 + len(acquisition.model.train_inputs[0]))
        point, score = optimize_acqf(
            acquisition, bounds=torch.tensor([[.02, .02], [1., 1.]], dtype=torch.double),
            q=1, num_restarts=5, raw_samples=32,
            options={"batch_limit": 2, "init_batch_limit": 2, "maxiter": 150})
    return point[0].detach().numpy() * LIMIT, -score.item()


def evaluate(folder, rows, point):
    folder = Path(folder)
    cd, cl, dd, dl, seconds = run_trial(folder / f"trial-{len(rows)+1}", point)
    result = np.vstack([rows, [*point, cd, cl, cost(cd, cl, dd, dl), seconds, dd, dl]])
    np.savetxt(folder / "trials.csv", result, delimiter=",",
               header="A,St,Cd_mean,Cl_mean,J,seconds,Cd_range,Cl_range")
    return result


def fields(rows):
    """Mean cost, standard deviation and mean variance reduction on the grid."""
    model, mean, variance = posterior(rows)
    with torch.no_grad():
        covariance = model.posterior(grid).distribution.covariance_matrix
        gain = covariance.square().mean(dim=0) / (variance + 1e-6)
    return [v.reshape(41, 41).T.numpy() for v in (mean, variance.sqrt(), gain)]


def history(rows):
    return [posterior(rows[:n])[2].mean().item() for n in range(8, len(rows)+1)]


def saved_step(rows, point):
    """Reveal the next simulation only if the requested setting matches the saved one."""
    saved = np.loadtxt(HERE / "cylinder_active.csv", delimiter=",")
    n = len(rows)
    np.testing.assert_allclose(rows, saved[:n], rtol=0, atol=1e-10)
    np.testing.assert_allclose(point, saved[n, :2], rtol=0, atol=1e-4,
                               err_msg="Proposal differs from the saved simulation. A new CFD run is needed.")
    return saved[:n+1].copy()


def plot(rows, *, use_tex=True):
    return draw(rows, fields(rows), history(rows), history(reference[:len(rows)]), use_tex)


def draw(rows, maps, active, ei, use_tex):
    """In a notebook, display the returned light-mode figure. Exports use both themes."""
    import matplotlib.pyplot as plt
    from figure_style import WIDTH_MM, figure_style
    with plt.rc_context(figure_style(use_tex=use_tex)):
        plt.rcParams["axes.prop_cycle"] = plt.rcParamsDefault["axes.prop_cycle"]
        fig, axes = plt.subplots(2, 2, layout="constrained",
                                 figsize=(WIDTH_MM["double"]/25.4, 5.6))
        titles = [r"Mean cost $m_n$", r"Standard deviation $s_n$",
                  r"Variance reduction $\alpha_n$"]
        for ax, data, title, cmap in zip(axes.flat, maps, titles,
                                         ["viridis_r", "viridis", "magma"]):
            contour = ax.contourf(axis.numpy()*LIMIT[0], axis.numpy()*LIMIT[1],
                                  data, levels=16, cmap=cmap)
            fig.colorbar(contour, ax=ax, shrink=.93).ax.locator_params(nbins=5)
            ax.scatter(*rows[:, :2].T, s=22, c="white", ec="black", lw=.8, clip_on=False)
            ax.set(title=title, xlabel=r"$A$", ylabel=r"$\mathrm{St}$",
                   xticks=[0, 1, 2, 3, 3.5], yticks=[0, .35, .7, 1.05, 1.4])
        ax = axes[1, 1]
        for data, style, name in [(ei, "C1s--", "Expected improvement"),
                                  (active, "C0o-", "Active learning")]:
            ax.plot(np.arange(8, 8+len(data)), data, style, label=name, ms=4)
        ax.set(xlabel="Simulations", ylabel=r"$U_n$", title="Remaining uncertainty",
               xticks=range(8, 14), xlim=(7.8, 13.2), ylim=(0, .11))
        ax.grid(axis="y", alpha=.2)
        ax.legend(loc="lower left", frameon=False, fontsize=9)
        return fig

if __name__ == "__main__":
    # ml-cfd/bin/python notebooks/cylinder_active.py notebooks/media
    import sys
    from figure_style import resolve_renderer
    from figure_utils import save_theme_variants

    torch.set_num_threads(1)
    resolve_renderer("latex")
    rows = np.loadtxt(HERE / "cylinder_active.csv", delimiter=",")
    maps, active, ei = fields(rows), history(rows), history(reference[:len(rows)])
    save_theme_variants(lambda: draw(rows, maps, active, ei, True),
                        Path(sys.argv[1]) / "bo-active.svg")
