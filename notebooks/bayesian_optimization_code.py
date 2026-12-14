# %% [markdown]
# ---
# title: "Bayesian optimization of cylinder rotation"
# bibliography: ../references.bib
# jupyter: python3
# execute:
#   eval: false
# ---
#
# We penalize mean drag, the magnitude of mean lift and both peak-to-peak ranges. This [Python script](bayesian_optimization_code.py){data-noresolveinput="true" download="bayesian_optimization_code.py"}
# replays the [20 cylinder evaluations](cylinder_sequential.csv){download="cylinder_sequential.csv"} with BoTorch and GPyTorch.
# Both files belong in the same directory. The [lecture](bayesian_optimization.qmd)
# derives the posterior and acquisition functions.
#
# ## A Gaussian process for two inputs
#
# Each row of $\mathbf X$ describes one simulation. Its two entries are
# $A=U_{\theta,\max}/U_{\rm ref}$ and $St=fD/U_{\rm ref}$.
# The inlet speed peaks at 1.5 m/s. Its cross-sectional mean is 1 m/s.
# We use the mean speed throughout. The diameter is 0.1 m.
# The ranges are $0\le A\le3.5$ and $0\le St\le1.4$.
# The kernel starts with a length scale of 22% of each input range.
# The initial prior mean is 3.4 and the initial standard deviation is 0.5.
# The saved baseline keeps these values fixed. BoTorch maximizes
# a reward. Our reward is the negative cost, so its prior mean is -3.4.

# %%
from pathlib import Path
import numpy as np
import torch
from botorch.acquisition.logei import qLogExpectedImprovement
from botorch.models import SingleTaskGP
from botorch.optim import optimize_acqf
from botorch.optim.core import OptimizationStatus
from botorch.optim.fit import fit_gpytorch_mll_scipy
from gpytorch.mlls import ExactMarginalLogLikelihood
from botorch.sampling.normal import SobolQMCNormalSampler
from gpytorch.kernels import RBFKernel, ScaleKernel
from gpytorch.means import ConstantMean
from scipy.stats import norm, qmc

HERE = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
A_MAX, ST_MAX = 3.5, 1.4
PRIOR_MEAN, PRIOR_SD = 3.4, .5
LIMITS = torch.tensor([A_MAX, ST_MAX], dtype=torch.double)
XI = .002


# %% [markdown]
# ### Learning the hyperparameters
#
# New searches estimate the constant mean, signal variance and two length scales
# from all completed simulations before each proposal. The noise variance stays
# fixed at $10^{-6}$. With $\mathbf r=\mathbf y-m_0\mathbf 1$ and
# $\mathbf C=\mathbf K_\theta+10^{-6}\mathbf I$, the log marginal likelihood is
#
# $$
# \log p(\mathbf y\mid\mathbf X,\theta)
# =-\tfrac12\mathbf r^\top\mathbf C^{-1}\mathbf r
# -\tfrac12\log|\mathbf C|-\tfrac n2\log(2\pi).
# $$
#
# Changing the sign of both costs and mean leaves this expression unchanged.
# L-BFGS-B minimizes the negative log marginal likelihood per observation.
# The model has no hyperparameter priors. The posterior then uses the fitted values.

# %%
def model_for(X, y, *, fit=False):
    inputs = torch.as_tensor(X, dtype=torch.double) / LIMITS
    reward = -torch.as_tensor(y, dtype=torch.double).reshape(-1, 1)
    mean = ConstantMean().double()
    mean.constant = -PRIOR_MEAN
    kernel = ScaleKernel(RBFKernel(ard_num_dims=2)).double()
    kernel.outputscale = PRIOR_SD**2
    kernel.base_kernel.lengthscale = torch.full_like(LIMITS, .22)
    model = SingleTaskGP(inputs, reward, train_Yvar=torch.full_like(reward, 1e-6),
                         mean_module=mean, covar_module=kernel, outcome_transform=None)
    if fit:
        mll = ExactMarginalLogLikelihood(model.likelihood, model)
        result = fit_gpytorch_mll_scipy(mll, options={"ftol": 1e-10, "gtol": 1e-6, "maxls": 60})
        if result.status != OptimizationStatus.SUCCESS or not np.isfinite(result.fval):
            raise RuntimeError(f"GP fit failed: {result.message}")
    return model.eval().requires_grad_(False)


# %% [markdown]
# Dividing the input coordinates and their length scales by the same limits
# preserves all kernel distances. The fixed variance of $10^{-6}$ regularizes
# the covariance matrix. We predict the latent function without adding noise
# to new observations. The sign change affects the mean only.

# %%
def predict(X, y, grid, *, fit=False):
    if not len(X):
        return np.full(len(grid), PRIOR_MEAN), np.full(len(grid), PRIOR_SD)
    model = model_for(X, y, fit=fit)
    with torch.no_grad():
        posterior = model.posterior(torch.as_tensor(grid, dtype=torch.double) / LIMITS)
        return -posterior.mean[:, 0].numpy(), posterior.variance[:, 0].sqrt().numpy()


# %% [markdown]
# ## Choosing the next setting
#
# The best cost so far is $b$. We reward gains beyond the margin $\xi=0.002$.
# In reward coordinates the threshold becomes $-b+\xi$.
# The sampler draws 512 outcomes at one candidate. BoTorch optimizes a smooth
# log approximation to expected improvement. Both coordinates change together.
# The number of proposed settings is $q=1$. The GP uses each new result
# before the next decision.
#
# The stationary reference already represents both axes. The lower bound
# for new candidates is 2% of each range, as on the previous 51-point grid.
# We use a continuous search between those bounds. The seed depends only
# on the number of completed observations. Among the restart results we choose
# the highest score with at least 0.02 normalized distance from earlier observations. This separate check avoids repeated CFD runs.

# %%
def batch(X, y, size=1, *, fit=False):
    seed = 42 + len(X)
    sampler = SobolQMCNormalSampler(sample_shape=torch.Size([512]), seed=seed)
    threshold = torch.as_tensor(y, dtype=torch.double).neg().max() + XI
    acquisition = qLogExpectedImprovement(
        model=model_for(X, y, fit=fit), best_f=threshold, sampler=sampler,
        fat=True, tau_relu=1e-6, tau_max=.01,
    )
    bounds = torch.tensor([[.02, .02], [1., 1.]], dtype=torch.double)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        batches, values = optimize_acqf(
            acquisition, bounds=bounds, q=size, sequential=False, return_best_only=False,
            num_restarts=12, raw_samples=256, options={"batch_limit": 4, "maxiter": 150},
        )
    observed = torch.as_tensor(X, dtype=torch.double) / LIMITS
    for i in values.argsort(descending=True):
        points = batches[i].detach()
        if (torch.isfinite(values[i]) and torch.isfinite(points).all()
                and (torch.pdist(points) >= .02).all()
                and (torch.cdist(points, observed) >= .02).all()):
            return (points * LIMITS).numpy()
    raise RuntimeError("No distinct batch found among the restarts")


def initial():
    design = qmc.LatinHypercube(d=2, seed=42).random(6)
    return np.vstack([[0., 0.], [1., 1.], design]) * LIMITS.numpy()


# %% [markdown]
# ## Cost from the force history
#
# The ranges are maxima minus minima over the same time window as the means.
# The weights balance typical changes in the four terms across the original wide-range design.
# The lift mean retains its sign in the CSV. Only its contribution to the cost
# uses the absolute value.

# %%
def cost(cd, cl, drag_range, lift_range):
    return cd + 4*np.abs(cl) + .7*drag_range + .07*lift_range


# %% [markdown]
# ## Running the simulations
#
# The [case helper](cylinder_trial.py){download="cylinder_trial.py"} copies the
# course cylinder into one new directory per evaluation. It sets the sine
# boundary condition, generates the mesh, initializes potential flow and runs
# pimpleFoam. Each simulation is serial. The search runs one case at a time.
# All four terms use 2,500 samples from the last five seconds.
#
# The [course setup](system_setup.py) provides the host Python environment
# and the OpenFOAM v2606 Apptainer image. The optimization runs in Python on
# the host. The helper launches the mesh tools and solver in the container.
# The following commands run from the repository root.
#
# ~~~bash
# source ml-cfd/bin/activate
# source setup-env
# python notebooks/bayesian_optimization_code.py
# python notebooks/bayesian_optimization_code.py --fit
# OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python notebooks/bayesian_optimization_code.py --run /tmp/new-cylinder-study
# ~~~
#
# The first Python command reconstructs the twelve individual proposals from saved CFD data.
# The second fits the GP to the saved observations and proposes a setting without CFD.
# The third runs a new maximum likelihood CFD
# study in a new directory. The CSV records the wall speed ratio and
# Strouhal number, mean coefficients, cost, elapsed seconds and both ranges.
# The [lab archive](cylinder_bo.zip){download="cylinder_bo.zip"} includes the
# case template and setup script. The image is supplied separately.
#
# The archive also includes the two random settings, the stationary reference
# and a comparison with the open-loop setting from Section 3.1.2 of @thummar2021active.
# The [force comparison](cylinder_comparison.csv){download="cylinder_comparison.csv"} pairs the stationary case with the lowest-cost setting from the saved search.
# The following command generates all five 25-second runs.
# They do not enter the optimization.
#
# ~~~bash
# python notebooks/cylinder_reference.py /tmp/new-cylinder-reference
# ~~~

# %%
def optimize(root, references=None, budget=20):
    from cylinder_trial import run_trial, A_MAX as a_max, ST_MAX as st_max
    if (a_max, st_max) != (A_MAX, ST_MAX):
        raise ValueError("The simulation and search bounds differ")
    root = Path(root)
    if references is None:
        root.mkdir(parents=True)
        rows = []
    else:
        rows = list(references)
    design = initial()
    while len(rows) < budget:
        n = len(rows)
        if n < len(design):
            point = design[n]
        else:
            history = np.array(rows)
            point = batch(history[:, :2], history[:, 4], size=1, fit=True)[0]
        cd, cl, d_drag, d_lift, seconds = run_trial(root/f"{n:02}", point)
        value = cost(cd, cl, d_drag, d_lift)
        rows.append([*point, cd, cl, value, seconds, d_drag, d_lift])
        print(len(rows), rows[-1], flush=True)
        np.savetxt(root/"trials.csv", rows, delimiter=",",
                   header="A,St,Cd_mean,Cl_mean,J,seconds,Cd_range,Cl_range")
    return np.array(rows)


# %% [markdown]
# ## Replaying the decisions
#
# We reconstruct the decisions using only data already available at each step.
# The printed pairs give the wall speed ratio and the forcing Strouhal number.
# The reported optimum is the best simulation in the budget.

# %%
def replay(rows, *, fit=False):
    assert rows.shape == (20, 8) and np.isfinite(rows).all()
    assert np.allclose(rows[:, 4], cost(*rows[:, [2, 3, 6, 7]].T))
    assert np.allclose(rows[:8, :2], initial())
    for n in range(8, len(rows)):
        point = batch(rows[:n, :2], rows[:n, 4], size=1, fit=fit)[0]
        np.testing.assert_allclose(point, rows[n, :2], atol=1e-5, rtol=0)
        print("Trial", n+1, "next (A, St)", point, "best cost", rows[:n+1, 4].min())
    best = rows[rows[:, 4].argmin()]
    print("Best (A, St)", best[:2], "cost", best[4])


def report_fit(rows):
    X, y = rows[:, :2], rows[:, 4]
    for fit in (False, True):
        model = model_for(X, y, fit=fit)
        model.train()
        mll = ExactMarginalLogLikelihood(model.likelihood, model)
        score = len(y) * mll(model(*model.train_inputs), model.train_targets).item()
        kernel = model.covar_module
        print("Fitted" if fit else "Baseline", "n", len(y), "log likelihood", score,
              "cost mean", -model.mean_module.constant.item(),
              "signal SD", kernel.outputscale.sqrt().item(),
              "normalized lengths", kernel.base_kernel.lengthscale.flatten().tolist())
    print("Proposed (A, St)", batch(X, y, fit=True)[0])


if __name__ == "__main__":
    import sys
    torch.set_num_threads(1)
    if "--run" in sys.argv:
        results = optimize(sys.argv[sys.argv.index("--run")+1])
    else:
        results = np.loadtxt(HERE/"cylinder_sequential.csv", delimiter=",")
    if "--fit" in sys.argv:
        report_fit(results)
    else:
        replay(results, fit="--run" in sys.argv)

# %% [markdown]
# ## Helpers for the introductory exercises
#
# The earlier one-dimensional example uses the same Gaussian conditioning
# equations and a synthetic drag function. The cylinder study above uses CFD.

# %%
def condition(mean, covariance, indices, values):
    cross = covariance[:, indices]
    gain = np.linalg.solve(cross[indices], cross.T).T
    return mean + gain @ (values - mean[indices]), covariance - gain @ cross.T


def kernel(x, length):
    separation = x[:, None] - x[None, :]
    return np.exp(-0.5 * (separation / length)**2)


def drag(x):
    return 1 + 0.12 * (x - 0.6)**2 - 0.09 * np.exp(-((x - 0.68) / 0.14)**2)


def propose(grid, indices, values, length=0.18):
    mean, cov = condition(np.ones(len(grid)), 0.01 * kernel(grid, length),
                          indices, values)
    sd = np.sqrt(np.maximum(cov.diagonal(), 0))
    delta = np.min(values) - mean
    z = np.divide(delta, sd, out=np.zeros_like(sd), where=sd > 0)
    ei = np.where(sd > 0, delta * norm.cdf(z) + sd * norm.pdf(z),
                  np.maximum(delta, 0))
    ei[indices] = 0
    candidates = np.setdiff1d(np.arange(len(grid)), indices)
    return mean, sd, ei, candidates[ei[candidates].argmax()]


# %% [markdown]
# ## References
#
# ::: {#refs}
# :::
