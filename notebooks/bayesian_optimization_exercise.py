# %% [markdown]
# ---
# title: "Where should we simulate next?"
# subtitle: "Exercise — Active learning for an oscillating cylinder"
# jupyter: python3
# execute:
#   eval: false
# ---
#
# ## Learning objectives
#
# After this exercise, we should be able to
#
# - Estimate the average posterior variance over the amplitude–frequency plane.
# - Derive the reduction in that average from one additional observation with fixed kernel parameters.
# - Use BoTorch to select five new cylinder simulations, one at a time.
# - Compare active learning and expected improvement in terms of remaining uncertainty and lowest observed cost.
#
# The [lecture](bayesian_optimization.qmd#cost-history) used expected improvement (EI)
# to find a low cost. What if we need predictions across the entire parameter space?
# We have the same eight initial simulations and a budget of five more.
#
# The wall speed ratio $A$ and the forcing Strouhal number $St$ form the input
# $\mathbf x=(A,St)^\top$ in $\mathcal X=[0,3.5]\times[0,1.4]$.
# The cylinder still returns the same cost,
#
# $$
# J(\mathbf x)=\overline{C_D}+4\lvert\overline{C_L}\rvert
# +0.70\,\Delta C_D+0.07\,\Delta C_L.
# $$
#
# ## Part 1 — Theory
#
# ### Task 1 — How uncertain is the model?
#
# After $n$ simulations, the Gaussian process has posterior covariance
# $k_n$ and variance $s_n^2(\mathbf z)=k_n(\mathbf z,\mathbf z)$ at a prediction
# location $\mathbf z$. We give equal weight to all regions of the domain.
#
# 1. What does the diagonal of the posterior covariance matrix contain?
# 2. How can we approximate the following average with $M$ uniformly spaced grid points?
#
#    $$
#    U_n=\frac{1}{|\mathcal X|}\int_{\mathcal X}s_n^2(\mathbf z)\,\mathrm d\mathbf z.
#    $$
#
# 3. Suppose three grid points have standard deviations of 0.1, 0.2 and 0.3.
#    What is their average **variance**? How does it differ from the square of their average standard deviation?
#
# ### Task 2 — Which observation helps most?
#
# We consider one new simulation at $\mathbf x$. The kernel parameters stay
# fixed. The observation variance is $\eta^2=10^{-6}$, as in the saved lecture run.
#
# 1. Which entries of the [conditioning equation](bayesian_optimization.qmd#conditioning-a-gaussian-vector)
#    give the variance at $\mathbf z$, the covariance with $\mathbf x$ and the variance of the new observation?
# 2. How does the following update change the average from Task 1?
#
#    $$
#    s_{n+1}^2(\mathbf z\mid\mathbf x)=s_n^2(\mathbf z)-
#    \frac{k_n(\mathbf z,\mathbf x)^2}{s_n^2(\mathbf x)+\eta^2}.
#    $$
#
# 3. Why can we calculate the gain $\alpha_n(\mathbf x)=U_n-U_{n+1}(\mathbf x)$
#    before we know $J(\mathbf x)$? Does the point with the largest local variance
#    always give the largest gain?
#
# ## Part 2 — Practical project
#
# ### Files and preparation
#
# [Exercise files and cylinder case](cylinder_bo.zip){.btn .btn-outline-primary .btn-sm download="cylinder_bo.zip"}
# [Exercise script](bayesian_optimization_exercise.py){data-noresolveinput="true" download="bayesian_optimization_exercise.py"}
#
# The archive includes a Jupyter notebook, the script, the [code lab](bayesian_optimization_code.py),
# the case template and saved CFD results. The following commands start in the
# course root after [system setup](system_setup.py). The extracted archive also
# works with the course Python environment active. A live run requires the
# course image next to `setup-env`.
#
# ~~~bash
# source ml-cfd/bin/activate
# source setup-env
# cd notebooks
# python -m jupyter lab
# ~~~
#
# The notebook is named `bayesian_optimization_exercise.ipynb`. Its cells run in order.
# The default uses saved data. Setting `live = True` starts five new OpenFOAM
# runs in a fresh directory. The supplied helper handles the container and the force histories.
#
# ### Task 3 — Choosing one setting
#
# 1. The first eight rows contain the initial design. What do columns 0, 1 and 4 represent in the [saved trials](cylinder_sequential.csv){download="cylinder_sequential.csv"}?
# 2. The helper evaluates the GP on a $41\times41$ grid in the unit square.
#    What is $U_8$? How many variances enter this average?
# 3. BoTorch maximizes the negative average variance after one new observation.
#    Why does this select the same setting as maximizing the gain from Task 2?
#
# %%
from pathlib import Path
import torch
from botorch.acquisition.active_learning import qNegIntegratedPosteriorVariance
from cylinder_active import initial, reference, grid, posterior, propose
from cylinder_active import evaluate, saved_step, history, plot

torch.set_num_threads(1)
rows = initial.copy()
model, mean, variance = posterior(rows)
print(rows[:, [0, 1, 4]])
print(grid.shape, variance.mean().item())

# %% [markdown]
# As in the lecture, new proposals exclude the stationary axes. Each normalized
# coordinate is at least 0.02. We compare the largest local variance on the
# admissible grid with the continuous proposal.
# How far is this location from the proposed point in normalized coordinates?
# Both coordinates of the proposal are divided by their upper bounds for this comparison.
#
# The model receives normalized coordinates. The helper uses BoTorch's
# `optimize_acqf` with $q=1$ and converts its proposal back to $(A,St)$.
# The grid approximates the integral. The proposal can lie between grid points.

# %%
def next_setting(model):
    policy = qNegIntegratedPosteriorVariance(model, mc_points=grid)
    return propose(policy)


point, remaining = next_setting(model)
print("Next (A, St)", point, "Predicted reduction", variance.mean().item() - remaining)
allowed = (grid >= 0.02).all(dim=1)
local = grid[allowed][variance[allowed].argmax()]
print("Normalized locations", local, point / [3.5, 1.4])

# %% [markdown]
# ### Task 4 — Five more simulations
#
# 1. How does the predicted remaining variance compare with the value after each update?
# 2. How much does $U_n$ fall between simulations 8 and 13 for each policy?
# 3. Which policy found the lower cost? Which would you choose to build a response surface?
#
# Each iteration uses only the observations available so far. The saved version
# reveals one CFD result at a time and checks that its setting matches the proposal.
# The EI comparison uses trials 1 to 13 from the lecture with the same fixed kernel.

# %%
live = False
folder = Path("active-cylinder")
if live:
    folder.mkdir()

for step in range(5):
    if step:
        point, remaining = next_setting(model)
    rows = evaluate(folder, rows, point) if live else saved_step(rows, point)
    model, mean, variance = posterior(rows)
    print(len(rows), remaining, variance.mean().item(), rows[:, 4].min())

# %% [markdown]
# The plot uses the course LaTeX style. On a machine without LaTeX,
# `plot(rows, use_tex=False)` selects Matplotlib's built-in math renderer.

# %%
import matplotlib.pyplot as plt

for name, data in [("Active learning", rows), ("EI", reference[:len(rows)])]:
    uncertainty = history(data)
    print(name, "Change in U", uncertainty[0] - uncertainty[-1],
          "Best J", data[:, 4].min())
plot(rows)
plt.show()

# %% [markdown]
# ::: {.callout-note collapse="true"}
# ## Check after five updates
#
# ![Cost, uncertainty, information gain and the two uncertainty histories after five additional simulations.](media/bo-active-light.svg){.light-content width=100%}
# ![Cost, uncertainty, information gain and the two uncertainty histories after five additional simulations.](media/bo-active-dark.svg){.dark-content width=100%}
#
# The circles show the 13 settings used for active learning. The lower left
# panel shows the predicted reduction in $U$ for one further simulation.
# A smaller $U$ means the model is more confident. How could we check whether
# its predictions are also more accurate?
# :::
#
# **For discussion** — One figure and two sentences summarize which policy
# you would use for each goal and why.
