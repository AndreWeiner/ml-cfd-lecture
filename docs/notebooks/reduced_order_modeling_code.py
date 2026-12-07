# %% [markdown]
# ---
# title: "Reduced-order modeling of airfoil flows"
# aliases: [airfoil_dmd_code.html]
# subtitle: "Reduced-order modeling — code companion"
# jupyter: python3
# execute:
#   eval: false
# ---
#
# Part I predicts a steady field at a new angle of attack. [Part II](#airfoil-dmd) forecasts an unsteady velocity field at a fixed angle. The examples use different meshes and datasets. The Python cells in either part can be run independently from the `notebooks` directory in the course environment. To run the whole script, first download the Part II data as described below.
#
# ## Part I — POD with interpolation
#
# We predict both in-plane velocity components and the kinematic pressure at an intermediate angle
# of attack. The [lecture](reduced_order_modeling.qmd#pod-with-interpolation)
# develops the equations.
#
# Follow [Setting up your system](system_setup.py), Step 4 and Step 8, Route A,
# to prepare the course Python environment and pull the OpenFOAM image into
# the repository root. From that root, run:
#
# ```bash
# source ml-cfd/bin/activate
# source setup-env
# cd notebooks
# export PODI_RENDERER=mathtext  # Use Matplotlib’s built-in math renderer.
# python reduced_order_modeling_code.py
# ```
#
# Python assembles the snapshots and runs the POD on the host. Apptainer
# runs the OpenFOAM commands. The plotting cells use Matplotlib
# and write the five light/dark figure pairs to `media/`. For the lecture’s
# LaTeX typography on a TeX-equipped host, set `PODI_RENDERER=latex`.
#
# [Download Python source](reduced_order_modeling_code.py){.btn .btn-outline-primary .btn-sm data-noresolveinput="true" download="reduced_order_modeling_code.py"}
# [Download figure style](figure_style.py){.btn .btn-outline-primary .btn-sm data-noresolveinput="true" download="figure_style.py"}
# [Download figure utilities](figure_utils.py){.btn .btn-outline-primary .btn-sm data-noresolveinput="true" download="figure_utils.py"}
#
# ### Prepare a common mesh
#
# The repository includes the [case inputs](../downloads/airFoil2D-v2606.zip) from the
# OpenFOAM.com v2606 tutorial `incompressible/simpleFoam/airFoil2D`.
# We unpack the mesh and dictionaries into a fresh
# temporary directory, renumber it once to order the faces, then use that
# identical mesh and cell numbering for every snapshot.

# %%
import os
import re
import shutil
import subprocess
import tempfile
import time
import zipfile
from pathlib import Path

import numpy as np

image = os.environ.get("ML_CFD_IMAGE")
if not image or not Path(image).is_file():
    raise RuntimeError("Pull the course image using Step 8, Route A, then source setup-env.")
work = Path(tempfile.mkdtemp(prefix="podi-airfoil-")).resolve()
base = work / "base"
container = ["apptainer", "run", "--cleanenv", "--bind", f"{work}:{work}", image]
archive = Path(os.environ["ML_CFD_BASE"]) / "downloads" / "airFoil2D-v2606.zip"
with zipfile.ZipFile(archive) as tutorial:
    tutorial.extractall(base)
shutil.copytree(base / "constant/polyMesh.orig", base / "constant/polyMesh")
shutil.copytree(base / "0.orig", base / "0")


def run(case, *args):
    log = case / ("log." + args[0])
    with log.open("w") as stream:
        subprocess.run([*container, *args], cwd=case, stdout=stream, stderr=subprocess.STDOUT, check=True)
    return log.read_text()


run(base, "renumberMesh", "-overwrite")
assert "Mesh OK." in run(base, "checkMesh")
run(base, "foamDictionary", "system/controlDict", "-entry", "endTime", "-set", "1500")
run(base, "foamDictionary", "system/controlDict", "-entry", "writeInterval", "-set", "1500")

# %% [markdown]
# We identify the mesh leading and trailing edges from the wall vertices.
# Their connecting line sets the zero of incidence for every case.

# %%
mesh = base / "constant/polyMesh"
points = np.array([row.split() for row in re.findall(r"^\(([^()\n]+)\)$",
                  (mesh/"points").read_text(), re.M)], dtype=float)
faces = np.array([row.split() for row in re.findall(r"^4\(([^)]+)\)$",
                 (mesh/"faces").read_text(), re.M)], dtype=int)
def patch_faces(name):
    block = re.search(rf"\b{name}\s*\{{([^}}]+)", (mesh/"boundary").read_text())[1]
    start = int(re.search(r"startFace\s+(\d+)", block)[1])
    count = int(re.search(r"nFaces\s+(\d+)", block)[1])
    return np.arange(start, start+count)


segments = np.array([np.unique(points[f, :2], axis=0) for f in faces[patch_faces("walls")]])
ends = segments.reshape(-1, 2)
le, te = ends[ends[:, 0].argmin()], ends[ends[:, 0].argmax()]
chord = np.linalg.norm(te-le)
chord_angle = np.degrees(np.arctan2(*(te-le)[::-1]))
print("Mesh chord (m), inclination (deg):", chord, chord_angle)

# %% [markdown]
# ### Run one steady calculation per angle
#
# We vary the direction of the freestream velocity at fixed speed (26 m/s)
# and kinematic viscosity. We set both freestream patches explicitly because
# renumbering expands the original references to `$internalField`. The no-slip wall, turbulence settings and freestream
# pressure reference stay the same. Mach number is absent from this
# incompressible model. Each column will be the **converged** field for one
# angle. Intermediate SIMPLE iterations have no role as time snapshots.

# %%
def solve(angle):
    # Each invocation starts from the prepared mesh, including notebook reruns.
    case = Path(tempfile.mkdtemp(prefix=f"angle_{angle:g}_", dir=work))
    shutil.copytree(base, case, dirs_exist_ok=True)
    radians = np.deg2rad(angle + chord_angle)
    ux, uy = speed * np.cos(radians), speed * np.sin(radians)
    velocity = f"uniform ({ux:.12g} {uy:.12g} 0)"
    entries = ["internalField"]
    for patch in ("inlet", "outlet"):
        entries.extend([f"boundaryField/{patch}/freestreamValue", f"boundaryField/{patch}/value"])
    for entry in entries:
        run(case, "foamDictionary", "0/U", "-entry", entry, "-set", velocity)
    start = time.perf_counter()
    log = run(case, "simpleFoam", "-noFunctionObjects")
    elapsed = time.perf_counter() - start
    match = re.search(r"SIMPLE solution converged in (\d+) iterations", log)
    if not match:
        raise RuntimeError(f"No residual convergence at {angle:g} degrees. See {case}.")
    iteration = match.group(1)
    print(f"{angle:g} degrees: {iteration} iterations, {elapsed:.2f} s")
    return case / iteration


speed = 26.0
angles = np.array([0., 2., 4., 6., 8.])
fields = [solve(angle) for angle in angles]
test_angle = 5.


# %% [markdown]
# ### Stack the dimensionless fields and compute a weighted POD
#
# The three blocks follow the same cell order. Each receives the same
# cell-volume fractions. Dividing by total volume makes the squared norm
# a volume average and leaves the relative weighting of cells unchanged.

# %%
def internal_field(path, components):
    kind = {1: "scalar", 3: "vector"}[components]
    pattern = rf"internalField\s+nonuniform\s+List<{kind}>\s+(\d+)\s*\((.*?)\n\)\s*;"
    match = re.search(pattern, path.read_text(), re.S)
    if not match:
        raise ValueError(f"Expected an ASCII {kind} list in {path}")
    values = np.fromstring(match[2].replace("(", " ").replace(")", " "), sep=" ")
    values = values.reshape(int(match[1]), components)
    assert np.isfinite(values).all()
    return values


def snapshot(folder):
    velocity = internal_field(folder / "U", 3)
    assert np.allclose(velocity[:, 2], 0)
    pressure = internal_field(folder / "p", 1)[:, 0]
    return np.concatenate([velocity[:, 0]/speed, velocity[:, 1]/speed, pressure/speed**2])


first = fields[0]
run(first.parent, "postProcess", "-func", "writeCellVolumes", "-time", first.name)
volumes = internal_field(first / "V", 1)[:, 0]
assert np.all(volumes > 0)
weights = np.tile(volumes / volumes.sum(), 3)
sqrt_w = np.sqrt(weights)
X = np.column_stack([snapshot(field) for field in fields])


def pod(matrix, rank=2):
    mean = matrix.mean(axis=1)
    Q, sigma, Vt = np.linalg.svd(sqrt_w[:, None] * (matrix - mean[:, None]),
                                  full_matrices=False)
    modes = Q[:, :rank] / sqrt_w[:, None]
    coeff = sigma[:rank, None] * Vt[:rank]
    # Choose reproducible signs for the displayed coefficients and mode fields.
    for i, row in enumerate(coeff):
        if row[np.argmax(abs(row))] < 0:
            modes[:, i] *= -1
            coeff[i] *= -1
    assert np.allclose(modes.T @ (weights[:, None]*modes), np.eye(rank))
    return mean, modes, coeff, sigma


mean, modes, coeff, sigma = pod(X)
print("Singular values:", sigma)
print("Retained variance fraction:", sum(sigma[:2]**2)/sum(sigma**2))
print("Training coefficients:", coeff)

# %% [markdown]
# ### Choose a coefficient model using the training angles
#
# We compare piecewise linear interpolation with a quadratic least-squares
# fit. We omit each interior training angle in turn, refit the mean, POD
# and coefficient model, and compare the reconstruction with the omitted
# field. Holding out an endpoint would test extrapolation.

# %%
def amplitudes(method, training_angles, coordinates, query):
    if method == "linear":
        return np.array([np.interp(query, training_angles, row) for row in coordinates])
    return np.array([np.polynomial.Polynomial.fit(training_angles, row, 2)(query)
                     for row in coordinates])


methods = ["linear", "quadratic"]
scores = {}
for method in methods:
    fold_errors = []
    for j in range(1, len(angles)-1):
        keep = np.arange(len(angles)) != j
        center, basis, coords, _ = pod(X[:, keep])
        estimate = center + basis @ amplitudes(method, angles[keep], coords, angles[j])
        fold_errors.append(np.linalg.norm(sqrt_w * (estimate-X[:, j])))
    scores[method] = np.mean(fold_errors)
print("Mean omitted-angle errors:", scores)
selected = min(scores, key=scores.get)

# %% [markdown]
# ### Predict and evaluate the independent case
#
# We compare the three reconstructed blocks directly with the dimensionless
# reference snapshot. The difference uses the same normalization as each field.

# %%
z_hat = amplitudes(selected, angles, coeff, test_angle)
prediction = (mean + modes @ z_hat).reshape(3, -1)
reference = snapshot(solve(test_angle)).reshape(3, -1)
difference = prediction - reference
relative = np.sqrt((difference**2 @ volumes) / (reference**2 @ volumes))
print("Relative component errors:", relative)

# %% [markdown]
# ### Draw fields on the finite-volume mesh
#
# One face on the front plane supplies the actual polygon of each cell.
# We color these faces directly, keeping the solid airfoil empty. Wall-face
# endpoints give the airfoil outline and the chord of the discretized profile.

# %%
from io import BytesIO

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection, PolyCollection
from matplotlib.patches import Arc

from figure_style import WIDTH_MM, figure_style
from figure_utils import save_theme_variants

owner_text = re.search(r"\n\s*\d+\s*\(([^()]*)\)", (mesh/"owner").read_text())[1]
owners = np.fromstring(owner_text, sep=" ", dtype=int)
assert len(faces) == len(owners)


segments = (segments-le)/chord
ids = patch_faces("frontAndBack")
ids = ids[np.all(points[faces[ids], 2] == points[:, 2].min(), axis=1)]
ids = ids[np.argsort(owners[ids])]
assert np.array_equal(owners[ids], np.arange(len(volumes)))
polygons = (points[faces[ids], :2]-le)/chord
centers = polygons.mean(axis=1)
window = (abs(centers[:, 0]-.5)<.95) & (abs(centers[:, 1])<.7)
labels = [r"$u_x/U_\infty$", r"$u_y/U_\infty$", r"$p/U_\infty^2$"]
media = Path(os.getenv("PODI_MEDIA", "media"))
width = WIDTH_MM["double"]/25.4


renderer = os.environ.get("PODI_RENDERER", "latex")
if renderer not in ("mathtext", "latex"):
    raise ValueError("PODI_RENDERER must be mathtext or latex.")
plot_style = figure_style(use_tex=renderer == "latex")


def style():
    mpl.rcParams.update(plot_style)
    mpl.rcParams["axes.prop_cycle"] = mpl.rcParamsDefault["axes.prop_cycle"]


def sketch():
    style()
    fig, ax = plt.subplots(figsize=(width, 2.15), layout="constrained")
    ax.add_collection(LineCollection(segments, colors=mpl.rcParams["text.color"], linewidths=1.5))
    tip = (te-le)/chord
    ax.plot([-.68, tip[0]], [-.68*tip[1]/tip[0], tip[1]], "--", color="C7", lw=1)
    # The angle is exaggerated for readability.
    origin = np.array([-.65, -.65*tip[1]/tip[0]])
    direction = np.deg2rad(22)
    ax.annotate("", origin+.52*np.array([np.cos(direction), np.sin(direction)]), origin,
                arrowprops=dict(arrowstyle="->", color="C0", lw=2))
    ax.add_patch(Arc(origin, .42, .42, theta1=chord_angle, theta2=22, color="C1"))
    ax.text(-.4,.035,r"$\alpha$", fontsize=13)
    ax.text(-.62,.21,r"$U_\infty=26\,\mathrm{m/s}$")
    ax.annotate("", (tip[0],-.15), (0,-.15), arrowprops=dict(arrowstyle="<->"))
    for x in [0,tip[0]]:
        ax.plot([x,x],[-.17,-.03],":", color="C7")
    ax.text(.5,-.19,r"Chord length $c$",ha="center",va="top")
    ax.set(xlim=(-.72,1.08),ylim=(-.25,.32),aspect="equal")
    ax.axis("off")
    return fig


def curves():
    style()
    fig, (spectrum, *trends) = plt.subplots(1,3,figsize=(width,2.4), layout="constrained")
    spectrum.semilogy(range(1,5), sigma[:4], "o-", color="C0")
    spectrum.set(xlabel="Mode index", ylabel=r"Singular value $\sigma_i$", xticks=range(1,5))
    grid = np.linspace(angles[0],angles[-1],161)
    for i, (trend, marker) in enumerate(zip(trends, ["o","s"])):
        trend.plot(grid, amplitudes(selected,angles,coeff,grid)[i], color=f"C{i}",
                   linestyle=["-","--"][i], label=f"Mode {i+1}")
        trend.plot(angles, coeff[i], marker, color=f"C{i}")
        trend.set(xlabel=r"$\alpha$ (deg)", title=rf"Coefficient $z_{i+1}$", xticks=angles)
        trend.ticklabel_format(axis="y",style="sci",scilimits=(-2,2))
    return fig


def field_grid(rows, row_labels, titles, shared_columns=0):
    style()
    fig, axes = plt.subplots(len(rows), len(titles), figsize=(width, 1.65*len(rows)+.28),
                             layout="constrained", squeeze=False)
    for i,(values, axes_row) in enumerate(zip(rows,axes)):
        for j,(field,ax) in enumerate(zip(values,axes_row)):
            scale = (max(np.max(abs(v[window])) for v in values[:shared_columns])
                     if j < shared_columns else np.max(abs(field[window])))
            artist = PolyCollection(polygons[window], array=field[window], cmap="RdBu_r",
                                    edgecolors="face", linewidths=.15, clim=(-scale,scale))
            ax.add_collection(artist)
            ax.set(xlim=(-.15,1.15),ylim=(-.32,.32),aspect="equal",xticks=[0,.5,1],
                   yticks=[-.25,0,.25])
            if i==0:
                ax.set_title(titles[j])
            if j==0:
                ax.set_ylabel(row_labels[i]+"\n"+r"$y/c$")
            if i==len(rows)-1:
                ax.set_xlabel(r"$x/c$")
            cb = fig.colorbar(artist, ax=ax, location="bottom", shrink=.9, pad=.04,
                              format="%.2g", ticks=[-scale,0,scale])
            cb.ax.tick_params(labelsize=8)
    return fig


# Each mode column is reshaped into three blocks, in the same order used to
# assemble X. Comparisons use dimensionless fields and full-domain error metrics.
modal_fields = modes.T.reshape(2, 3, -1)
with mpl.rc_context(plot_style):
    smoke = plt.figure()
    smoke.text(.1,.5,r"$p/U_\infty^2$")
    smoke.savefig(BytesIO(),format="png")
    plt.close(smoke)

for stem, draw in [
    ("setup", sketch), ("coefficients", curves),
    ("modes", lambda: field_grid(modal_fields.transpose(1,0,2), labels, ["Mode 1","Mode 2"])),
    ("incidence", lambda: field_grid(X[:, ::2].T.reshape(3, 3, -1).transpose(1, 0, 2),
                                    labels, [rf"$\alpha={a:g}^\circ$" for a in angles[::2]],
                                    shared_columns=3)),
    ("comparison", lambda: field_grid(np.stack([reference,prediction,difference],axis=1),
                                      labels, ["CFD","PODI","PODI minus CFD"], shared_columns=2)),
]:
    save_theme_variants(draw, media/f"podi-{stem}.png", dpi=300)

# %% [markdown]
# ## Part II — Dynamic mode decomposition {#airfoil-dmd}
#
# We analyze transonic shock buffet on the supercritical ONERA OAT15A airfoil at $\alpha=3.5^\circ$. The simulation uses a chord of $c=1$ m, a maximum thickness of $0.123c$, and a blunt trailing edge of thickness $0.005c$. Can a linear model fitted to the beginning of this velocity record forecast its remainder?
#
# The freestream conditions are $U_\infty=242.17$ m/s, $T_\infty=273$ K, and $\rho_\infty=0.958$ kg/m³. With $\nu=8.07\times10^{-5}$ m²/s, the chord Reynolds number is $Re_c=U_\infty c/\nu\approx3.0\times10^6$. The perfect-gas model uses $\gamma=1.4$ and $R=287.7$ J/(kg K), giving $M_\infty=U_\infty/\sqrt{\gamma R T_\infty}\approx0.73$. These dimensional values describe the CFD setup, whose viscosity was chosen to match the experimental chord Reynolds number.
#
# ### Data and environment
#
# The [TU Dresden Datashare archive](https://datashare.tu-dresden.de/s/yCjBbrZi2DP5TtN) contains FlowTorch HDF5 fields and mesh geometry. The accompanying XDMF file describes the time series for ParaView. Starting in the course repository root, the following commands download the archive. From `notebooks`, the Part II cells run independently of the OpenFOAM tutorial.
#
# ```bash
# source ml-cfd/bin/activate
# mkdir -p datasets/oat15a
# curl -fL --retry 2 https://datashare.tu-dresden.de/s/yCjBbrZi2DP5TtN/download -o datasets/oat15a/airfoil.tar.gz
# tar -xzf datasets/oat15a/airfoil.tar.gz -C datasets/oat15a
# cd notebooks
# ```
#
#
# The plotting cells use the course's `figure_style.py` and `figure_utils.py`. The course requirements install `imageio-ffmpeg`, which supplies the video encoder on the supported Linux setup. For an existing environment, rerunning `python -m pip install -r requirements.txt` from the repository root installs the required loader and encoder. The default renderer uses LaTeX. Setting `PODI_RENDERER=mathtext` in the course shell selects Matplotlib's built-in renderer.
#
# ### From mesh zones to one velocity state
#
# FlowTorch 1.11 introduced support for this multi-zone HDF5 layout. The loader reads the stored times, velocity fields, and mesh geometry directly from the archive.
#
# The ten mesh partitions contain cell-centered velocity vectors. Native $y$ is the extrusion direction. We use local coordinates $(x,y)=(x_{\rm native},z_{\rm native})$ in the airfoil plane, so local $U_y$ means the **third** stored component. We check the discarded component across the record. In these mesh coordinates the leading edge is at $(0,0)$ and the trailing edge at approximately $(1,0)$ m, giving a chord $c=1$ m. We select cell centers in $-1\le x/c\le5$ and $-1\le y/c\le2$. Thus the rectangle extends one chord upstream of the leading edge and four downstream of the trailing edge. The same selection defines the fit, the forecast, and the error norms. The rectangle contains 100,765 cells. Each column stacks their local $U_x$ values, followed by their local $U_y$ values in exactly the same zone and cell order.

# %%
import os
from pathlib import Path

from flowtorch.data import HDF5Dataloader
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
import numpy as np
import torch
from flowtorch.rom import DMD, Trajectory
from figure_style import WIDTH_MM, figure_style, resolve_renderer
from figure_utils import save_theme_variants

root = Path(os.environ.get("OAT15A_DATA", "../datasets/oat15a/Janis-SALSA-U-p-rho-T-f32"))
media = Path(os.environ.get("DMD_MEDIA", "media"))
torch.set_num_threads(min(4, torch.get_num_threads()))
chord = 1.0  # metres, with the leading edge at the origin
freestream_speed = 242.17  # m/s
convective_time = chord / freestream_speed
x_bounds = (-1.0, 5.0)
y_bounds = (-1.0, 2.0)
view_x = (-0.12, 1.5)
view_y = (-0.15, 0.4)


def selected_cells(geometry):
    centers = geometry.locations
    x, y = centers[:, 0] / chord, centers[:, 2] / chord
    return ((x >= x_bounds[0]) & (x <= x_bounds[1])
            & (y >= y_bounds[0]) & (y <= y_bounds[1]))


# FlowTorch resolves the companion mesh and concatenates fields in zone_names order.
with HDF5Dataloader(str(root / "snapshots.h5")) as loader:
    write_times = loader.write_times
    time = np.array(write_times, dtype=float)
    assert np.all(np.diff(time) > 0)
    geometries = [loader.geometry(zone) for zone in loader.zone_names]
    masks = [selected_cells(geometry) for geometry in geometries]
    mask = np.concatenate(masks)
    cells = np.count_nonzero(mask)
    assert 0 < cells < mask.size
    volumes_by_zone = loader.weights_by_zone
    volumes = np.concatenate([volumes_by_zone[z].numpy() for z in loader.zone_names])[mask].astype(np.float64)
    assert np.isfinite(volumes).all() and (volumes > 0).all()
    cell_weights = torch.from_numpy(volumes / volumes.sum())
    states = np.empty((2*cells, len(time)), dtype=np.float64)
    for k, instant in enumerate(write_times):
        velocity = loader.load_snapshot("U", instant).numpy()[mask]
        assert np.isfinite(velocity).all() and np.abs(velocity[:, 1]).max() < 1e-8
        states[:, k] = np.concatenate([velocity[:, 0], velocity[:, 2]])

time_star = time / convective_time

# %% [markdown]
# ### Recorded velocity fields
#
# The display window spans $-0.12\le x/c\le1.5$ and $-0.15\le y/c\le0.4$. The two panels show the CFD velocity components at the same instant, on the selected mesh region. Each frame corresponds to one saved CFD field. The clock gives convective time; near the end it jumps across the gaps between saved fields. Each component keeps its own color scale throughout playback.
#
# <video class="light-content" controls loop muted playsinline preload="metadata" width="100%" poster="media/oat-dmd-airfoil-record-light.png" aria-label="Recorded streamwise and transverse velocities side by side"><source src="media/oat-dmd-airfoil-record-light.mp4" type="video/mp4"></video>
# <video class="dark-content" controls loop muted playsinline preload="metadata" width="100%" poster="media/oat-dmd-airfoil-record-dark.png" aria-label="Recorded streamwise and transverse velocities side by side"><source src="media/oat-dmd-airfoil-record-dark.mp4" type="video/mp4"></video>
#
# ### Chronological split and analytical DMD fit
#
# With 205 snapshots we use the first 153 for training and the last 52 for validation. The training data are uniformly sampled. The validation set includes four late outputs at 2.0, 2.4, 2.8 and 2.8001 s. The forecast starts from the last **training** field and uses elapsed physical time through these gaps.
#
# We use a fixed teaching rank of 12 and center the velocity about the training mean. As in Part I, each selected cell receives weight $w_i=V_i/\sum_j V_j$, with the sum over the selected region. We pass the volume fractions to FlowTorch through `weight`. Its SVD repeats the weights for the two stacked velocity blocks and applies their square roots internally. The input snapshots remain in physical velocity coordinates. FlowTorch constructs its POD basis from the whole training trajectory, then fits the operator to successive coefficient pairs. Disabling stationary initialization selects the unconstrained least-squares fit, allowing growth and decay. The constructor sets the rank and model options. Calling `model.fit(...)` once supplies the training trajectory, computes its POD basis, and initializes the evolution operator from successive snapshots. This already gives the standard least-squares DMD model used for the spectrum, spatial modes, and forecast. No fine-tuning is needed.

# %%
cut = 3 * len(time) // 4
dt = time[1] - time[0]
assert np.allclose(np.diff(time[:cut]), dt)
train = torch.from_numpy(states[:, :cut])


def fit_velocity_dmd(training_states, training_times, rank, weight=None):
    """Fit a DMD model to columns of a uniformly sampled training trajectory."""
    model = DMD(rank=rank, subtract_mean=True, stationary_initialization=False, mode="evd", weight=weight)
    with torch.no_grad():
        model.fit(Trajectory(training_states, training_times))
    return model


model = fit_velocity_dmd(train, torch.from_numpy(time[:cut]), rank=12, weight=cell_weights)
with torch.no_grad():
    generator = model.operator.numpy()
    basis = model.svd.U.numpy()  # FlowTorch returns physical, weight-orthonormal POD modes
    z0 = model.encoder(train[:, 0]).numpy()
    forecast = model.predict(train[:, -1], time=torch.from_numpy(time[cut-1:])).mean[:, 1:].numpy()
assert forecast.shape == states[:, cut:].shape and np.isfinite(forecast).all()

# %% [markdown]
# ### Discrete eigenvalues, Strouhal numbers and amplitudes
#
# FlowTorch exposes the physical-time generator. If its eigenpairs are $(\nu_j,\widetilde{\boldsymbol{\phi}}_j)$, the discrete one-step multipliers are $\lambda_j=\exp(\nu_j\Delta t)$. We normalize each eigenvector to unit length and solve $\widetilde{\boldsymbol{\Phi}}\mathbf b=\mathbf z_0$ at the **first training time**. The modal amplitude is $|b_j|$ for one member of a conjugate pair. The amplitudes refer to the training-mean-subtracted field and depend on the choice of initial time. For a real flow, both conjugate members together reconstruct the oscillation.
#
# The discrete eigenvalue plot includes both members. The amplitude spectrum shows only $f_j=\mathrm{Im}(\nu_j)/(2\pi)>0$. The dimensional growth rate is $\gamma_j=\mathrm{Re}(\nu_j)$ in inverse seconds. The growth-rate diagram also includes any zero-frequency modes. We express frequency as the chord-based Strouhal number $St_j=f_j c/U_\infty$ and growth per convective time as $\gamma_j^*=\gamma_j c/U_\infty$. The time axis uses $t^*=tU_\infty/c$ with the original simulation time origin. FlowTorch receives the recorded times in seconds.

# %%
rates, vectors = np.linalg.eig(generator)
vectors /= np.linalg.norm(vectors, axis=0)
b = np.linalg.solve(vectors, z0)
lam = np.exp(rates * dt)
freq = rates.imag / (2*np.pi)
growth = rates.real
strouhal = freq * convective_time
growth_star = growth * convective_time
amp = np.abs(b)
positive = np.flatnonzero(freq > 1e-8)
leading = positive[np.argsort(-amp[positive])[:3]]
order = np.argsort(freq[positive])
print("Cells, training and validation snapshots:", cells, cut, len(time)-cut)
print("Leading positive-frequency modes (St, dimensionless growth rate, amplitude):")
print(np.column_stack([strouhal[leading], growth_star[leading], amp[leading]]))

renderer = os.environ.get("PODI_RENDERER", "latex")
if renderer not in ("latex", "mathtext"):
    raise ValueError("PODI_RENDERER must be latex or mathtext")
style = figure_style(use_tex=resolve_renderer(renderer))
width = WIDTH_MM["double"]/25.4


def spectrum():
    plt.rcParams.update(style)
    fig, axes = plt.subplots(1, 3, figsize=(width, 2.5), layout="constrained")
    circle = np.linspace(0, 2*np.pi, 241)
    ax = axes[0]
    ax.plot(np.cos(circle), np.sin(circle), color="0.5", lw=1)
    ax.scatter(lam.real, lam.imag, s=16, color="#1f77b4")
    ax.set(aspect="equal", xlabel=r"$\mathrm{Re}(\lambda)$", ylabel=r"$\mathrm{Im}(\lambda)$")
    idx = positive[order]
    axes[1].vlines(strouhal[idx], 0, amp[idx], color="#1f77b4")
    axes[1].scatter(strouhal[idx], amp[idx], s=14, color="#1f77b4")
    axes[1].set(xlabel=r"Strouhal number $St$", ylabel=r"Amplitude $|b_j|$ (m/s)")
    keep = freq >= -1e-8
    axes[2].axhline(0, color="0.5", lw=1)
    axes[2].scatter(strouhal[keep], growth_star[keep], s=16, color="#1f77b4")
    axes[2].set(xlabel=r"Strouhal number $St$", ylabel=r"Growth rate $\gamma^*$")
    return fig


save_theme_variants(spectrum, media/"oat-dmd-strouhal-spectrum.png", dpi=300)

# %% [markdown]
# ![Discrete eigenvalues, positive-frequency modal amplitudes and growth rates of the training fit.](media/oat-dmd-strouhal-spectrum-light.png){.light-content width=100%}
# ![Discrete eigenvalues, positive-frequency modal amplitudes and growth rates of the training fit.](media/oat-dmd-strouhal-spectrum-dark.png){.dark-content width=100%}
#
# At rank 12 the three largest positive-frequency amplitudes occur at $St=0.0606$, $0.1213$, and $0.1832$. Their dimensionless growth rates are approximately $-0.00054$, $-0.00206$, and $-0.0113$. The latter two frequencies lie near the second and third harmonics of the first. These are rates of the fitted velocity fluctuations over the training window.
#
# ### Spatial modes on the airfoil mesh
#
# For each of the three largest positive-frequency amplitudes we lift the reduced eigenvector through the physical POD basis, returned by the weighted SVD with the square-root scaling already removed. A complex eigenmode has an arbitrary phase. We rotate its largest-magnitude entry onto the positive real axis before showing the real part. The two rows represent local $U_x$ and $U_y$. Each panel has its own symmetric color scale, set by the 95th percentile of the absolute real component within the displayed window. This makes weaker transverse structures visible. Colorbar extensions indicate saturation in the tails; the plotted values retain the normalization of the joint mode. We draw the original cell faces in Matplotlib to preserve the airfoil boundary. The mode panels and animations zoom in on the whole airfoil and its near wake.
#
# ParaView can display the original time series by opening `snapshots.xdmf` beside both HDF5 files. For a derived vector field in a copy of the dataset, each cropped mode component must first be scattered back to its original zone using the same cell mask; unselected cells can be marked as missing. Their native vector layout is $(\mathrm{Re}(\phi_x),0,\mathrm{Re}(\phi_y))$. A derived cell array also needs a corresponding XDMF attribute for ParaView to discover it.

# %%
def surface_polygons():
    polygons, indices = [], []
    offset = 0
    for geometry, mask in zip(geometries, masks):
        points = geometry.points
        topo = geometry.topology
        front = points[:, 1].min()
        cursor = 0
        local_ids = np.cumsum(mask) - 1
        for i in range(geometry.n_cells):
            code, count = topo[cursor:cursor+2]
            assert code == 16  # XDMF mixed topology: polyhedron
            cursor += 2
            for _ in range(count):
                n = topo[cursor]
                ids = topo[cursor+1:cursor+1+n]
                cursor += 1+n
                if mask[i] and np.allclose(points[ids, 1], front):
                    polygons.append(points[ids][:, [0, 2]] / chord)
                    indices.append(offset + local_ids[i])
        assert cursor == len(topo)
        offset += np.count_nonzero(mask)
    return polygons, np.array(indices)


polygons, shown = surface_polygons()
assert np.array_equal(np.sort(shown), np.arange(cells))
centers_xy = np.concatenate([g.locations[m][:, [0, 2]] for g, m in zip(geometries, masks)]) / chord
in_view = ((centers_xy[:, 0] >= view_x[0]) & (centers_xy[:, 0] <= view_x[1])
           & (centers_xy[:, 1] >= view_y[0]) & (centers_xy[:, 1] <= view_y[1]))


def field_panel(ax, values, limit, cmap):
    collection = PolyCollection(polygons, array=values[shown], cmap=cmap,
                                edgecolors="none", antialiased=False, rasterized=True)
    collection.set_clim(*limit)
    ax.add_collection(collection)
    ax.set(aspect="equal", xlim=view_x, ylim=view_y,
           xlabel=r"$x/c$", ylabel=r"$y/c$")
    return collection


def modes_plot():
    plt.rcParams.update(style)
    fig, axes = plt.subplots(2, len(leading), figsize=(width, 3.8), squeeze=False,
                             layout="constrained", sharex=True, sharey=True)
    for j, index in enumerate(leading):
        mode = basis @ vectors[:, index]
        mode *= np.exp(-1j*np.angle(mode[np.argmax(abs(mode))]))
        components = mode.real.reshape(2, cells)
        for row, values in enumerate(components):
            bound = np.percentile(np.abs(values[in_view]), 95)
            ax = axes[row, j]
            artist = field_panel(ax, values, (-bound, bound), "RdBu_r")
            component = ("x", "y")[row]
            fig.colorbar(artist, ax=ax, orientation="horizontal", extend="both",
                         ticks=[-bound, 0, bound], format="%.1g",
                         label=rf"$\mathrm{{Re}}(\phi_{{{component}}})$")
        axes[0, j].set_title(f"$St={strouhal[index]:.4f}$")
    return fig


save_theme_variants(modes_plot, media/"oat-dmd-airfoil-modes-strouhal-components.png", dpi=300)

# %% [markdown]
# ![Real parts of the three leading oscillatory modes, showing both in-plane components.](media/oat-dmd-airfoil-modes-strouhal-components-light.png){.light-content width=100%}
# ![Real parts of the three leading oscillatory modes, showing both in-plane components.](media/oat-dmd-airfoil-modes-strouhal-components-dark.png){.dark-content width=100%}
#
# ### Forecast against the withheld CFD fields
#
# The FlowTorch decoder returns physical velocity and restores the training mean. We compare the full autonomous forecast with both velocity components at every withheld time. For comparison across fits, the reported validation metric remains the unweighted Euclidean relative error over mesh cells. We also evaluate a constant training-mean predictor, since an apparently small velocity error may mostly reflect the steady background. All three field panels (CFD, DMD, and their difference) use the same chord-normalized coordinates $(x/c,y/c)$, with the leading edge at $(0,0)$ and the trailing edge at approximately $(1,0)$. The field comparison uses the last frame of the densely sampled window and displays prediction minus CFD on a separately labeled symmetric scale.

# %%
truth = states[:, cut:].reshape(2, cells, -1)
prediction = forecast.reshape(truth.shape)
mean = states[:, :cut].mean(axis=1).reshape(2, cells, 1)
denom = np.linalg.norm(truth, axis=1)
error = np.linalg.norm(prediction-truth, axis=1)/denom
baseline = np.linalg.norm(mean-truth, axis=1)/denom
dense_end = np.flatnonzero(~np.isclose(np.diff(time), dt))[0] - cut
print("Dense-window median relative errors, DMD then training mean:",
      np.median(error[:, :dense_end+1], axis=1), np.median(baseline[:, :dense_end+1], axis=1))
print("Final relative errors:", error[:, -1])


def forecast_errors():
    plt.rcParams.update(style)
    fig, axes = plt.subplots(1, 2, figsize=(width, 2.8), layout="constrained", sharey=True)
    for ax, sl, title in zip(axes, [slice(0, dense_end+1), slice(dense_end+1, None)],
                             ["Contiguous holdout", "Later saved fields"]):
        for row, (label, color) in enumerate([(r"$U_x$", "#1f77b4"), (r"$U_y$", "#ff7f0e")]):
            ax.plot(time_star[cut:][sl], 100*error[row,sl], "o", ms=3, color=color, label=label+" DMD")
            ax.plot(time_star[cut:][sl], 100*baseline[row,sl], "+", color=color, label=label+" mean")
        ax.set(title=title, xlabel=r"Convective time $t^*$", yscale="log")
    axes[0].set_ylabel("Relative field error (percent)")
    axes[0].legend(fontsize=8, ncol=2, loc="upper center", bbox_to_anchor=(0.5,-.32))
    return fig


def forecast_fields():
    plt.rcParams.update(style)
    fig, axes = plt.subplots(2, 3, figsize=(width, 3.8), layout="constrained",
                             sharex=True, sharey=True)
    for row, symbol in enumerate([r"$U_x$", r"$U_y$"]):
        ref = truth[row, :, dense_end]
        pred = prediction[row, :, dense_end]
        pair = np.concatenate((ref[in_view], pred[in_view]))
        limits = (pair.min(), pair.max())
        for col, field in enumerate([ref, pred, pred-ref]):
            bound = np.max(abs(field[in_view]))
            artist = field_panel(axes[row,col], field, limits if col<2 else (-bound,bound),
                                 "viridis" if col<2 else "RdBu_r")
            fig.colorbar(artist, ax=axes[row,col], orientation="horizontal", label=symbol+" (m/s)")
    for ax, title in zip(axes[0], ["CFD", "DMD", "DMD minus CFD"]):
        ax.set_title(title)
    fig.suptitle(f"Withheld field at $t^*={time_star[cut+dense_end]:.2f}$")
    return fig


save_theme_variants(forecast_errors, media/"oat-dmd-convective-errors.png", dpi=300)
save_theme_variants(forecast_fields, media/"oat-dmd-airfoil-fields.png", dpi=300)

# %% [markdown]
# ![Relative forecast errors against the withheld velocity fields, compared with the training mean.](media/oat-dmd-convective-errors-light.png){.light-content width=100%}
# ![Relative forecast errors against the withheld velocity fields, compared with the training mean.](media/oat-dmd-convective-errors-dark.png){.dark-content width=100%}
#
# ![CFD, DMD and signed errors for both local velocity components.](media/oat-dmd-airfoil-fields-light.png){.light-content width=100%}
# ![CFD, DMD and signed errors for both local velocity components.](media/oat-dmd-airfoil-fields-dark.png){.dark-content width=100%}
#
# In the contiguous holdout (0.906–1.000 s), the median DMD errors are 2.20% for local $U_x$ and 4.04% for local $U_y$. Predicting the training mean gives 8.93% and 13.58%, respectively. At the final saved time (2.8001 s), the DMD errors are 4.07% and 7.48%. The records at 2.8 and 2.8001 s nearly overlap on the time axis. The gaps between later outputs leave the intervening trajectory unobserved.

#
# ### Forecast rollout on the validation data
#
# Each row follows one velocity component. CFD is on the left and DMD on the right, with a common color scale for the pair. Both columns use the same 52 withheld times. The final four frames are the later saved fields.
#
# <video class="light-content" controls loop muted playsinline preload="metadata" width="100%" poster="media/oat-dmd-airfoil-validation-light.png" aria-label="Withheld CFD and DMD velocity fields side by side"><source src="media/oat-dmd-airfoil-validation-light.mp4" type="video/mp4"></video>
# <video class="dark-content" controls loop muted playsinline preload="metadata" width="100%" poster="media/oat-dmd-airfoil-validation-dark.png" aria-label="Withheld CFD and DMD velocity fields side by side"><source src="media/oat-dmd-airfoil-validation-dark.mp4" type="video/mp4"></video>
#
# The mesh and the camera stay fixed, so we rasterize the cell indices once. Each movie pixel then takes the value of its original finite-volume cell. Pixels outside the mesh, including the airfoil interior, stay masked.

# %%
import imageio_ffmpeg
from PIL import Image, ImageDraw
from matplotlib.animation import FFMpegWriter


def pixel_cells(polygons, shown, nx=720):
    dx = (view_x[1] - view_x[0]) / nx
    ny = round((view_y[1] - view_y[0]) / dx)
    image = Image.new("I", (nx, ny), -1)
    draw = ImageDraw.Draw(image)
    for polygon, cell in zip(polygons, shown):
        if (polygon[:, 0].max() < view_x[0] or polygon[:, 0].min() > view_x[1]
                or polygon[:, 1].max() < view_y[0] or polygon[:, 1].min() > view_y[1]):
            continue
        xy = np.column_stack(((polygon[:, 0] - view_x[0]) / dx,
                              (view_y[1] - polygon[:, 1]) / dx))
        draw.polygon([tuple(point) for point in xy], fill=int(cell))
    return np.asarray(image)


pixels = pixel_cells(polygons, shown)
outside = pixels < 0
record = states.reshape(2, cells, -1)


def velocity_movie(stem, times, reference, predicted=None):
    comparison = predicted is not None
    series = [reference[0], reference[1]] if not comparison else [
        reference[0], predicted[0], reference[1], predicted[1]]
    components = [0, 1] if not comparison else [0, 0, 1, 1]
    titles = [r"$U_x$", r"$U_y$"] if not comparison else ["CFD", "DMD", "CFD", "DMD"]
    limits = [(min(a[in_view].min() for a, c in zip(series, components) if c == row),
               max(a[in_view].max() for a, c in zip(series, components) if c == row))
              for row in (0, 1)]
    for theme in ("light", "dark"):
        settings = ["default"]
        if theme == "dark":
            settings.extend(["dark_background", {"figure.facecolor": "#111111",
                                                 "axes.facecolor": "#111111"}])
        with plt.style.context(settings), plt.rc_context(style):
            fig, axes = plt.subplots(2 if comparison else 1, 2, squeeze=False,
                                     figsize=(8, 5.0 if comparison else 2.8))
            artists = []
            for ax, values, row, title in zip(axes.flat, series, components, titles):
                lower, upper = limits[row]
                artist = ax.imshow(np.ma.array(values[pixels, 0], mask=outside),
                                   extent=(*view_x, *view_y), origin="upper",
                                   interpolation="nearest", cmap="viridis", vmin=lower, vmax=upper)
                artists.append(artist)
                ax.set(title=title, xlabel=r"$x/c$", ylabel=r"$y/c$")
                label = (r"$U_x$" if row == 0 else r"$U_y$") + " (m/s)"
                fig.colorbar(artist, ax=ax, orientation="horizontal", pad=.29, fraction=.055, aspect=40, label=label)
            fig.suptitle(r"Convective time $t^*=$", x=.49, ha="right")
            # Only the changing decimal digits use native text, avoiding a TeX run per frame.
            clock = fig.text(.50, .98, "", va="top", usetex=False)
            fig.subplots_adjust(left=.075, right=.985, bottom=.22 if not comparison else .11,
                                top=.79 if not comparison else .88, wspace=.23, hspace=.94)
            target = media / f"{stem}-{theme}"
            plt.rcParams["animation.ffmpeg_path"] = imageio_ffmpeg.get_ffmpeg_exe()
            writer = FFMpegWriter(fps=12, codec="libx264",
                                  extra_args=["-pix_fmt", "yuv420p", "-movflags", "+faststart"])
            with writer.saving(fig, str(target) + ".mp4", dpi=150):
                for k, instant in enumerate(times):
                    clock.set_text(f"{instant:.3f}")
                    for artist, values in zip(artists, series):
                        artist.set_data(np.ma.array(values[pixels, k], mask=outside))
                    if k == 0:
                        fig.savefig(str(target) + ".png", dpi=150)
                    writer.grab_frame()
            plt.close(fig)


velocity_movie("oat-dmd-airfoil-record", time_star, record)
velocity_movie("oat-dmd-airfoil-validation", time_star[cut:], truth, prediction)
