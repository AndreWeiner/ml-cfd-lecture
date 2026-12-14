"""Generate a fresh serial OpenFOAM.com v2606 trial from the course cylinder."""
from pathlib import Path
import os
import re
import shutil
import subprocess
import time

import numpy as np


A_MAX, ST_MAX = 3.5, 1.4


def configure(case, x, end=10):
    amplitude, st = x
    speed, diameter = 1.0, 0.1
    frequency = st * speed / diameter
    if not (0 <= amplitude <= A_MAX and 0 <= st <= ST_MAX):
        raise ValueError("Expected A in [0,3.5] and St in [0,1.4]")
    template = Path(__file__).resolve().parents[1] / "test_cases/cylinder2D"
    case.mkdir(parents=True)
    for name in ["system", "constant", "0.org"]:
        shutil.copytree(template/name, case/("0" if name == "0.org" else name))

    def patch(name, replacements):
        path = case/name
        text = path.read_text()
        for key, value in replacements.items():
            text, count = re.subn(r"(?m)^(\s*" + key + r"\s+)[^;]+;",
                                  lambda m: m[1]+str(value)+";", text, count=1)
            if not count:
                raise ValueError(key)
        path.write_text(text)

    # The parabolic inlet has a mean speed of 2/3 of its maximum.
    inlet = case/"system/setExprBoundaryFieldsDict"
    profile = inlet.read_text()
    if profile.count("4*1.0*pos().y()") != 1:
        raise ValueError("Unexpected inlet profile")
    inlet.write_text(profile.replace("4*1.0*pos().y()", "4*1.5*pos().y()").replace("Um 1.0;", "Um 1.5;"))

    patch("system/blockMeshDict", dict(blocksInR=10, blocksOutR=6, blocksCirc=12,
                                      blocksWake=44, blocksInlet=6, gradIn=.25))
    patch("system/controlDict", dict(endTime=end, writeInterval=end, writeFormat="ascii"))
    patch("system/fvSolution", dict(nNonOrthogonalCorrectors=0))
    path = case/"0/U"
    wall = """cylinder
    {
        type rotatingWallVelocity;
        origin (0.2 0.2 0.005);
        axis (0 0 1);
        omega
        {
            type sine;
            frequency %g;
            amplitude %g;
            scale %g;
            level 0;
        }
        value uniform (0 0 0);
    }

    "(top|bottom)" """ % (frequency, amplitude, 2*speed/diameter)
    text = path.read_text().replace('"(cylinder|top|bottom)"', wall.rstrip())
    if "rotatingWallVelocity" not in text:
        raise ValueError("Unexpected wall definition")
    path.write_text(text)


def coefficients(path, end=10):
    header = next(line for line in path.read_text().splitlines() if line.startswith("# Time"))
    names = header[1:].split()
    data = np.loadtxt(path, usecols=[names.index(k) for k in ("Time", "Cd", "Cl")])
    if (not np.isfinite(data).all() or len(data) != round(end/.002)
            or not np.allclose(data[:, 0], np.arange(1, len(data)+1)*.002)):
        raise ValueError("Incomplete or invalid force history")
    return data


def run_trial(case, x, end=10):
    start = time.monotonic()
    image = os.environ.get("ML_CFD_IMAGE")
    if not image or not Path(image).is_file():
        raise FileNotFoundError("Course SIF unavailable. Has setup-env been sourced?")
    configure(case, x, end)
    # The course runscript initializes OpenFOAM in the container.
    commands = """
        set -e
        blockMesh > log.blockMesh 2>&1
        setExprBoundaryFields > log.setExprBoundaryFields 2>&1
        potentialFoam -writephi > log.potentialFoam 2>&1
        pimpleFoam > log.pimpleFoam 2>&1
    """
    with (case/"log.apptainer").open("w") as log:
        subprocess.run(["apptainer", "run", "--cleanenv", "--bind", f"{case.resolve()}:/case",
                        "--pwd", "/case", str(Path(image).resolve()), "bash", "-c", commands],
                       cwd=case, stdout=log, stderr=subprocess.STDOUT, check=True)
    log = (case/"log.pimpleFoam").read_text()
    if "not converged" in log or not log.strip().endswith("End"):
        raise RuntimeError(f"Check solver convergence in {case}")
    data = coefficients(case/"postProcessing/forces/0/coefficient.dat", end)
    window = data[data[:, 0] > end/2, 1:]
    return (*window.mean(axis=0), *np.ptp(window, axis=0), time.monotonic()-start)
