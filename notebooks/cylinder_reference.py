"""Generate the lecture histories, literature comparison and best BoTorch case.

From the course root with the Python environment and setup-env active:
python notebooks/cylinder_reference.py /tmp/new-cylinder-reference
The output directory must be new. With --extract, existing cases supply the data.
"""
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from scipy.signal import find_peaks

from cylinder_trial import run_trial, coefficients, A_MAX, ST_MAX


def reference(root, extract=False):
    trials = np.loadtxt(Path(__file__).with_name("cylinder_sequential.csv"), delimiter=",")
    best = trials[trials[:, 4].argmin(), :2]
    settings = np.vstack([[0., 0.],
                          np.random.default_rng(42).uniform([0, 0], [A_MAX, ST_MAX], (2, 2)),
                          [2.294, .7128], best])
    cases = [root / name for name in ("stationary", "random1", "random2", "thesis", "best_sequential")]
    if not extract:
        root.mkdir(parents=True)
        with ThreadPoolExecutor(4) as pool:
            list(pool.map(run_trial, cases, settings, [25]*len(cases)))

    traces = []
    for case, (amplitude, st) in zip(cases, settings):
        data = coefficients(case / "postProcessing/forces/0/coefficient.dat", 25)
        selected = data[data[:, 0] > 20, 1:]
        print(case.name, amplitude, st, selected.mean(0), np.ptp(selected, axis=0))
        if case == cases[0]:
            lift = data[data[:, 0] > 15][:, [0, 2]]
            peaks = find_peaks(lift[:, 1], distance=110)[0]
            times = lift[peaks, 0]
            print("Lift maxima", len(times), times[0], times[-1], "Hz", 1/np.diff(times).mean())
            np.savetxt(root / "stationary_lift.csv", lift, fmt="%.10g", delimiter=",",
                       header="time_s,Cl")
        traces.append(selected)
    np.savetxt(root / "cylinder_settings.csv", settings[:3], delimiter=",", header="A,St")
    np.savetxt(root / "cylinder_histories.csv", np.column_stack([data[-2500:, 0], *traces[:3]]),
               fmt="%.10g", delimiter=",", header="t_s,Cd_0,Cl_0,Cd_1,Cl_1,Cd_2,Cl_2")
    np.savetxt(root / "cylinder_comparison.csv",
               np.column_stack([data[-2500:, 0], traces[0], traces[4]]),
               fmt="%.10g", delimiter=",", header="t_s,Cd_stationary,Cl_stationary,Cd_best,Cl_best")
    np.savetxt(root / "thesis_history.csv", np.column_stack([data[-2500:, 0], traces[3]]),
               fmt="%.10g", delimiter=",", header="t_s,Cd,Cl")


if __name__ == "__main__":
    reference(Path(sys.argv[1]), "--extract" in sys.argv)
