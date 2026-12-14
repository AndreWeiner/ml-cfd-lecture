"""From the course root: .venv-quarto/bin/python scripts/package_cylinder_bo.py"""
import jupytext
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

root = Path(__file__).resolve().parents[1]
files = [
    "bayesian_optimization_exercise.py", "cylinder_active.py", "cylinder_active.csv",
    "figure_style.py", "figure_utils.py",
    "bayesian_optimization_code.py", "cylinder_trial.py", "cylinder_reference.py",
    "cylinder_sequential.csv", "cylinder_sequential.py", "stationary_lift.csv", "cylinder_histories.csv",
    "cylinder_settings.csv", "thesis_history.csv", "cylinder_comparison.csv",
]
case = root / "test_cases/cylinder2D"
with ZipFile(root / "notebooks/cylinder_bo.zip", "w", ZIP_DEFLATED) as archive:
    notebook = jupytext.read(root / "notebooks/bayesian_optimization_exercise.py")
    archive.writestr("notebooks/bayesian_optimization_exercise.ipynb",
                     jupytext.writes(notebook, fmt="ipynb"))
    for theme in ("light", "dark"):
        image = f"notebooks/media/bo-active-{theme}.svg"
        archive.write(root / image, image)
    for name in files:
        archive.write(root / "notebooks" / name, "notebooks/" + name)
    archive.write(root / "setup-env", "setup-env")
    archive.write(root / "references.bib", "references.bib")
    for folder in ("0.org", "constant", "system"):
        for path in sorted((case / folder).iterdir()):
            if path.is_file():
                archive.write(path, path.relative_to(root))
