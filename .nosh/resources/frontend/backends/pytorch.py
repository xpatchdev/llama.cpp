from importlib.util import find_spec
import os
from pathlib import Path
import subprocess
import sys

from interfaces import daughter_eim1
from menu import choose, heading


NAME = "PyTorch"
ROOT = Path(os.getenv("PYTORCH_MODEL_DIR", "models"))


def unavailable():
    for module in ("torch", "safetensors"):
        if find_spec(module) is None:
            return f"Missing {module} in the PyTorch environment"


def models():
    if ROOT.name == "daughter-eim1":
        return [] if daughter_eim1.missing(ROOT) else [ROOT]
    return [folder for folder in sorted(ROOT.rglob("daughter-eim1"))
            if folder.is_dir() and not daughter_eim1.missing(folder)]


def run():
    settings = {}
    while True:
        heading(NAME)
        paths = models()
        choices = {}
        for i, path in enumerate(paths, 1):
            size = (path / "model.safetensors").stat().st_size / 2**20
            suffix = f"   {path.relative_to(ROOT)}" if len(paths) > 1 else ""
            choices[str(i)] = f"Daughter EIM1   Chinese poetry   {size:.2f} MiB{suffix}"
        if not paths:
            folder = ROOT if ROOT.name == "daughter-eim1" else ROOT / "daughter-eim1"
            print(f"  {folder} needs {', '.join(daughter_eim1.missing(folder))}.")
        choices.update(P="Python shell", R="Refresh", B="Back")
        choice = choose(choices, "Select model")
        if choice == "B":
            return
        if choice == "P":
            subprocess.run([sys.executable, "-I"])
        elif choice != "R":
            folder = paths[int(choice) - 1]
            daughter_eim1.run(folder, settings.setdefault(folder, daughter_eim1.Settings()))
