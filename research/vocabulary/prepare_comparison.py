"""Build standalone comparison trees from the shared FRX modules and overrides."""
from pathlib import Path
import shutil
import sys


ROOT = Path(__file__).resolve().parent
SCRIPTS = ("benchmark.py", "crossover.py", "fixtures.py", "multigroup.py", "summarize.py")
# Four unrelated modules were present on the benchmark PC. The original
# manifests retain their hashes. They are neither imported nor distributed.
OMITTED = ("foldmatrix.py", "foldquery.py", "foldquery_ui.py", "foldserve.py")


def prepare(dest):
    dest = Path(dest)
    dest.mkdir(exist_ok=False)
    for name in SCRIPTS:
        shutil.copyfile(ROOT / name, dest / name)
    for name in ("FoldRAM", "baseline", "previous"):
        target = dest / name
        target.mkdir()
        for src in sorted((ROOT / "FoldRAM").glob("*.py")):
            if src.name.startswith("test_") and src.name != "test_adaptive_frx.py":
                continue
            if name != "FoldRAM" and src.name == "foldvocab.py":
                continue
            if name == "previous" and src.name in ("foldreuse.py", "foldvault.py", "test_adaptive_frx.py"):
                continue
            override = ROOT / name / src.name
            shutil.copyfile(override if override.is_file() else src, target / src.name)
    return dest


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("Usage: python -I -B prepare_comparison.py NEW_DIRECTORY")
    print(prepare(sys.argv[1]).resolve())
