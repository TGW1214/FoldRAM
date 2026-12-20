"""Time restoring a .fold whose decoded pages exceed the cache, before and after batching.

The input is the 16 MiB of standard-library source used by bench_changes.py. Its
archive has more pages than the small budgets below can hold. "before" is fold.py
of the commit given by BEFORE, which reads such an archive line by line.
"""
import argparse
import hashlib
import json
import os
import platform
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
BEFORE = "63265b1"  # Add progress with cancel, grouped totals and concurrent serving; speed up pure-Python paths
MIB = 1 << 20
BUDGETS = {"before": (0, 4 * MIB), "after": (0, MIB, 4 * MIB, 64 * MIB)}
METHOD = [
    "Fresh process per sample, alternating the two revisions. OS caches retained. Packing is not timed.",
    "Each sample opens the archive with the given cache budget and restores it to a new file.",
    "The SHA-256 of every restored file must equal the source. page_decodes counts decoded dictionary pages.",
    "A budget of 0 keeps the minimum of eight pages. 64 MiB holds every page, so no batching happens there.",
]


def worker(code, work, budget):
    sys.path.insert(0, str(code))
    import fold
    target = work / f"restored-{os.getpid()}.bin"
    start = time.perf_counter_ns()
    with fold.Archive(work / "text.fold", budget) as archive, target.open("xb") as out:
        digest = hashlib.sha256()
        for block in archive.chunks():
            digest.update(block)
            out.write(block)
        stats = archive.stats()
    elapsed = (time.perf_counter_ns() - start) / 1e6
    target.unlink()
    print(json.dumps(dict(restore_ms=round(elapsed, 3), sha256=digest.hexdigest(), pages=stats["pages"],
                          cache_pages=stats["cache_pages"],
                          page_decodes=stats["page_reads"] + stats.get("batch_page_reads", 0))))


def measure(trials):
    sys.path.insert(0, str(ROOT))
    import bench_changes
    import fold
    (ROOT / "trial").mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=ROOT / "trial", prefix="fold-") as tmp:
        work, old = Path(tmp) / "work", Path(tmp) / "before"
        work.mkdir()
        old.mkdir()
        (old / "fold.py").write_bytes(subprocess.check_output(["git", "show", f"{BEFORE}:fold.py"], cwd=ROOT))
        bench_changes.text_source(work / "text.bin")
        expected = hashlib.sha256((work / "text.bin").read_bytes()).hexdigest()
        fold.pack(work / "text.bin", work / "text.fold")
        samples = {label: {budget: [] for budget in budgets} for label, budgets in BUDGETS.items()}
        for trial in range(trials):
            order = [("before", old), ("after", ROOT)]
            for label, code in order[::-1] if trial % 2 else order:
                for budget in BUDGETS[label]:
                    command = [sys.executable, "-B", __file__, "--worker", code, "--work", work,
                               "--budget", str(budget)]
                    sample = json.loads(subprocess.check_output(command))
                    if sample.pop("sha256") != expected:
                        raise SystemExit(f"{label} restored different bytes with a budget of {budget}")
                    samples[label][budget].append(sample)
            print(f"trial {trial + 1}/{trials}", file=sys.stderr, flush=True)
        size = (work / "text.fold").stat().st_size
    cases = {label: {f"{budget // MIB} MiB": dict(
        restore_ms=statistics.median(run["restore_ms"] for run in runs),
        page_decodes=runs[0]["page_decodes"], cache_pages=runs[0]["cache_pages"], samples=runs)
        for budget, runs in budgets.items()} for label, budgets in samples.items()}
    return dict(date=time.strftime("%Y-%m-%d"), python=platform.python_version(), os=platform.platform(),
                processor=platform.processor(), logical_processors=os.cpu_count(), trials=trials,
                before=BEFORE, measured_sha256={"fold.py": hashlib.sha256((ROOT / "fold.py").read_bytes()).hexdigest()},
                source_bytes=16 * MIB, fold_bytes=size, pages=samples["after"][0][0]["pages"],
                methodology=METHOD, cases=cases)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="Save a new JSON file instead of printing")
    parser.add_argument("--trials", type=int, default=3)
    parser.add_argument("--worker", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--work", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--budget", type=int, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        return worker(args.worker, args.work, args.budget)
    if args.trials < 1 or (args.out and args.out.exists()):
        parser.error("Use a positive number of trials and a new output path")
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)  # Now, not after minutes of measuring.
    text = json.dumps(measure(args.trials), indent=2, allow_nan=False)
    if args.out:
        with args.out.open("x", encoding="utf-8", newline="\n") as out:
            out.write(text + "\n")
    else:
        print(text)


if __name__ == "__main__":
    main()
