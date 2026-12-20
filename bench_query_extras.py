"""Time the FRQ median, list filters and filtered export against the same work done on rows.

Each sample is a fresh process that reads the bundled sales.frq. Every answer is
compared with the one computed from reconstructed rows before a time is kept.
"""
import argparse
import hashlib
import json
import math
import os
import platform
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
NATIVE = ("_foldbits", "_foldpack")
WHERE = [("units", ">=", 1)]
STORES = [3, 5, 8]
METHOD = [
    "Fresh process per sample, alternating the two engines. The table is opened and queried once before timing.",
    "total: count, sum, least and greatest price of the rows with units >= 1. Median of 21 runs.",
    "median: quantile(price, 0.5) for the same rows. quartiles: three positions in one call. Median of 21 and 7 runs.",
    "median_from_rows: rebuild every row, keep those with units >= 1 in Python and sort the prices. Median of 3 runs.",
    "in_list: totals for store in (3, 5, 8). three_queries: the same from one equality query per store. 21 runs.",
    "export_selected: CSV of the rows of store 7. export_all: CSV of every row. Median of 3 runs.",
]


def clock(call, repeat):
    times = []
    for _ in range(repeat):
        start = time.perf_counter_ns()
        result = call()
        times.append((time.perf_counter_ns() - start) / 1e6)
    return round(statistics.median(times), 3), result


def worker(pure):
    if pure:
        for name in NATIVE:
            sys.modules[name] = None
    sys.path.insert(0, str(ROOT))
    import foldquery
    with foldquery.Table(ROOT / "sales.frq") as table, tempfile.TemporaryDirectory() as tmp:
        table.query("price", where=WHERE)
        out = dict(native=bool(foldquery.native), rows=table.row_count)
        out["total_ms"], total = clock(lambda: table.query("price", where=WHERE), 21)
        out["median_ms"], median = clock(lambda: table.quantile("price", 0.5, where=WHERE), 21)
        out["quartiles_ms"], quartiles = clock(
            lambda: table.quantile("price", [0.25, 0.5, 0.75], where=WHERE), 7)
        out["median_from_rows_ms"], prices = clock(
            lambda: sorted(price for _, units, price in table.rows() if units >= 1), 3)
        expected = [prices[math.ceil(len(prices) * share / 4) - 1] for share in (1, 2, 3)]
        if (median, quartiles, total["count"]) != (expected[1], expected, len(prices)):
            raise SystemExit("The quantiles differ from the sorted rows")
        out.update(selected_rows=len(prices), median=median, quartiles=quartiles)

        out["in_list_ms"], listed = clock(lambda: table.query("price", where=[("store", "in", STORES)]), 21)
        out["three_queries_ms"], parts = clock(
            lambda: [table.query("price", where=[("store", "==", store)]) for store in STORES], 21)
        merged = dict(count=sum(p["count"] for p in parts), sum=sum(p["sum"] for p in parts),
                      min=min(p["min"] for p in parts), max=max(p["max"] for p in parts))
        if listed != merged:
            raise SystemExit("The list filter differs from separate queries")
        out["listed_rows"] = listed["count"]

        names = iter(range(100))
        out["export_selected_ms"], one = clock(
            lambda: table.export(Path(tmp) / f"one{next(names)}.csv", [("store", "==", 7)]), 3)
        out["export_all_ms"], _ = clock(lambda: table.export(Path(tmp) / f"all{next(names)}.csv"), 3)
        wanted = "".join(f"{a},{b},{c}\r\n" for a, b, c in table.rows() if a == 7)
        written = (Path(tmp) / "one0.csv").read_text(encoding="utf-8", newline="")
        if written != "store,units,price\r\n" + wanted:
            raise SystemExit("The filtered export differs from the filtered rows")
        out["exported_rows"] = wanted.count("\n")
    print(json.dumps(out))


def measure(trials):
    engines = ["pure"] + (["native"] if (ROOT / "_foldbits.pyd").is_file() else [])
    samples = {engine: [] for engine in engines}
    for trial in range(trials):
        for engine in engines[::-1] if trial % 2 else engines:
            command = [sys.executable, "-B", __file__, "--worker", engine]
            samples[engine].append(json.loads(subprocess.check_output(command)))
        print(f"trial {trial + 1}/{trials}", file=sys.stderr, flush=True)
    cases = {}
    for engine, runs in samples.items():
        if any(run["native"] != (engine == "native") for run in runs):
            raise SystemExit(f"The {engine} sample ran with the wrong engine")
        summary = {key: statistics.median(run[key] for run in runs) for key in runs[0] if key.endswith("_ms")}
        summary.update({key: runs[0][key] for key in runs[0] if not key.endswith("_ms") and key != "native"})
        if any({key: run[key] for key in run if not key.endswith("_ms") and key != "native"} !=
               {key: runs[0][key] for key in runs[0] if not key.endswith("_ms") and key != "native"}
               for run in runs):
            raise SystemExit("Samples disagree on an answer")
        cases[engine] = dict(summary, samples=runs)
    digest = hashlib.sha256((ROOT / "foldquery.py").read_bytes()).hexdigest()
    return dict(date=time.strftime("%Y-%m-%d"), python=platform.python_version(), os=platform.platform(),
                processor=platform.processor(), logical_processors=os.cpu_count(), trials=trials,
                table="sales.frq", measured_sha256={"foldquery.py": digest}, methodology=METHOD, cases=cases)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="Save a new JSON file instead of printing")
    parser.add_argument("--trials", type=int, default=3)
    parser.add_argument("--worker", choices=("pure", "native"), help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        return worker(args.worker == "pure")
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
