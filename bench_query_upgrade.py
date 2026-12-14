"""Compare FRQ writers on identical tables, verifying serialized bytes and full restoration."""
import argparse
import hashlib
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path
import platform
import random
import statistics
import subprocess
import sys
import tempfile
from time import perf_counter_ns

from compare_tables import source_file, ROOT, ROW, TERRAIN, FIELDS, SEED
from ram_bench import memory, elapsed_ms

OLD = ROOT / "benchmarks" / "baseline" / "foldquery_pre.py"
OLD_SHA = "76fe52d062227547c5fc7a12294d9480ad70507409a455f9e0b024594b119240"
METHODS = ("old_rows", "new_rows", "new_buffer", "old_csv", "new_csv")


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def previous():
    if sha(OLD) != OLD_SHA:
        raise ValueError("The archived FRQ writer changed")
    spec = spec_from_file_location("foldquery_pre", OLD)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def worker(folder, method, columns):
    if method.startswith("old_"):
        fq = previous()
    else:
        import foldquery as fq
        if not fq.packer:
            raise RuntimeError("Build _foldpack before running this benchmark")
    target = folder / method
    csv = folder / "projected.csv"
    if not method.endswith("_csv"):
        data = (folder / "raw").read_bytes()
    start = perf_counter_ns()
    if method.endswith("_csv"):
        fq.build(csv, target)
    elif method == "new_buffer":
        fq.build_int32(target, columns, data)
    else:
        fq.build_rows(target, columns, ROW.iter_unpack(data))
    ms = elapsed_ms(start)
    return dict(ms=ms, **memory())


def dataset(folder, name, repeat):
    raw = source_file(folder, name, 1 << 20, ROOT / "trial" / "covertype.zip")
    columns = TERRAIN if name == "terrain" else FIELDS
    with (folder / "projected.csv").open("x", encoding="utf-8", newline="\n") as out:
        out.write(",".join(columns)+"\n")
        out.writelines(f"{a},{b},{v}\n" for a,b,v in ROW.iter_unpack(raw.read_bytes()))
    rng = random.Random(SEED)
    methods = {k: [] for k in METHODS}
    digest = None
    for i in range(repeat):
        order = list(METHODS)
        rng.shuffle(order)
        for method in order:
            cmd = [sys.executable, "-B", __file__, "--worker", method, "--folder", folder,
                   "--dataset", name]
            sample = json.loads(subprocess.check_output(cmd))
            target = folder / method
            digest = digest or sha(target)
            if sha(target) != digest:
                raise ValueError(f"FRQ changed for {name} / {method}")
            if i == 0 and method == "new_buffer":
                with previous().Table(target) as table:
                    if tuple(columns) != table.columns:
                        raise ValueError("Old reader observed a different schema")
                    recovered = hashlib.sha256()
                    for row in table.rows():
                        recovered.update(ROW.pack(*row))
                    if recovered.hexdigest() != sha(raw):
                        raise ValueError("Row mismatch when read by previous version")
                size = target.stat().st_size
            methods[method].append(sample)
            target.unlink()  # Only this worker's output inside the private scratch folder.
    return dict(rows=raw.stat().st_size // ROW.size, columns=columns, source_sha256=sha(raw),
                frq_sha256=digest, stored_bytes=size, verified_identical=True,
                methods={k: dict(median_ms=statistics.median(x["ms"] for x in v),
                                 median_peak_bytes=statistics.median(x["peak_working_set_bytes"] for x in v),
                                 samples=v) for k,v in methods.items()})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path)
    p.add_argument("--repeat", type=int, default=3)
    p.add_argument("--worker", choices=METHODS, help=argparse.SUPPRESS)
    p.add_argument("--folder", type=Path, help=argparse.SUPPRESS)
    p.add_argument("--dataset", choices=("terrain", "sales"), help=argparse.SUPPRESS)
    args = p.parse_args()
    if args.worker:
        print(json.dumps(worker(args.folder, args.worker, TERRAIN if args.dataset == "terrain" else FIELDS)))
        return
    if args.repeat <= 0 or (args.out and args.out.exists()):
        p.error("Use a positive repeat count and a new output path")
    previous()
    (ROOT / "trial").mkdir(exist_ok=True)
    d = dict(python=platform.python_version(), seed=SEED, repeat=args.repeat,
             old_sha256=OLD_SHA, new_sha256=sha(ROOT / "foldquery.py"),
             packer_sha256=sha(ROOT / "_foldpack.pyd"), datasets={}, methodology=[
                 "Temporary fresh files including fsync. New process per build, shuffled order. No OS cache flush.",
                 "rows starts with resident little-endian int32 triples, including iter_unpack. buffer consumes those same bytes directly.",
                 "csv includes opening and parsing a UTF-8 file with a header and the three integer columns. CSV preparation excluded.",
                 "SHA-256 checked on all FRQs. Full table restored using the previous reader and compared to the raw source.",
                 "UCI Covertype, J. Blackard (1998), CC BY 4.0, https://doi.org/10.24432/C50K5N, aspect/slope/elevation. Sales is synthetic."])
    for name in ("terrain", "sales"):
        with tempfile.TemporaryDirectory(dir=ROOT / "trial") as temp:
            d["datasets"][name] = dataset(Path(temp), name, args.repeat)
    text = json.dumps(d, indent=2, allow_nan=False)
    if args.out:
        with args.out.open("x", encoding="utf-8") as f:
            f.write(text+"\n")
    else:
        print(text)


if __name__ == "__main__":
    main()
