"""Compare local FoldRAM FRX code to the pinned pre-upgrade implementation.

Run with trial/format_env/Scripts/python.exe -B bench_frx_upgrade.py --out REPORT.json
Use --source csv, snapshots, random or a path to measure one individual fixture.
"""
import argparse
from compression import zstd
import gzip
import hashlib
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path
import platform
import random
import shutil
import subprocess
import sys
import tempfile
import zipfile

from compare_formats import FIXTURES, UCI_SHA256, check
from ram_bench import READ, SEED
import ram_fixture

ROOT = Path(__file__).resolve().parent
WORK = ROOT / "trial" / "frx-ab"
REVISION = "a71154358bcf9cddc38db8d467cec7611468fce1"
BASELINE = WORK / "baseline.py"
ROWS = ROOT / "_foldrows.pyd"
OLD_SHA = "39840d42b32b3964456e7e8f10f47903b10d6d4c23fe3e92075592f9fabe9792"
ROWS_SHA = "8cddd50e2009aa99fcc23ca505fa28d55f87f2714c2322cb9d528f70a7063823"
STORAGE = {"old": "old", "new": "new", "new_on_old": "old",
           "old_on_new": "new", "seek4k": "seek4k", "mmap": "raw"}


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def prepare_baseline():
    WORK.mkdir(parents=True, exist_ok=True)
    if not BASELINE.exists():
        data = subprocess.check_output(["git", "show", REVISION+":foldfast.py"], cwd=ROOT)
        check(hashlib.sha256(data).hexdigest() == OLD_SHA, "Wrong Git revision")
        with BASELINE.open("xb") as out:
            out.write(data)
    check(sha(BASELINE) == OLD_SHA, "Changed FRX baseline")
    check(ROWS.is_file(), "Build _foldrows.pyd with build_rows.ps1 before comparing readers")


def worker(args):
    # Both readers use the same local build of the unchanged row codec.
    # Reuse compare_seek's exact workload and measurement boundaries for all modes.
    name = args.worker
    if name in ("old", "old_on_new"):
        for mod, path in (("_foldrows", ROWS), ("foldfast", BASELINE)):
            spec = spec_from_file_location(mod, path)
            module = module_from_spec(spec)
            sys.modules[mod] = module
            spec.loader.exec_module(module)
    import compare_seek
    args.source = Path(args.source)
    args.directory /= STORAGE[name]
    if name == "seek4k":
        args.worker = {"build": "seek_4k", "scan": "native_seek_4k"}.get(
            args.stage, "native_cached_seek_4k")
    elif name != "mmap":
        args.worker = "frx"
    return compare_seek.measure(args)


def dataset(source, directory, args):
    size = source.stat().st_size
    check(size >= READ, "Input must contain at least one complete 4 KiB page")
    rng = random.Random(args.order_seed)

    def stage(action, methods):
        order = methods.copy()
        rng.shuffle(order)
        result = {}
        for key in order:
            call = [sys.executable, "-B", __file__, "--worker", key, "--stage", action,
                    "--directory", directory, "--source", source, "--ops", str(args.ops),
                    "--repeats", str(args.repeats)]
            result[key] = json.loads(subprocess.check_output(call))
        return result

    writers = ["old", "new"] + ([] if args.no_seek else ["seek4k"])
    for key in writers:
        (directory / key).mkdir()
    builds = stage("build", writers)
    for key, row in builds.items():
        row["sha256"] = sha(directory / key / ("seek_4k" if key == "seek4k" else "frx"))
    same = builds["old"]["sha256"] == builds["new"]["sha256"]
    methods = ["mmap", *writers]
    if not same:
        methods.append("new_on_old")
    # Always exercise the original implementation on a freshly built FRX.
    scan = stage("scan", methods + ["old_on_new"])
    check(len({row["sha256"] for row in scan.values()}) == 1, "Full-file SHA-256 mismatch")
    trials = {}
    for workload in ("uniform", "hot"):
        rows = trials[workload] = stage(workload, methods)
        for name, row in rows.items():
            for field in ("probe_sha256", "crc32_by_pass"):
                check(row[field] == rows["mmap"][field], f"{name} {workload} mismatch: {field}")
    return dict(input=source.name, input_bytes=size, identical_frx=same, builds=builds,
                scan=scan, **trials, verified_sha256=True, verified_crc32=True)


def fixtures(source, folder):
    if source and source not in FIXTURES:
        return {"custom": Path(source).resolve(strict=True)}
    selected = [source] if source else ["csv", "snapshots", "random"]
    if "csv" in selected:
        with zipfile.ZipFile(ROOT / "trial" / "covertype.zip") as z:
            with z.open("covtype.data.gz") as f:
                check(hashlib.file_digest(f, "sha256").hexdigest() == UCI_SHA256, "Covertype")
            with z.open("covtype.data.gz") as f, gzip.GzipFile(fileobj=f) as g:
                with (folder / FIXTURES["csv"]).open("xb") as out:
                    shutil.copyfileobj(g, out)
    if "snapshots" in selected or "random" in selected:
        ram_fixture.build(folder)
    return {key: folder / FIXTURES[key] for key in selected}


def benchmark(args):
    import compare_seek
    import native_seek
    prepare_baseline()
    if not args.no_seek:
        native_seek._load()
    report = dict(
        revision=REVISION, old_sha256=OLD_SHA, old_rows_sha256=sha(ROWS),
        matches_recorded_row_binary=sha(ROWS) == ROWS_SHA,
        new_sha256=sha(ROOT / "foldfast.py"), python=platform.python_version(),
        page_codec_sha256=sha(ROOT / "_foldpages.pyd") if (ROOT / "_foldpages.pyd").exists() else None,
        os=platform.platform(), pyzstd=compare_seek.pyzstd.__version__, zstd=zstd.zstd_version,
        native_seek=None if args.no_seek else native_seek.VERSION, ops=args.ops,
        repeats=args.repeats, order_seed=args.order_seed, storage=STORAGE, read_bytes=READ,
        cache_bytes=compare_seek.BUDGET, seeds=[SEED+i for i in range(args.repeats+1)],
        methodology=[
            "Fresh process per method and stage, shuffled order recorded by key order. OS caches retained.",
            "Build includes fsync. Scan reads 1 MiB chunks with SHA-256. Build and scan run once.",
            "seek4k uses pyzstd level 3, official C reader and a 16 MiB output LRU on random reads.",
            "FRX uses each implementation's own default reader with a 16 MiB cache budget.",
            "Each random worker reads the same probe and one warm-up, then new aligned traces per pass.",
            "Hot selects 95% of offsets from the first 8 MiB. All passes include CRC32 of every read.",
            "Peak working set includes interpreter and resident mappings. Setup excluded from warm medians.",
            "old_on_new checks backward compatibility. If FRX bytes match, new also covers new_on_old.",
            "CSV is J. Blackard (1998), UCI Covertype, CC BY 4.0, https://doi.org/10.24432/C50K5N"
        ], datasets={})
    with tempfile.TemporaryDirectory(dir=WORK) as tmp:
        for key, path in fixtures(args.source, Path(tmp)).items():
            print(f"Measuring {key}", file=sys.stderr, flush=True)
            with tempfile.TemporaryDirectory(dir=tmp) as sub:
                report["datasets"][key] = dataset(path, Path(sub), args)
    check(sha(ROOT / "foldfast.py") == report["new_sha256"], "FRX code changed during measurement")
    check(sha(ROWS) == report["old_rows_sha256"], "Row codec changed during measurement")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--ops", type=int, default=12000)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--order-seed", type=int, default=SEED)
    parser.add_argument("--no-seek", action="store_true", help="Omit official seekable Zstd")
    parser.add_argument("--worker", choices=STORAGE, help=argparse.SUPPRESS)
    parser.add_argument("--stage", choices=("build", "scan", "uniform", "hot"), help=argparse.SUPPRESS)
    parser.add_argument("--directory", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if min(args.ops, args.repeats) < 1:
        parser.error("Use positive --ops and --repeats")
    if args.out and args.out.exists():
        parser.error("Choose a fresh output path")
    result = worker(args) if args.worker else benchmark(args)
    data = json.dumps(result, indent=2, allow_nan=False)
    if args.out:
        with args.out.open("x", encoding="utf-8") as out:
            out.write(data+"\n")
    else:
        print(data)


if __name__ == "__main__":
    main()
