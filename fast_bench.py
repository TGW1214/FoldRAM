"""Compare FoldRAM 2 to uncompressed reads and both FoldRAM 1 block sizes."""

import argparse
import hashlib
import json
import mmap
import platform
import random
import statistics
import subprocess
import sys
import tempfile
import zlib
from array import array
from compression import zstd
from contextlib import ExitStack
from pathlib import Path
from time import perf_counter_ns

from ram_bench import MIB, READ, SEED, elapsed_ms, memory, trace

V1 = {"v1_64k": 65536, "v1_4k": 4096}
WORKLOADS = ("hot", "uniform", "changing")


def offsets(size, workload, ops, iteration):
    if workload != "changing":
        return trace(size, workload, ops)
    # Match the original uniform trace for pass 0, then change only the RNG seed.
    rng = random.Random(SEED + iteration)
    pages = size // READ
    result = array("Q", (READ * rng.randrange(pages) for _ in range(ops)))
    rng.shuffle(result)
    return result


def measure(args):
    # Load identical application modules across methods, outside timed sections.
    from foldfast import Image, build
    if not args.skip_v1:
        from foldram import Store, create

    mode = args.worker
    source = args.source
    size = source.stat().st_size
    budget = args.cache_mib * MIB
    if args.stage == "build":
        start = perf_counter_ns()
        if mode == "v2":
            build(source, args.target)
        else:
            create(source, args.target, block_size=V1[mode])
        return dict(create_ms=elapsed_ms(start), **memory())

    if args.stage != "scan":
        rounds = [offsets(size, args.stage, args.ops, i) for i in range(args.repeats + 1)]
    with ExitStack() as stack:
        store = None
        start = perf_counter_ns()
        if mode in ("v2", "v2_low") or mode in V1:
            obj = (Store(args.target, cache_bytes=budget) if mode in V1 else
                   Image(args.target, cache_bytes=budget, low_memory=mode=="v2_low"))
            store = stack.enter_context(obj)
            if store.size != size:
                raise ValueError(f"Wrong logical size for {mode}")
            read = store.read_at
        elif mode == "file":
            f = stack.enter_context(source.open("rb", buffering=0))

            def read(offset, length):
                f.seek(offset)
                return f.read(length)
        else:
            if mode == "mmap":
                f = stack.enter_context(source.open("rb"))
                data = stack.enter_context(mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ))
            else:
                data = source.read_bytes()

            def read(offset, length):
                return data[offset:offset + length]

        setup = elapsed_ms(start)
        if args.stage == "scan":
            digest = hashlib.sha256()
            start = perf_counter_ns()
            for offset in range(0, size, MIB):
                length = min(MIB, size - offset)
                block = read(offset, length)
                if len(block) != length:
                    raise ValueError(f"Short scan from {mode} at {offset}")
                digest.update(block)
            return dict(setup_ms=setup, scan_ms=elapsed_ms(start),
                        sha256=digest.hexdigest(), **memory())

        times, checksums = [], []
        for positions in rounds:
            crc = 0
            start = perf_counter_ns()
            for offset in positions:
                block = read(offset, READ)
                if len(block) != READ:
                    raise ValueError(f"Short read from {mode} at {offset}")
                crc = zlib.crc32(block, crc)
            times.append(elapsed_ms(start))
            checksums.append(f"{crc:08x}")
        if args.stage != "changing" and len(set(checksums)) != 1:
            raise ValueError(f"Repeated reads differ for {mode} on {args.stage}")
        result = dict(setup_ms=setup, first_ms=times[0], warm_ms=times[1:],
                      warm_median_ms=statistics.median(times[1:]),
                      crc32_by_pass=checksums, **memory())
        if store is not None:
            result.update(cache_bytes=budget, stats=store.stats())
        return result


def benchmark(args, directory):
    compressed = ["v2"]
    if not args.skip_v1:
        compressed.append("v1_64k")
        if not args.skip_v1_4k:
            compressed.append("v1_4k")
    paths = {mode: directory / mode / ("data.frx" if mode == "v2" else "data.fram")
             for mode in compressed}

    def run(mode, stage):
        cmd = [sys.executable, "-B", __file__, "--worker", mode, "--stage", stage,
               "--ops", str(args.ops), "--repeats", str(args.repeats),
               "--cache-mib", str(args.cache_mib)]
        if mode == "v2_low":
            cmd.extend(["--target", str(paths["v2"])])
        elif mode in paths:
            cmd.extend(["--target", str(paths[mode])])
        if args.skip_v1:
            cmd.append("--skip-v1")
        return json.loads(subprocess.check_output(cmd + ["--", str(args.source)]))

    builds = {}
    scans = {"file": run("file", "scan")}
    for mode, path in paths.items():
        path.parent.mkdir()
        row = run(mode, "build")
        row["store_bytes"] = sum(p.stat().st_size for p in path.parent.rglob("*") if p.is_file())
        builds[mode] = row
        scans[mode] = run(mode, "scan")
        if scans[mode]["sha256"] != scans["file"]["sha256"]:
            raise ValueError(f"Whole-file SHA-256 differs for {mode}")

    scans["v2_low"] = run("v2_low", "scan")
    if scans["v2_low"]["sha256"] != scans["file"]["sha256"]:
        raise ValueError("Whole-file SHA-256 differs in low-memory mode")
    trials = {}
    order = ["file", "ram", "mmap", *compressed, "v2_low"]
    rng = random.Random(SEED)
    for workload in WORKLOADS:
        rng.shuffle(order)
        rows = {mode: run(mode, workload) for mode in order}
        for mode, row in rows.items():
            if row["crc32_by_pass"] != rows["file"]["crc32_by_pass"]:
                raise ValueError(f"Read checksums differ: {mode}, {workload}")
        trials[workload] = rows

    return dict(input=args.source.name, input_bytes=args.source.stat().st_size,
                cache_mib=args.cache_mib, read_bytes=READ, ops=args.ops, repeats=args.repeats,
                seed=SEED, changing_seeds=[SEED + i for i in range(args.repeats + 1)],
                python=platform.python_version(), os=platform.platform(), zstd=zstd.zstd_version,
                methodology=[
                    "Fresh child per build, scan and method/workload. OS cache not flushed.",
                    "Aligned 4 KiB reads with replacement. Hot draws 95% from the first "
                    "8 MiB and the rest from all full pages. Uniform uses all full pages.",
                    "Hot and uniform repeat the first offsets. Changing uses a different "
                    "uniform seed per pass. All methods share identical offsets on each pass.",
                    "Read times include CRC32 over all bytes. Setup and 1 MiB SHA-256 scans "
                    "are separate. Builds exclude software imports.",
                    "Peak working set includes Python and mapped pages. Private commit is "
                    "sampled at the end of each workload. OS cache is not separately measured.",
                ], builds=builds, scans=scans, trials=trials,
                verified_sha256=True, verified_crc32=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--ops", type=int, default=12000)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--cache-mib", type=int, default=16)
    parser.add_argument("--skip-v1-4k", action="store_true")
    parser.add_argument("--skip-v1", action="store_true")
    parser.add_argument("--worker", choices=["ram", "file", "mmap", "v2", "v2_low", *V1],
                        help=argparse.SUPPRESS)
    parser.add_argument("--stage", choices=["build", "scan", *WORKLOADS], help=argparse.SUPPRESS)
    parser.add_argument("--target", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if not args.source.is_file() or args.source.stat().st_size < READ:
        parser.error("Source must be a file of at least 4096 bytes.")
    if min(args.ops, args.repeats, args.cache_mib) < 1:
        parser.error("Use positive values for ops, repeats and cache-mib.")
    if args.worker:
        result = measure(args)
    else:
        with tempfile.TemporaryDirectory(dir=Path.cwd(), prefix="fast-bench-") as tmp:
            result = benchmark(args, Path(tmp))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
