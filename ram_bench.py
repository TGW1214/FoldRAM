"""Compare 4 KiB reads across RAM, files, mmap and two FoldRAM cache budgets."""

import argparse
import ctypes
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
from ctypes.wintypes import DWORD, HANDLE
from pathlib import Path
from time import perf_counter_ns

MIB = 1024**2
READ = 4096
HOT_RANGE = 8 * MIB
SEED = 20261214
METHODS = ["ram", "file", "mmap", "uncached", "foldram"]


def memory():
    """Process values in bytes. Mapped pages may be shared with the OS file cache."""
    if sys.platform != "win32":
        return {"peak_working_set_bytes": None}

    class Counters(ctypes.Structure):
        _fields_ = [("cb", DWORD), ("faults", DWORD),
                    ("peak", ctypes.c_size_t), ("resident", ctypes.c_size_t),
                    ("quotas_and_pagefile", ctypes.c_size_t * 6),
                    ("private_usage", ctypes.c_size_t)]

    info = ctypes.WinDLL("psapi", use_last_error=True).GetProcessMemoryInfo
    info.argtypes = [HANDLE, ctypes.POINTER(Counters), DWORD]
    info.restype = ctypes.c_int
    c = Counters(ctypes.sizeof(Counters))
    if not info(HANDLE(-1), ctypes.byref(c), c.cb):
        raise ctypes.WinError(ctypes.get_last_error())
    return dict(peak_working_set_bytes=c.peak, working_set_bytes=c.resident,
                private_commit_bytes=c.private_usage)


def trace(size, workload, ops):
    rng = random.Random(SEED)
    pages = size // READ
    hot = round(ops * .95) if workload == "hot" else 0
    offsets = array("Q", (READ * rng.randrange(min(pages, HOT_RANGE // READ))
                          for _ in range(hot)))
    offsets.extend(READ * rng.randrange(pages) for _ in range(ops - hot))
    rng.shuffle(offsets)
    return offsets


def elapsed_ms(start):
    return (perf_counter_ns() - start) / 1e6


def measure(args):
    # Every process imports the same application code, outside the timed interval.
    from foldram import Store, create

    mode = args.worker
    size = args.input.stat().st_size
    budget = args.cache_mib * MIB if mode != "uncached" else 0
    if mode == "create":
        start = perf_counter_ns()
        create(args.input, args.store, block_size=args.block_kib * 1024)
        return dict(create_ms=elapsed_ms(start), **memory())

    scan = mode in ("scan_file", "scan_store")
    offsets = None if scan else trace(size, args.workload, args.ops)
    with ExitStack() as stack:
        store = None
        start = perf_counter_ns()
        if mode in ("foldram", "uncached", "scan_store"):
            store = stack.enter_context(Store(args.store, cache_bytes=budget))
            if store.size != size:
                raise ValueError("Stored size differs from source")
            read = store.read_at
        elif mode in ("file", "scan_file"):
            f = stack.enter_context(args.input.open("rb", buffering=0))

            def read(offset, length):
                f.seek(offset)
                return f.read(length)
        else:
            if mode == "mmap":
                f = stack.enter_context(args.input.open("rb"))
                buf = stack.enter_context(mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ))
            else:
                buf = args.input.read_bytes()

            def read(offset, length):
                return buf[offset:offset + length]

        setup = elapsed_ms(start)
        if scan:
            digest = hashlib.sha256()
            start = perf_counter_ns()
            for offset in range(0, size, MIB):
                digest.update(read(offset, min(MIB, size - offset)))
            return dict(setup_ms=setup, scan_ms=elapsed_ms(start),
                        sha256=digest.hexdigest(), **memory())

        times = []
        expected = None
        for _ in range(args.repeats + 1):
            crc = 0
            start = perf_counter_ns()
            for offset in offsets:
                block = read(offset, READ)
                if len(block) != READ:
                    raise ValueError(f"Short read from {mode} at byte {offset}")
                crc = zlib.crc32(block, crc)
            times.append(elapsed_ms(start))
            if expected is not None and crc != expected:
                raise ValueError(f"Repeated reads differ for {mode}")
            expected = crc

        result = dict(setup_ms=setup, first_ms=times[0], warm_ms=times[1:],
                      warm_median_ms=statistics.median(times[1:]),
                      crc32=f"{expected:08x}", **memory())
        if store is not None:
            result.update(cache_bytes=budget, stats=store.stats())
        return result


def benchmark(args, directory):
    target = directory / "data.foldram"

    def run(mode, workload="hot"):
        command = [sys.executable, "-B", __file__, "--worker", mode, "--store", str(target),
                   "--workload", workload, "--ops", str(args.ops), "--repeats", str(args.repeats),
                   "--cache-mib", str(args.cache_mib), "--block-kib", str(args.block_kib),
                   "--", str(args.input)]
        return json.loads(subprocess.check_output(command))

    built = run("create")
    stored = sum(f.stat().st_size for f in directory.rglob("*") if f.is_file())
    original, restored = run("scan_file"), run("scan_store")
    if original["sha256"] != restored["sha256"]:
        raise ValueError("Whole-file SHA-256 mismatch")

    # Reverse the seeded order for the other workload to vary which method runs first.
    order = METHODS.copy()
    random.Random(SEED).shuffle(order)
    trials = {}
    for workload in ("hot", "uniform"):
        trial = {mode: run(mode, workload) for mode in order}
        if len({row["crc32"] for row in trial.values()}) != 1:
            raise ValueError(f"Read checksums disagree on {workload}")
        trials[workload] = trial
        order.reverse()

    return dict(input=args.input.name, input_bytes=args.input.stat().st_size,
                store_bytes=stored, block_bytes=args.block_kib * 1024, cache_mib=args.cache_mib,
                read_bytes=READ, ops=args.ops, repeats=args.repeats, seed=SEED,
                python=platform.python_version(), os=platform.platform(), zstd=zstd.zstd_version,
                methodology=[
                    "Fresh process per method and workload. OS file cache not flushed.",
                    "Aligned 4 KiB reads with replacement. Hot draws 95% from the first "
                    "8 MiB and the rest from all full pages. Uniform draws from all full pages.",
                    "First and warm traces use the same offsets. Timings include CRC32 "
                    "over all returned bytes. Setup and full SHA-256 scans are separate.",
                    "Peak working set includes interpreter and mapped pages. Private commit "
                    "is sampled after the last trace. System file cache is not charged here.",
                ], build=built, scan_file=original, scan_store=restored, verified_sha256=True,
                verified_crc32=True, trials=trials)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--cache-mib", type=int, default=16)
    parser.add_argument("--block-kib", type=int, default=64, choices=[4,8,16,32,64,128,256,512,1024])
    parser.add_argument("--ops", type=int, default=12000)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--worker", choices=METHODS + ["create", "scan_file", "scan_store"],
                        help=argparse.SUPPRESS)
    parser.add_argument("--workload", choices=["hot", "uniform"], help=argparse.SUPPRESS)
    parser.add_argument("--store", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if not args.input.is_file() or args.input.stat().st_size < READ:
        parser.error("Input must be a file of at least 4096 bytes.")
    if min(args.ops, args.repeats, args.cache_mib) < 1:
        parser.error("Use positive integers for ops, repeats and cache-mib.")
    if args.worker:
        result = measure(args)
    else:
        with tempfile.TemporaryDirectory(dir=Path.cwd(), prefix="foldram-bench-") as tmp:
            result = benchmark(args, Path(tmp))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
