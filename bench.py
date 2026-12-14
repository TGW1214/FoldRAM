"""Python 3.14: python bench.py INPUT ASCII_PATTERN"""

import argparse
import ctypes
import hashlib
import json
import platform
import random
import statistics
import subprocess
import sys
import tempfile
from compression import zstd
from contextlib import nullcontext
from ctypes.wintypes import DWORD, HANDLE
from functools import partial
from pathlib import Path
from time import perf_counter_ns


def peak_working_set():
    """Peak resident bytes of this process, including Python and imported code."""
    if sys.platform != "win32":
        return None

    class Counters(ctypes.Structure):
        _fields_ = [("cb", DWORD), ("faults", DWORD),
                    ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("remaining", ctypes.c_size_t * 7)]

    get_info = ctypes.WinDLL("psapi", use_last_error=True).GetProcessMemoryInfo
    get_info.argtypes = [HANDLE, ctypes.POINTER(Counters), DWORD]
    get_info.restype = ctypes.c_int
    counters = Counters(ctypes.sizeof(Counters))
    # -1 is the Windows pseudo-handle for the calling process.
    if not get_info(HANDLE(-1), ctypes.byref(counters), counters.cb):
        raise ctypes.WinError(ctypes.get_last_error())
    return counters.PeakWorkingSetSize


def count_overlaps(data, pattern):
    total = 0
    pos = data.find(pattern)
    while pos >= 0:
        total += 1
        pos = data.find(pattern, pos + 1)
    return total


def select_counter(pattern):
    # Even a one-byte common prefix and suffix allows overlapping occurrences.
    if len(pattern) > 513 or any(pattern.startswith(pattern[k:]) for k in range(1, len(pattern))):
        return count_overlaps
    return bytes.count


def stream_count(stream, pattern, counter):
    stream.seek(0)
    total = 0
    keep = len(pattern) - 1
    tail = b""
    while chunk := stream.read(1 << 20):
        # The tail alone is too short to contain an already counted match.
        chunk = tail + chunk
        total += counter(chunk, pattern)
        tail = chunk[-keep:] if keep else b""
    return total


def measure(kind, path, pattern):
    from fold import Archive  # All workers load exactly the same modules.

    counter = select_counter(pattern)
    method = "bytes.count" if counter is bytes.count else "bytes.find"
    start = perf_counter_ns()
    if kind == "fold":
        context = Archive(path)
    elif kind == "zstd19":
        context = zstd.open(path, "rb")
    elif kind == "stream":
        context = path.open("rb")
    else:
        context = nullcontext(path.read_bytes())
    with context as data:
        if kind == "fold":
            count = partial(data.count, pattern)
            method = "Archive.count"
        elif kind in ("stream", "zstd19"):
            count = partial(stream_count, data, pattern, counter)
            method = ("ZstdFile " if kind == "zstd19" else "") + "1 MiB reads + " + method
        else:
            count = partial(counter, data, pattern)
        expected = count()
        first = perf_counter_ns() - start
        times = []
        for _ in range(7):
            start = perf_counter_ns()
            actual = count()
            times.append((perf_counter_ns() - start) / 1e6)
            if actual != expected:
                raise ValueError("Inconsistent count within worker")
        return dict(method=method, matches=expected, load_and_first_ms=first / 1e6,
                    warm_median_ms=statistics.median(times), warm_ms=times,
                    peak_working_set_bytes=peak_working_set())


def run_worker(kind, path, pattern):
    cmd = [sys.executable, __file__, "--worker", kind, "--", str(path), pattern]
    return json.loads(subprocess.check_output(cmd))


def benchmark(source, target, pattern):
    from fold import Archive, pack

    size = source.stat().st_size
    with source.open("rb") as f:
        original = hashlib.file_digest(f, "sha256").hexdigest()
    start = perf_counter_ns()
    pack(source, target)
    pack_ms = (perf_counter_ns() - start) / 1e6
    digest = hashlib.sha256()
    rng = random.Random(42)
    length = min(4096, size)
    with Archive(target) as archive, source.open("rb") as f:
        stats = archive.stats()
        for block in archive.chunks():
            digest.update(block)
        if digest.hexdigest() != original:
            raise ValueError("SHA-256 mismatch after reconstruction")
        for _ in range(100):
            offset = rng.randrange(size - length + 1)
            f.seek(offset)
            if archive.read(offset, length) != f.read(length):
                raise ValueError(f"Range mismatch at byte {offset}")

    raw = run_worker("raw", source, pattern)
    stream = run_worker("stream", source, pattern)
    fold = run_worker("fold", target, pattern)
    data = source.read_bytes()
    zpath = target.with_suffix(".zst")
    compressed = {3: len(zstd.compress(data, level=3))}
    compressed[19] = zpath.write_bytes(zstd.compress(data, level=19))
    zstream = run_worker("zstd19", zpath, pattern)
    if not raw["matches"] == stream["matches"] == fold["matches"] == zstream["matches"]:
        raise ValueError("Occurrence counts differ")
    return dict(
        python=platform.python_version(), os=platform.platform(), zstd=zstd.zstd_version,
        input=source.name, input_bytes=size, sha256=original, verified_sha256=True,
        ranges_checked=100, range_bytes=length, random_seed=42,
        fold_bytes=target.stat().st_size, fold_pack_ms=pack_ms, fold_stats=stats,
        whole_file_zstd_bytes=compressed, pattern=pattern, overlapping=True,
        method="Separate processes. First query includes open/load, excludes imports. "
               "Seven repeats on the same object. OS cache not flushed. "
               "Windows peak working set includes interpreter, excludes packing.",
        raw=raw, stream=stream, zstd19=zstream, fold=fold,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("pattern")
    parser.add_argument("--worker", choices=("raw", "stream", "zstd19", "fold"), help=argparse.SUPPRESS)
    args = parser.parse_args()
    if not args.pattern or not args.pattern.isascii():
        parser.error("Specify a nonempty ASCII pattern.")
    if args.worker:
        result = measure(args.worker, args.input, args.pattern.encode("ascii"))
    else:
        with tempfile.TemporaryDirectory() as folder:
            result = benchmark(args.input, Path(folder) / "data.fold", args.pattern)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
