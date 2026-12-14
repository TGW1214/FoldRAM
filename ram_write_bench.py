"""Benchmark 4096 small overwrites on disposable copies. Usage: python ram_write_bench.py INPUT"""

import argparse
import hashlib
import json
import multiprocessing
import os
import random
import shutil
import tempfile
import zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter_ns

from ram_bench import HOT_RANGE, MIB, READ, SEED, elapsed_ms, memory, trace

OPS = 4096
WIDTH = 64
CACHE = 16 * MIB


def measure(path, size, mode):
    from foldram import Store

    rng = random.Random(SEED + 1)
    updates = [(page, rng.randrange(READ - WIDTH + 1), rng.randbytes(WIDTH))
               for page in trace(size, "hot", OPS)]
    regular = mode == "file"
    budget = CACHE if mode == "foldram" else 0
    start = perf_counter_ns()
    stream = (path.open("r+b", buffering=0) if regular
              else Store(path, writable=True, cache_bytes=budget))
    with stream as f:
        setup_ms = elapsed_ms(start)
        crc = 0
        start = perf_counter_ns()
        for page, shift, data in updates:
            if regular:
                f.seek(page + shift)
                if f.write(data) != WIDTH:
                    raise OSError("Short write")
                f.seek(page)
                block = f.read(READ)
            else:
                f.write_at(page + shift, data)
                block = f.read_at(page, READ)
            if len(block) != READ or block[shift:shift + WIDTH] != data:
                raise ValueError(f"Read after write failed at byte {page + shift}")
            crc = zlib.crc32(block, crc)

        boundary = perf_counter_ns()
        f.flush()
        if regular:
            os.fsync(f.fileno())
        end = perf_counter_ns()
        report = dict(setup_ms=setup_ms, trace_ms=(boundary - start) / 1e6,
                      flush_ms=(end - boundary) / 1e6, total_ms=(end - start) / 1e6,
                      crc32=f"{crc:08x}", **memory())
        if not regular:
            report.update(cache_bytes=budget, stats=f.stats())

    # Verify persisted data after closing. This cannot affect the measured peak or times.
    start = perf_counter_ns()
    if regular:
        with path.open("rb") as f:
            digest = hashlib.file_digest(f, "sha256").hexdigest()
    else:
        with Store(path, cache_bytes=0) as f:
            if f.size != size:
                raise ValueError("Unexpected change in logical size")
            digest = f.verify()
    report.update(reopened_sha256=digest, verify_ms=elapsed_ms(start))
    return report


def footprint(folder):
    return sum(p.stat().st_size for p in folder.rglob("*") if p.is_file())


def benchmark(source):
    from foldram import create

    size = source.stat().st_size
    trials = {}
    for mode in ("file", "uncached", "foldram"):
        # The original path is never passed to the writer process.
        with tempfile.TemporaryDirectory(dir=Path.cwd(), prefix="foldram-writes-") as tmp:
            folder = Path(tmp)
            path = folder / ("copy.bin" if mode == "file" else "copy.fram")
            if mode == "file":
                shutil.copyfile(source, path)
                # Keep preparation writes out of the timed fsync.
                with path.open("r+b") as f:
                    os.fsync(f.fileno())
            else:
                create(source, path, block_size=65536)
            before = footprint(folder)
            with ProcessPoolExecutor(max_workers=1, mp_context=multiprocessing.get_context("spawn")) as pool:
                row = pool.submit(measure, path, size, mode).result()
            row.update(before_bytes=before, after_bytes=footprint(folder))
            trials[mode] = row

    for field in ("crc32", "reopened_sha256"):
        if len({t[field] for t in trials.values()}) != 1:
            raise ValueError(f"Write results differ for {field}")
    return dict(input=source.name, input_bytes=size, seed=SEED, payload_seed=SEED + 1,
                ops=OPS, write_bytes=WIDTH, readback_bytes=READ, hot_range_bytes=HOT_RANGE,
                hot_draws=round(OPS * .95), block_bytes=65536, verified_crc32=True,
                verified_reopened_sha256=True, trials=trials,
                methodology=[
                    "Fresh process per method. Each writes to its own temporary copy or store.",
                    "95% of page draws use the first 8 MiB, others use all full pages. "
                    "Each overwrite stays inside its 4 KiB page, read back immediately.",
                    "total_ms includes readback, CRC32 and one final flush (fsync for file). "
                    "Copying, creation, opening, closing and reopened verification are excluded.",
                    "Memory sampled after flush and before statistics, close and verification. "
                    "Sizes include all files present in the trial folder before open and after close.",
                ])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    args = parser.parse_args()
    if not args.input.is_file() or args.input.stat().st_size < READ:
        parser.error("Input must be a file of at least 4096 bytes.")
    print(json.dumps(benchmark(args.input), indent=2))
