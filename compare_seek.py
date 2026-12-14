"""Compare random access to identical bytes in raw, FRX and Zstandard files.

Requires Python 3.14 and pyzstd. Pass --native for the optional reference
seekable reader in native_seek.py. Each measurement gets a fresh process.
"""
import argparse
import hashlib
import json
import mmap
import os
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
from functools import lru_cache
from pathlib import Path
from time import perf_counter_ns

import pyzstd

import foldfast
from ram_bench import HOT_RANGE, MIB, READ, SEED, elapsed_ms, memory

FRAMES = {"seek_4k": 4096, "seek_64k": 65536}
BUILD = ("zstd", *FRAMES, "frx")
RAW = ("file", "mmap")
READERS = (*RAW, *BUILD, "frx_zero", "frx_low")
REFERENCE = ("native_seek_4k", "native_seek_64k", "native_cached_seek_4k", "native_cached_seek_64k")
BUDGET = 16 * MIB
PROBE_SEED = SEED + 1000000


def storage(mode):
    if mode.startswith("frx"):
        return "frx"
    if mode in REFERENCE:
        return "seek_" + mode.rsplit("_", 1)[-1]
    return "raw" if mode in RAW else mode


def create(source, target, mode):
    start = perf_counter_ns()
    if mode == "frx":
        foldfast.build(source, target)
    else:
        with source.open("rb") as src, target.open("xb") as dest:
            writer = (zstd.ZstdFile(dest, "wb", level=3) if mode == "zstd"
                      else pyzstd.SeekableZstdFile(dest, "wb", level_or_option=3,
                                                  max_frame_content_size=FRAMES[mode]))
            with writer:
                while data := src.read(MIB):
                    writer.write(data)
            dest.flush()
            os.fsync(dest.fileno())
    result = dict(create_ms=elapsed_ms(start), stored_bytes=target.stat().st_size, **memory())
    if mode in FRAMES:
        # Validate independently of whether a reference reader is installed.
        with pyzstd.SeekableZstdFile(target, "rb") as reader:
            count, cbytes, dbytes = reader.seek_table_info
            frame = FRAMES[mode]
            if dbytes != source.stat().st_size or count != (dbytes + frame - 1) // frame:
                raise ValueError(f"Invalid seek table for {mode}")
            result.update(frame_bytes=frame, frames=count, table_bytes=result["stored_bytes"]-cbytes)
    return result


def trace(size, workload, ops, seed):
    rng = random.Random(seed)
    pages = size // READ
    hot = round(ops * .95) if workload == "hot" else 0
    prefix = min(pages, HOT_RANGE // READ)
    positions = array("Q", (READ*rng.randrange(prefix) for _ in range(hot)))
    positions.extend(READ*rng.randrange(pages) for _ in range(ops - hot))
    rng.shuffle(positions)
    return positions


def preload(stream, size):
    # Bound the live uncompressed allocation to one destination plus I/O buffers.
    data = memoryview(bytearray(size))
    pos = 0
    while pos < size:
        n = stream.readinto(data[pos:pos+MIB])
        if not n:
            raise ValueError("Short Zstd stream")
        pos += n
    if stream.read(1):
        raise ValueError("Excess Zstd output")
    return data


def measure(args):
    mode, stage = args.worker, args.stage
    size = args.source.stat().st_size
    target = args.source if mode in RAW else args.directory / storage(mode)
    if stage == "build":
        return create(args.source, target, mode)
    if mode in REFERENCE:
        from native_seek import Reader, _load
        _load()  # Import the optional extension outside the timed open.

    probe = READ * random.Random(PROBE_SEED).randrange(size // READ)
    if stage in ("uniform", "hot"):
        positions = [trace(size, stage, args.ops, SEED+i) for i in range(args.repeats+1)]
    with ExitStack() as stack:
        meta = {}
        start = perf_counter_ns()
        if mode.startswith("frx"):
            budget = 0 if mode == "frx_zero" else BUDGET
            reader = stack.enter_context(foldfast.Image(
                target, cache_bytes=budget, low_memory=mode == "frx_low"))
            if reader.size != size:
                raise ValueError("Wrong FRX logical size")
            read = reader.read_at
        elif mode in REFERENCE:
            reader = stack.enter_context(Reader(target))
            if reader.size != size:
                raise ValueError("Wrong seekable logical size")
            read = reader.read_at
            if mode.startswith("native_cached_") and stage in ("uniform", "hot"):
                read = lru_cache(maxsize=BUDGET // READ)(read)
                meta.update(output_cache_bytes=BUDGET)
        elif mode == "mmap":
            src = stack.enter_context(target.open("rb"))
            mapped = stack.enter_context(mmap.mmap(src.fileno(), 0, access=mmap.ACCESS_READ))

            def read(pos, length):
                return mapped[pos:pos+length]
        else:
            if mode == "file":
                stream = stack.enter_context(target.open("rb", buffering=0))
            elif mode == "zstd":
                stream = stack.enter_context(zstd.ZstdFile(target, "rb"))
            else:
                stream = stack.enter_context(pyzstd.SeekableZstdFile(target, "rb"))

            if stage == "scan":
                def read(pos, length):
                    return stream.read(length)
            elif mode == "zstd" and stage != "probe":
                # No random seek primitive in a single standard frame.
                data = preload(stream, size)

                def read(pos, length):
                    return data[pos:pos+length].tobytes()
            else:
                def read(pos, length):
                    stream.seek(pos)
                    return stream.read(length)

        setup = elapsed_ms(start)
        if stage == "scan":
            sha = hashlib.sha256()
            t = perf_counter_ns()
            for pos in range(0, size, MIB):
                length = min(MIB, size-pos)
                block = read(pos, length)
                if len(block) != length:
                    raise ValueError(f"Short sequential read for {mode}")
                sha.update(block)
            if mode in FRAMES or mode == "zstd":
                if stream.read(1):
                    raise ValueError(f"Unexpected trailing data for {mode}")
            return dict(setup_ms=setup, scan_ms=elapsed_ms(t), sha256=sha.hexdigest(), **memory())

        t = perf_counter_ns()
        sample = read(probe, READ)
        latency = elapsed_ms(t)
        if len(sample) != READ:
            raise ValueError(f"Short probe for {mode}")
        meta.update(setup_ms=setup, first_read_ms=latency,
                    open_plus_first_ms=setup + latency, probe_sha256=hashlib.sha256(sample).hexdigest())
        if stage == "probe":
            return dict(**meta, **memory())

        times, checks = [], []
        for offsets in positions:
            crc = 0
            t = perf_counter_ns()
            for pos in offsets:
                block = read(pos, READ)
                if len(block) != READ:
                    raise ValueError(f"Short random read for {mode}")
                crc = zlib.crc32(block, crc)
            times.append(elapsed_ms(t))
            checks.append(f"{crc:08x}")
        if mode.startswith("frx"):
            meta.update(stats=reader.stats())
        if mode.startswith("native_cached_"):
            meta.update(cache_info=read.cache_info()._asdict())
            read.cache_clear()
        return dict(**meta, first_pass_ms=times[0], warm_ms=times[1:],
                    warm_median_ms=statistics.median(times[1:]), crc32_by_pass=checks, **memory())


def benchmark(args, tmp):
    def run(mode, stage):
        cmd = [sys.executable, "-B", __file__, "--worker", mode, "--stage", stage,
               "--directory", str(tmp), "--ops", str(args.ops), "--repeats", str(args.repeats),
               "--", str(args.source)]
        return json.loads(subprocess.check_output(cmd))

    if args.native:
        from native_seek import LIBRARY
        if not LIBRARY.is_file():
            raise FileNotFoundError(LIBRARY)
    size = args.source.stat().st_size
    builds = {"raw": dict(stored_bytes=size)}
    for mode in BUILD:
        builds[mode] = run(mode, "build")
    methods = list(READERS) + (list(REFERENCE) if args.native else [])
    rng = random.Random(SEED)
    results = {}
    for stage in ("scan", "uniform", "hot"):
        rng.shuffle(methods)
        rows = {m: run(m, stage) for m in methods}
        keys = ("sha256",) if stage == "scan" else ("probe_sha256", "crc32_by_pass")
        for mode, row in rows.items():
            for k in keys:
                if row[k] != rows["file"][k]:
                    raise ValueError(f"Checksum mismatch for {mode}/{stage} on {k}")
        results[stage] = rows

    streamed = run("zstd", "probe")
    if streamed["probe_sha256"] != results["uniform"]["file"]["probe_sha256"]:
        raise ValueError("Streamed Zstandard first read mismatch")
    return dict(input=args.source.name, input_bytes=size, ops=args.ops, repeats=args.repeats,
                read_bytes=READ, frame_bytes=FRAMES, frx_cache_bytes=BUDGET,
                seeds=[SEED+i for i in range(args.repeats+1)],
                probe_offset=READ * random.Random(PROBE_SEED).randrange(size // READ),
                storage={mode: storage(mode) for mode in methods},
                os=platform.platform(), python=platform.python_version(),
                zstd=zstd.zstd_version, pyzstd=pyzstd.__version__,
                native_seek=bool(args.native), native_rows=bool(foldfast.native),
                builds=builds, zstd_stream_probe=streamed, **results,
                verified_sha256=True, verified_crc32=True,
                methodology=[
                    "One child per build and per method/workload, shuffled method order. "
                    "No flushing of OS caches. Interpreter startup/imports are outside timings.",
                    "Identical source bytes. Level 3 for Zstandard and both seekable sizes. "
                    "pyzstd.SeekableZstdFile wrote each seekable file, including the seek table. "
                    "Optional native_seek modes use the same files with the reference reader. "
                    "native_cached adds an LRU of aligned 4 KiB outputs (16 MiB payload) only for random reads. "
                    "Creation includes flush and fsync. FRX uses its normal adaptive builder.",
                    "Sequential scan streams the full file in 1 MiB chunks with SHA-256. "
                    "The standard Zstd scan streams without retaining the full output. "
                    "Its standalone probe seeks once by decoding the prefix.",
                    "Random tests pay setup separately. Standard Zstd decompresses once to a "
                    "RAM buffer in setup. file uses unbuffered seeks, mmap maps raw bytes, "
                    "seek_4k/64k use pyzstd defaults, native_seek_4k/64k map the compressed file. "
                    "FRX maps all bytes (frx, frx_zero) or only the index (frx_low). "
                    "FRX decoded cache 16 MiB except frx_zero, which disables it.",
                    "Each random worker first reads the same 4 KiB probe, then one initial "
                    "pass and the timed passes. Every pass uses fresh aligned offsets with "
                    "replacement shared across methods. Hot selects 95% from the first 8 MiB "
                    "and 5% from the full page range. Uniform selects all full pages. "
                    "Times include CRC32 on every byte, including all reads on cache hits.",
                    "Peak working set includes Python and resident mapped pages. Private "
                    "commit is sampled at the end. OS file cache is not separately counted."
                ])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--ops", type=int, default=12000)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--native", action="store_true", help="Include the optional native seekable reader")
    p.add_argument("--worker", choices=(*READERS, *REFERENCE), help=argparse.SUPPRESS)
    p.add_argument("--stage", choices=("scan", "build", "hot", "uniform", "probe"), help=argparse.SUPPRESS)
    p.add_argument("--directory", type=Path, help=argparse.SUPPRESS)
    args = p.parse_args()
    if not args.source.is_file() or args.source.stat().st_size < READ:
        p.error("Source must contain at least one full 4 KiB page")
    if args.ops <= 0 or args.repeats <= 0:
        p.error("Use positive --ops and --repeats")
    if args.worker:
        result = measure(args)
    else:
        with tempfile.TemporaryDirectory(dir=Path.cwd(), prefix="fast-bench-") as directory:
            result = benchmark(args, Path(directory))
    if args.out is not None:
        with args.out.open("x", encoding="utf-8") as out:
            json.dump(result, out, indent=2)
            out.write("\n")
    else:
        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
