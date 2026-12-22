"""Compare fixed vs auto FRX dictionary budgets. Windows, Python 3.14+.

Each sample uses a new worker. The OS file cache is left intact. A worker
times complete deterministic request traces repeatedly to reduce Windows
CPU clock quantization. Fresh traces reopen the Image on every repetition.
Warmed traces use one untimed pass first. All result CRCs are checked against
the original before accepting timings. Fixture construction is never timed.
"""
import argparse
import ctypes as ct
import hashlib
import json
import os
from pathlib import Path
import platform
import random
import statistics
import subprocess
import sys
import sysconfig
import tempfile
import time
import zlib

import foldfast as frx

PAGE = frx.PAGE
MIB = 1 << 20
COUNT = 4096
SEED = 20261221
# source, KiB, trace, cache policy, low_memory, prefetch
CASES = {
    "loop8": ("log", 64, "loop8", "lru", False, False),
    "loop24": ("log", 128, "loop24", "lru", False, False),
    "scan64": ("log", 64, "scan64", "lru", False, False),
    "switch": ("log", 64, "switch", "lru", False, False),
    "edge17": ("log", 64, "edge17", "lru", False, False),
    "short_budget": ("log", 63, "loop8", "lru", False, False),
    "python256": ("stdlib", 256, "random", "lru", False, False),
    "python512": ("stdlib", 512, "random", "lru", False, False),
    "python768": ("stdlib", 768, "random", "lru", False, False),
    "python_default": ("stdlib", 16384, "random", "lru", False, False),
    "python_local": ("stdlib", 512, "local", "lru", False, False),
    "python_low": ("stdlib", 256, "random", "lru", True, False),
    "python_adaptive": ("stdlib", 256, "random", "adaptive", False, False),
    "python_unaligned": ("stdlib", 384, "cross", "lru", False, False),
    "python_mixed": ("stdlib", 256, "mixed", "lru", False, False),
    "python_ahead": ("stdlib", 1024, "random", "lru", False, True),
    "noise": ("random", 256, "random", "lru", False, False),
    "table": ("terrain", 256, "random", "lru", False, False),
}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def source(name):
    if name == "log":
        return b"".join(
            f"2026-12-20T14:00:{i%60:02d} INFO worker={i%13:02d} action=sync_block key=alpha_beta_gamma_{i%19:02d} val={i}\n".encode()
            for i in range(6000))
    if name == "terrain":
        return Path(__file__).with_name("terrain.frq").read_bytes()
    if name == "random":
        return random.Random(SEED).randbytes(4 * MIB)
    base = Path(sysconfig.get_path("stdlib")).resolve()
    paths = []
    for top in base.iterdir():
        if top.stem not in sys.stdlib_module_names or top.is_symlink() or top.is_junction():
            continue
        for path in top.rglob("*.py") if top.is_dir() else (top,):
            if (path.suffix == ".py" and path.is_file() and
                    path.resolve().is_relative_to(base) and not path.is_symlink()):
                paths.append(path.relative_to(base).as_posix())
    return b"".join((base / path).read_bytes() for path in sorted(paths))


def trace(kind, size):
    rng = random.Random(SEED)
    pages = size // PAGE
    result = []
    for i in range(COUNT):
        if kind == "cross":
            result.append((rng.randrange(pages - 3) * PAGE + 4071, 4221))
            continue
        if kind == "random":
            page = rng.randrange(pages)
        elif kind == "local":
            page = rng.randrange(128)
        elif kind == "mixed":
            page = rng.randrange(pages) if i % 5 == 0 else rng.randrange(24)
        elif kind == "switch":
            page = (32 + i % 64) if (i // 512) % 2 else i % 8
        else:
            page = i % {"loop8": 8, "loop24": 24, "scan64": 64, "edge17": 17}[kind]
        result.append((page * PAGE, PAGE))
    return result


def replay(read, requests):
    crc = 0
    for offset, length in requests:
        crc = zlib.crc32(read(offset, length), crc)
    return crc


class Memory(ct.Structure):
    _fields_ = [("size", ct.c_uint32), ("faults", ct.c_uint32),
                ("peak", ct.c_size_t), ("current", ct.c_size_t),
                ("quota", ct.c_size_t * 6), ("private", ct.c_size_t)]


def sampler():
    kernel = ct.WinDLL("kernel32", use_last_error=True)
    kernel.GetCurrentProcess.restype = ct.c_void_p
    handle = kernel.GetCurrentProcess()
    query = kernel.K32GetProcessMemoryInfo
    query.argtypes = [ct.c_void_p, ct.POINTER(Memory), ct.c_uint32]
    query.restype = ct.c_int

    def sample():
        m = Memory()
        m.size = ct.sizeof(m)
        if not query(handle, ct.byref(m), m.size):
            raise ct.WinError(ct.get_last_error())
        return dict(peak=m.peak, current=m.current, private=m.private)
    return sample


def summary(image):
    st = image.stats()
    a = st["allocation"]
    reserved = st["prefetch"]["reserved_bytes"]
    if not (st["hot_bytes"] <= a["page_slots"] * PAGE
            and st["warm_bytes"] <= a["dictionary_slots"] * frx.DICTIONARY
            and a["page_slots"] * PAGE + a["dictionary_slots"] * frx.DICTIONARY
            + reserved <= st["cache_bytes"]):
        raise ValueError("Cache payload budget exceeded")
    return dict(hits=st["hot_hits"], misses=st["disk_reads"], dicts=st["dictionaries_loaded"],
                pages_bytes=st["hot_bytes"], dict_bytes=st["warm_bytes"], prefetch_bytes=reserved,
                allocation=a)


def worker(folder, name, split, warm, seconds):
    cfg = json.loads((folder / "inputs.json").read_text(encoding="utf8"))
    dataset, kib, kind, policy, low, ahead = CASES[name]
    req = trace(kind, cfg["datasets"][dataset]["size"])
    crc = cfg["crc32"][name]
    mem = sampler()
    path = folder / (dataset + ".frx")
    if split == "auto":
        import foldsplit  # exclude the one-time module import from read latency
    options = dict(cache_bytes=kib * 1024, cache_split=split, cache_policy=policy,
                   low_memory=low, prefetch=ahead)
    before = mem()
    image = None
    if warm:
        image = frx.Image(path, **options)
        if replay(image.read_at, req) != crc:
            raise ValueError("Warm-up data mismatch")
        baseline = summary(image)
    n = wall = cpu = 0
    try:
        while wall < seconds * 1e9 or n < 1:
            start_cpu = time.process_time_ns()
            start = time.perf_counter_ns()
            if not warm:
                image = frx.Image(path, **options)
            result = replay(image.read_at, req)
            wall += time.perf_counter_ns() - start
            cpu += time.process_time_ns() - start_cpu
            if result != crc:
                raise ValueError("Timed read data mismatch")
            n += 1
            if n == 1:
                first = mem()
            if not warm:
                state = summary(image)
                final = mem()
                image.close()
        if warm:
            state = summary(image)
            final = mem()
            for field in ("hits", "misses", "dicts"):
                state[field] -= baseline[field]
    finally:
        if image is not None:
            image.close()
    if state["hits"] + state["misses"] != (n if warm else 1) * COUNT * (3 if kind == "cross" else 1):
        raise ValueError("Page counters did not account for all requests")
    return dict(split=split, warm=warm, repetitions=n, crc32=crc,
                wall_ns=wall, cpu_ns=cpu, ms=wall / n / 1e6, cpu_ms=cpu / n / 1e6,
                core_pct=100 * cpu / wall, host_pct=100 * cpu / wall / os.cpu_count(),
                dictionary_loads=state["dicts"] / (n if warm else 1),
                start=before, first=first, end=final, peak_mib=first["peak"] / MIB,
                run_peak_mib=final["peak"] / MIB,
                private_mib=final["private"] / MIB,
                rise_mib=(first["peak"] - before["peak"]) / MIB,
                stats=state)


def generate(folder, cases):
    inputs = dict(datasets={}, crc32={})
    for dataset in sorted({CASES[key][0] for key in cases}):
        data = source(dataset)
        src = folder / (dataset + ".bin")
        dst = folder / (dataset + ".frx")
        src.write_bytes(data)
        frx.build(src, dst, workers=1)
        digest = sha(data)
        for split in ("fixed", "auto"):
            with frx.Image(dst, cache_split=split, cache_bytes=256*1024) as image:
                if image.verify() != digest:
                    raise ValueError("Full reconstruction failed")
                layout = image.layout()
                for key in cases:
                    if CASES[key][0] != dataset:
                        continue
                    seq = trace(CASES[key][2], len(data))
                    inputs["crc32"][key] = replay(lambda o, n: data[o:o+n], seq)
                    for o, n in set(seq):
                        if image.read_at(o, n) != data[o:o+n]:
                            raise ValueError("Byte comparison failed")
        inputs["datasets"][dataset] = dict(size=len(data), sha256=digest, verified=["fixed", "auto"],
                                            frx_sha256=sha(dst.read_bytes()), layout=layout)
    (folder / "inputs.json").write_text(json.dumps(inputs), encoding="utf8")
    return inputs


def summarize(pairs):
    report = {}
    for split in ("fixed", "auto"):
        rows = [pair[split] for pair in pairs]
        values = {key: statistics.median(row[key] for row in rows)
                  for key in ("ms", "cpu_ms", "core_pct", "host_pct", "peak_mib", "rise_mib",
                              "private_mib", "run_peak_mib", "dictionary_loads")}
        values["hit_rate"] = statistics.median(
            s["hits"]/(s["hits"] + s["misses"]) for s in (r["stats"] for r in rows))
        report[split] = values
    report["speedup"] = report["fixed"]["ms"] / report["auto"]["ms"]
    ratios = [p["fixed"]["ms"]/p["auto"]["ms"] for p in pairs]
    report["pair_range"] = [min(ratios), max(ratios)]
    report["wins"] = sum(r > 1 for r in ratios)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", nargs=4, help=argparse.SUPPRESS)
    parser.add_argument("--case", nargs="+", choices=CASES, default=list(CASES))
    parser.add_argument("--seconds", type=float, default=0.60)
    parser.add_argument("--pairs", type=int, default=6)
    parser.add_argument("--warm", action="store_true")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if os.name != "nt" or args.pairs < 1 or not 0 < args.seconds <= 60:
        parser.error("Windows required, with positive pairs and seconds (max 60)")
    if args.worker:
        folder, key, split, warm = args.worker
        print(json.dumps(worker(Path(folder), key, split, bool(int(warm)), args.seconds)))
        return
    if not args.out or args.out.exists():
        parser.error("Provide a new output path via --out")
    files = [Path(__file__).with_name(name) for name in ("foldfast.py", "foldsplit.py", "bench_split.py")]

    def hashes():
        return {p.name: sha(p.read_bytes()) for p in files}

    config = dict(python=platform.python_version(), platform=platform.platform(), processors=os.cpu_count(),
                  native_pages=bool(frx.pages_codec), native_rows=bool(frx.native), seed=SEED, reads=COUNT,
                  seconds=args.seconds, pairs=args.pairs, warm=args.warm, hashes=hashes())
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        report = dict(config=config, inputs=generate(folder, args.case), cases={})
        for key in args.case:
            results = []
            for i in range(args.pairs):
                pair = {}
                for split in (("fixed", "auto") if not i % 2 else ("auto", "fixed")):
                    cmd = [sys.executable, "-B", "-X", "utf8", str(Path(__file__).resolve()),
                           "--seconds", str(args.seconds), "--worker", str(folder), key, split, str(int(args.warm))]
                    pair[split] = json.loads(subprocess.check_output(cmd))
                results.append(pair)
            metrics = summarize(results)
            report["cases"][key] = dict(options=CASES[key], pairs=results, summary=metrics)
            print(key, round(metrics["speedup"], 3), metrics["wins"], flush=True)
        if hashes() != config["hashes"]:
            raise RuntimeError("Code changed during measurement")
        with args.out.open("x", encoding="utf8") as out:
            json.dump(report, out, indent=2, allow_nan=False)
            out.write("\n")


if __name__ == "__main__":
    main()
