"""Benchmark exact aggregates on a synthetic integer table.

Use --zig PATH_TO_ZIG for the optimized Windows x64 C reference scan.
Without this option, the raw and Zstandard baselines use a Python loop.
"""
import argparse
import ctypes
import gzip
import hashlib
import json
import platform
import random
import sqlite3
import statistics
import struct
import subprocess
import sys
import tempfile
import zipfile
from array import array
from compression import zstd
from contextlib import ExitStack, closing
from pathlib import Path
from time import perf_counter_ns

from ram_bench import SEED, elapsed_ms, memory

ROW = struct.Struct("<iii")
FIELDS = ("store", "units", "price")
TERRAIN = ("aspect", "slope", "elevation")
UCI_SHA256 = "614360d0257557dd1792834a85a1cdebfadc3c4f30b011d56afee7ffb5b15771"
FILES = {"raw": "sales.bin", "compact": "columns.i16", "zstd": "sales.zst", "frq": "sales.frq",
         "sqlite": "sales.db"}
CASES = ("broad", "selective", "weighted")
FLAGS = ["-O3", "-shared", "-target", "x86_64-windows-gnu", "-mcpu=native"]


def generate(path, size):
    rng = random.Random(SEED)
    with path.open("xb") as f:
        for _ in range(size):
            bits = rng.getrandbits(22)
            # Negative quantities model returned items. Prices are in cents.
            f.write(ROW.pack(bits & 63, ((bits >> 6) & 15) - 2, (bits >> 10) + 99))


def terrain(path, archive):
    """J. Blackard, Covertype (UCI, 1998), CC BY 4.0. Project and reorder three fields."""
    with zipfile.ZipFile(archive) as z:
        with z.open("covtype.data.gz") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != UCI_SHA256:
                raise ValueError("Expected the original UCI covtype.data.gz")
        with z.open("covtype.data.gz") as stream, gzip.GzipFile(fileobj=stream) as src, path.open("xb") as f:
            for line in src:
                elevation, aspect, slope, _ = line.split(b",", 3)
                f.write(ROW.pack(int(aspect), int(slope), int(elevation)))
    if path.stat().st_size != 581012 * ROW.size:
        raise ValueError("Unexpected UCI record count")


def build(directory, kind, size, covertype):
    from foldquery import build_rows
    path = directory / FILES[kind]
    start = perf_counter_ns()
    if kind == "raw":
        if covertype:
            terrain(path, covertype)
        else:
            generate(path, size)
    else:
        raw = (directory / FILES["raw"]).read_bytes()
        if kind == "frq":
            build_rows(path, TERRAIN if covertype else FIELDS, ROW.iter_unpack(raw))
        elif kind == "compact":
            values = array("i")
            values.frombytes(raw)
            if sys.byteorder != "little":
                values.byteswap()
            with path.open("xb") as f:
                for i in range(3):
                    array("h", values[i::3]).tofile(f)
        elif kind == "zstd":
            path.write_bytes(zstd.compress(raw, level=3))
        elif kind == "sqlite":
            with closing(sqlite3.connect(path)) as db, db:
                db.execute("CREATE TABLE samples(a INTEGER, b INTEGER, v INTEGER)")
                db.executemany("INSERT INTO samples VALUES (?, ?, ?)", ROW.iter_unpack(raw))
                db.execute("CREATE INDEX covering ON samples(a, b, v)")
    return dict(build_ms=elapsed_ms(start), stored_bytes=path.stat().st_size, **memory())


def parameters(case, repeats, covertype):
    # All methods get identical changing thresholds, including the first query.
    if covertype:
        return [(180 + i * 7 % 47, 10 + i % 5) for i in range(repeats + 1)]
    return [((7 + i * 19) % 64 if case == "selective" else 8 + (i * 3) % 7,
             (i % 4) - 2) for i in range(repeats + 1)]


def scan_rows(rows, store, units, case):
    count = total = dot = 0
    low = high = None
    equal, weighted = case == "selective", case == "weighted"
    for s, u, price in rows:
        if (s == store if equal else s >= store) and u >= units:
            count += 1
            total += price
            if low is None or price < low:
                low = price
            if high is None or price > high:
                high = price
            if weighted:
                dot += price * u
    return count, total, low, high, dot


def native_scanner(dll, case, compact):
    lib = ctypes.CDLL(str(dll.resolve()))
    scan = lib.compact_scan if compact else lib.scan
    scan.argtypes = (ctypes.c_char_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int,
                     ctypes.c_int, ctypes.POINTER(ctypes.c_int64))
    scan.restype = None
    output = (ctypes.c_int64 * 5)()
    mode = CASES.index(case)

    def query(data, store, units):
        scan(data, len(data) // (6 if compact else ROW.size), store, units, mode, output)
        n, total, low, high, dot = output
        return n, total, low if n else None, high if n else None, dot

    return query


def open_query(stack, directory, method, case, native_scan):
    import foldquery
    op = "==" if case == "selective" else ">="
    weighted = case == "weighted"
    if method == "sqlite":
        db = stack.enter_context(closing(sqlite3.connect(directory / FILES[method])))
        product = "coalesce(sum(v * b), 0)" if weighted else "0"
        sql = (f"SELECT count(*), coalesce(sum(v), 0), min(v), max(v), {product} "
               f"FROM samples INDEXED BY covering WHERE a {op} ? AND b >= ?")
        return lambda s, u: db.execute(sql, (s, u)).fetchone()

    if method in ("raw", "compact", "zstd"):
        data = (directory / FILES[method]).read_bytes()
        if native_scan:
            scan = native_scanner(directory / "scan.dll", case, method == "compact")
        elif method == "compact":
            vals = memoryview(data).cast("h")
            n = len(vals) // 3
            cols = [vals[i*n:(i+1)*n] for i in range(3)]
            return lambda s, u: scan_rows(zip(*cols), s, u, case)
        else:
            def scan(buf, s, u):
                return scan_rows(ROW.iter_unpack(buf), s, u, case)
        if method == "zstd":
            return lambda s, u: scan(zstd.decompress(data), s, u)
        return lambda s, u: scan(data, s, u)

    if method == "frq_python":
        foldquery.native = None  # Only in this worker.
    table = stack.enter_context(foldquery.Table(directory / FILES["frq"]))
    if method == "decoded":
        return lambda s, u: scan_rows(table.rows(), s, u, case)

    def direct(s, u):
        a, b, v = table.columns
        result = table.query(v, where=[(a, op, s), (b, ">=", u)],
                             multiply=b if weighted else None)
        return (result["count"], result["sum"], result["min"], result["max"],
                result["dot"] if weighted else 0)

    return direct


def measure(args):
    import foldquery
    params = parameters(args.case, args.repeats, args.covertype)
    with ExitStack() as stack:
        start = perf_counter_ns()
        query = open_query(stack, args.directory, args.worker, args.case, bool(args.zig))
        setup = elapsed_ms(start)
        timings, answers = [], []
        for store, units in params:
            start = perf_counter_ns()
            answer = query(store, units)
            timings.append(elapsed_ms(start))
            answers.append(answer)
        return dict(setup_ms=setup, first_ms=timings[0], warm_ms=timings[1:],
                    warm_median_ms=statistics.median(timings[1:]), answers=answers,
                    **memory())


def benchmark(args, directory):
    import foldquery
    native = bool(foldquery.native)
    compiler = None
    if args.zig:
        compiler = subprocess.check_output([args.zig, "version"], text=True).strip()
        subprocess.run([args.zig, "cc", *FLAGS, Path(__file__).with_name("query_scan.c"),
                        "-o", directory / "scan.dll"], check=True)

    def run(kind, case=None):
        command = [sys.executable, "-B", __file__, "--worker", kind, "--directory", directory,
                   "--rows", str(args.rows), "--repeats", str(args.repeats)]
        if case:
            command.extend(["--case", case])
        if args.zig:
            command.extend(["--zig", args.zig])
        if args.covertype:
            command.extend(["--covertype", args.covertype])
        return json.loads(subprocess.check_output(command))

    builds = {kind: run(kind) for kind in FILES}
    methods = [*FILES, "decoded"]
    if native:
        methods.append("frq_python")
    rng = random.Random(SEED)
    trials = {}
    for case in CASES:
        rng.shuffle(methods)
        results = {method: run(method, case) for method in methods}
        expected = results["raw"]["answers"]
        for method, result in results.items():
            if result.pop("answers") != expected:
                raise ValueError(f"Aggregate mismatch for {method} on {case}")
        trials[case] = dict(parameters=parameters(case, args.repeats, args.covertype), answers=expected,
                            methods=results)
    source = (dict(name="Covertype", author="J. Blackard (1998), UCI", license="CC BY 4.0",
                   doi="https://doi.org/10.24432/C50K5N", gzip_sha256=UCI_SHA256, columns=TERRAIN)
              if args.covertype else dict(name="Synthetic sales", columns=FIELDS))
    return dict(source=source, rows=args.rows, seed=SEED, repeats=args.repeats, os=platform.platform(),
                python=platform.python_version(), sqlite=sqlite3.sqlite_version,
                zstd=zstd.zstd_version, native_frq=native,
                reference_scan="C" if compiler else "Python", zig=compiler,
                flags=FLAGS if compiler else [], verified_all_results=True,
                methodology=[
                    ("UCI records projected to (aspect, slope, elevation), original order."
                     if args.covertype else "Synthetic (store 0..63, units -2..13, price "
                     "99..4194 cents), sampled uniformly and independently."),
                    "Packed little-endian signed int32 triples (a,b,v). Parameters [s,u] "
                    "select a >= s and b >= u. Selective uses a == s. Answers are count, "
                    "sum(v), min(v), max(v), and sum(v*b) for weighted, otherwise zero.",
                    "Fresh process per build and per method/workload. Raw build generates "
                    "the fixture. Other builds include reading it. SQLite includes both "
                    "table and covering index (a,b,v). Zstd uses level 3.",
                    "Raw, compact (three contiguous int16 columns) and Zstd inputs stay "
                    "in RAM. Each Zstd query decompresses the "
                    "full input and uses the same scan as raw. Decoded runs Table.rows() "
                    "and a Python scan. FRQ runs Table.query() directly.",
                    "Setup includes opening data and loading the reference DLL, if used. "
                    "First query timed separately. Warm median excludes first. OS caches "
                    "not cleared. Peak working set includes Python and resident mappings.",
                ], builds=builds, trials=trials)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, default=1 << 20)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--zig", help="Path to Zig for the optimized Windows x64 scan")
    parser.add_argument("--covertype", type=Path, help="Use all 581,012 records from the UCI ZIP")
    parser.add_argument("--worker", choices=[*FILES, "decoded", "frq_python"],
                        help=argparse.SUPPRESS)
    parser.add_argument("--case", choices=CASES, help=argparse.SUPPRESS)
    parser.add_argument("--directory", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.covertype:
        args.rows = 581012
    if not 1 <= args.rows <= 2**31 or args.repeats < 1:
        parser.error("Use 1 to 2^31 rows and at least one warm repeat.")
    if args.worker:
        result = (measure(args) if args.case else
                  build(args.directory, args.worker, args.rows, args.covertype))
    else:
        with tempfile.TemporaryDirectory(prefix="foldquery-") as tmp:
            result = benchmark(args, Path(tmp))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
