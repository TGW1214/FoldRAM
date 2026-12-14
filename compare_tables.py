"""Compare integer aggregation on the same three-column data, including Parquet.

Run from the isolated format environment. All temporary tables are discarded.
"""
import argparse
from compression import zstd
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
import platform
import random
import statistics
import subprocess
import sys
import tempfile
from time import perf_counter_ns

from query_bench import (ROW, CASES, FIELDS, TERRAIN, generate, terrain, parameters,
                         native_scanner, UCI_SHA256)
from ram_bench import memory, elapsed_ms, SEED

ROOT = Path(__file__).resolve().parent
SOURCES = ("sales", "terrain", "ordered_sales")
FORMATS = ("raw", "compact", "zstd", "seek64", "pq_zstd", "pq_snappy", "frq")
# Each key is a reader, each value identifies one underlying file.
READERS = {**{k: k for k in FORMATS}, "zstd_once": "zstd", "pq_zstd_8": "pq_zstd",
           "pq_resident_8": "pq_zstd", "pq_snappy_8": "pq_snappy"}
GROUP = 65536


def source_file(folder, data, n, archive):
    path = folder / "raw"
    if data == "terrain":
        terrain(path, archive)
    elif data == "sales":
        generate(path, n)
    else:
        import numpy as np
        origin = folder / "unsorted"
        generate(origin, n)
        rows = np.fromfile(origin, dtype="<i4").reshape(-1, 3)
        rows[rows[:, 0].argsort(kind="stable")].tofile(path)
    return path


def build_files(folder, columns):
    import numpy as np
    import pyarrow as pa
    import pyarrow.parquet as pq
    from pyzstd import SeekableZstdFile
    import foldquery

    raw = (folder / "raw").read_bytes()
    source = np.frombuffer(raw, dtype="<i4").reshape(-1, 3)
    files = {}
    for kind in FORMATS:
        path = folder / kind
        start = perf_counter_ns()
        if kind == "compact":
            source.T.astype("<i2").tofile(path)
        elif kind == "frq":
            foldquery.build_rows(path, columns, ROW.iter_unpack(raw))
        elif kind.startswith("pq_"):
            codec = kind[3:]
            table = pa.table({k: source[:, i] for i,k in enumerate(columns)})
            pq.write_table(table, path, row_group_size=GROUP, use_dictionary=True,
                           write_statistics=True, compression=codec,
                           compression_level=3 if codec == "zstd" else None)
        elif kind == "seek64":
            with SeekableZstdFile(path, "wb", level_or_option=3,
                                  max_frame_content_size=65536) as dest:
                dest.write(raw)
        elif kind == "zstd":
            path.write_bytes(zstd.compress(raw, level=3))
        build_ms = elapsed_ms(start) if kind != "raw" else 0
        extra = {}
        if kind == "compact":
            recovered = np.fromfile(path, dtype="<i2").reshape(3, -1).T.astype("<i4").tobytes()
        elif kind.startswith("pq_"):
            f = pq.ParquetFile(path)
            if f.schema_arrow.names != list(columns):
                raise ValueError("Parquet column mismatch")
            codecs = {f.metadata.row_group(g).column(i).compression
                      for g in range(f.num_row_groups) for i in range(3)}
            if codecs != {kind[3:].upper()}:
                raise ValueError(f"Unexpected Parquet codec: {codecs}")
            extra.update(row_groups=f.num_row_groups, codecs=sorted(codecs))
            data = np.stack([col.to_numpy() for col in f.read().columns], axis=1)
            recovered = data.astype("<i4", copy=False).tobytes()
            f.close()
        elif kind == "frq":
            with foldquery.Table(path) as f:
                if f.columns != tuple(columns):
                    raise ValueError("FRQ column mismatch")
                recovered = b"".join(ROW.pack(*r) for r in f.rows())
                extra.update(row_groups=(f.row_count+GROUP-1)//GROUP)
        elif kind == "seek64":
            with SeekableZstdFile(path, "rb") as f:
                recovered = f.read()
                extra["frames"] = f.seek_table_info[0]
        elif kind == "zstd":
            recovered = zstd.decompress(path.read_bytes())
        else:
            recovered = raw
        if recovered != raw:
            raise ValueError(f"Round-trip mismatch in {kind}")
        files[kind] = dict(bytes=path.stat().st_size, build_ms=build_ms,
                           recovered_sha256=hashlib.sha256(recovered).hexdigest(), **extra)
        del recovered
    return files


def sql_queries(db, path, method, columns):
    a, b, v = [f'"{name}"' for name in columns]
    # Only built-in column names are used. Values in EXECUTE are generated integers.
    escaped = str(path).replace("'", "''")
    relation = f"read_parquet('{escaped}')"
    if method == "pq_resident_8":
        db.execute(f"CREATE TEMP TABLE materialized AS SELECT * FROM {relation}")
        relation = "materialized"
    for case in CASES:
        op = "=" if case == "selective" else ">="
        dot = f"coalesce(sum({v} * {b}), 0)" if case == "weighted" else "0"
        db.execute(f"PREPARE q_{case} AS SELECT count(*), coalesce(sum({v}), 0), "
                   f"min({v}), max({v}), {dot} FROM {relation} "
                   f"WHERE {a} {op} $1 AND {b} >= $2")

    def run(case, s, u):
        return db.execute(f"EXECUTE q_{case}({s},{u})").fetchone()

    return run


def open_reader(folder, method, columns, dll, stack):
    kind = READERS[method]
    path = folder / kind
    if kind.startswith("pq_"):
        import duckdb
        db = duckdb.connect(config={"threads": 8 if method.endswith("_8") else 1})
        stack.callback(db.close)
        return sql_queries(db, path, method, columns)
    if kind == "frq":
        import foldquery
        if not foldquery.native:
            raise RuntimeError("Native _foldbits is required for this benchmark")
        table = stack.enter_context(foldquery.Table(path))
        a, b, v = columns

        def direct(case, s, u):
            op = "==" if case == "selective" else ">="
            r = table.query(v, where=[(a, op, s), (b, ">=", u)],
                            multiply=b if case == "weighted" else None)
            return r["count"], r["sum"], r["min"], r["max"], r.get("dot", 0)
        return direct
    scans = {case: native_scanner(dll, case, method == "compact") for case in CASES}
    data = path.read_bytes()
    if kind in ("zstd", "seek64"):
        from native_seek import _load
        decode = _load().decode_all
        # Give both decoders the known row count. The seek table is skippable.
        size = (folder / "raw").stat().st_size
        if method == "zstd_once":
            data = decode(data, size)
        else:
            return lambda c, s, u: scans[c](decode(data, size), s, u)
    return lambda c, s, u: scans[c](data, s, u)


def measure(args, data):
    method = args.worker
    columns = TERRAIN if data == "terrain" else FIELDS
    inputs = {c: parameters(c, args.repeats, data == "terrain") for c in CASES}
    start = perf_counter_ns()
    if method.startswith("pq_"):
        import duckdb
    elif method == "frq":
        import foldquery
    elif READERS[method] in ("zstd", "seek64"):
        from native_seek import _load
        _load()
    imp = elapsed_ms(start)
    base = memory()
    with ExitStack() as stack:
        start = perf_counter_ns()
        reader = open_reader(args.folder, method, columns, args.dll, stack)
        setup = elapsed_ms(start)
        times = {case: [] for case in CASES}
        answers = {case: [] for case in CASES}
        rng = random.Random(SEED)
        for i in range(args.repeats + 1):
            order = list(CASES)
            if i:
                rng.shuffle(order)
            for case in order:
                s, u = inputs[case][i]
                start = perf_counter_ns()
                ans = reader(case, s, u)
                times[case].append(elapsed_ms(start))
                answers[case].append(ans)
        peak = memory()
        return dict(file=READERS[method], import_ms=imp, pre_open_memory=base, setup_ms=setup,
                    first_broad_including_setup_ms=setup+times["broad"][0],
                    cases={case: dict(first_ms=seq[0], warm_ms=seq[1:],
                                      median_ms=statistics.median(seq[1:]))
                           for case, seq in times.items()}, answers=answers, **peak)


def dataset(args, name, folder):
    cols = TERRAIN if name == "terrain" else FIELDS
    raw = source_file(folder, name, args.rows, args.covertype)
    count = raw.stat().st_size // ROW.size
    files = build_files(folder, cols)
    order = list(READERS)
    random.Random(args.order_seed).shuffle(order)
    methods = {}
    for method in order:
        cmd = [sys.executable, "-B", __file__, "--worker", method, "--folder", folder,
               "--source", name, "--repeats", str(args.repeats), "--dll", args.dll]
        methods[method] = json.loads(subprocess.check_output(cmd))
    expected = methods["raw"]["answers"]
    for method, values in methods.items():
        if values.pop("answers") != expected:
            raise ValueError(f"Result mismatch in {name} / {method}")
    if name == "terrain" or count == 1 << 20:
        original = "terrain" if name == "terrain" else "sales"
        previous = ROOT / "measurements2" / f"query-{original}.json"
        if previous.is_file():
            for case, old in json.loads(previous.read_text(encoding="utf-8"))["trials"].items():
                n = min(len(old["answers"]), len(expected[case]))
                if old["answers"][:n] != expected[case][:n]:
                    raise ValueError("Regression against earlier query benchmark")
    return dict(rows=count, columns=cols, files=files, methods=methods,
                params={c:parameters(c,args.repeats,name=="terrain") for c in CASES},
                answers=expected, verified_all_rows_and_answers=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, default=1 << 20)
    parser.add_argument("--repeats", type=int, default=15)
    parser.add_argument("--order-seed", type=int, default=SEED)
    parser.add_argument("--source", choices=SOURCES)
    parser.add_argument("--covertype", type=Path, default=ROOT / "trial" / "covertype.zip")
    parser.add_argument("--dll", type=Path, default=ROOT / "trial" / "format_zig" / "scan.dll")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--folder", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--worker", choices=READERS, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.rows < 1 or args.repeats < 1 or not args.dll.is_file():
        parser.error("Provide the compiled query_scan.c DLL and positive rows and repeats")
    if args.worker:
        print(json.dumps(measure(args,args.source)))
        return
    import duckdb, pyarrow, pyzstd, numpy
    res = dict(python=platform.python_version(), duckdb=duckdb.__version__,
               pyarrow=pyarrow.__version__, numpy=numpy.__version__, zstd=zstd.zstd_version,
               pyzstd=pyzstd.__version__, seed=SEED, order_seed=args.order_seed, warm_repeats=args.repeats,
               methodology=[
                   "All archives restore the identical signed int32 triples. Ordered sales is a stable sort by store before any encoding. Sorting time excluded for every format.",
                   "Creation starts with RAM-resident raw bytes, includes conversion and writing. FRQ performs its own fsync. Single build per format.",
                   "FRQ 65536 rows/block, native C extension. Parquet 65536 rows/group, dictionary enabled with statistics, ZSTD 3 or Snappy. DuckDB SQL prepared, one thread unless _8 (eight). pq_resident_8 materializes Parquet ZSTD in DuckDB once.",
                   "Raw int32 rows and compact int16 columns use query_scan.c -O3 -mcpu=native. Zstd level 3 and Seekable Zstd level 3 / 64 KiB both fully decoded from resident bytes using ZSTD_decompress 1.5.7 with known output size per query, then the same int32 C scan. zstd_once retains all rows in RAM.",
                   "Each reader runs in a fresh process. Imports separate. Setup + first broad is measured before other filters. Peak working set includes interpreter, imports and resident mappings. OS cache not flushed.",
                   "Triple (a,b,v), filter a >= s and b >= u. Selective uses a == s. Compute count, sum(v), min(v), max(v) plus sum(v*b) for weighted only. New parameters every pass, shuffled case order after first. Medians exclude first.",
                   "Data from deterministic sales generator and UCI Covertype (J. Blackard, 1998, CC BY 4.0, https://doi.org/10.24432/C50K5N), projected to aspect, slope, elevation.",
               ], uci_gzip_sha256=UCI_SHA256, datasets={})
    for data in [args.source] if args.source else SOURCES:
        with tempfile.TemporaryDirectory(dir=ROOT/"trial", prefix="compare-tables-") as tmp:
            res["datasets"][data] = dataset(args, data, Path(tmp))
    if not args.source and res["datasets"]["sales"]["answers"] != res["datasets"]["ordered_sales"]["answers"]:
        raise ValueError("Sorting changed the results")
    text = json.dumps(res, indent=2, allow_nan=False)
    if args.out:
        args.out.write_text(text+"\n", encoding="utf-8")
    else:
        print(text)


if __name__ == "__main__":
    main()
